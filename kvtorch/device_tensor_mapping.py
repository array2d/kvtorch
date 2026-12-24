import ctypes
import math
import signal
import sys
import weakref
from contextlib import ExitStack, contextmanager
from pathlib import Path
from threading import Event

import kvspace
import torch

from kvtorch.host_tensor_mapping import _value, copy_tensor, decode_langtype, encode_langtype, value_offset, write_tensor
from kvtorch.published_record import read_state
from kvtorch.shared_space import connect, exclusive, pin, serialize
from kvtorch.shared_watch import load_counter, store_counter

DEVICE_MEMORY = 3
HANDLE_TYPE = b"\x01\x09\x00[96]uint8"

_library = ctypes.CDLL("libdeepx_heap_cuda.so")


class _Mapping(ctypes.Structure):
    _fields_ = [("address", ctypes.c_void_p), ("length", ctypes.c_uint64)]


class _Handle(ctypes.Structure):
    _fields_ = [("endpoint", ctypes.c_uint8 * 24), ("allocation", ctypes.c_uint8 * 32),
                ("capacity", ctypes.c_uint64), ("device", ctypes.c_uint8 * 16),
                ("offset", ctypes.c_uint64), ("length", ctypes.c_uint64)]


_library.deepxCudaAllocate.argtypes = [ctypes.c_uint64, ctypes.POINTER(ctypes.POINTER(_Mapping))]
_library.deepxCudaExport.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(_Mapping), ctypes.POINTER(_Handle)]
_library.deepxCudaOpen.argtypes = [ctypes.POINTER(_Handle), ctypes.POINTER(ctypes.POINTER(_Mapping))]
_library.deepxCudaOpenReadOnly.argtypes = _library.deepxCudaOpen.argtypes
_library.deepxCudaClose.argtypes = [ctypes.POINTER(_Mapping)]
_library.deepxCudaRevoke.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8)]
_library.deepxCudaShutdown.argtypes = [ctypes.c_void_p]


def _check(status):
    if status:
        raise OSError(-status, "deepx-heap-cuda")


def _release(function, *arguments):
    _check(function(*arguments))


def _unmap(device, pointer, guard):
    with torch.cuda.device(device):
        _check(_library.deepxCudaClose(pointer))


class _Storage:
    def __init__(self, pointer, guard):
        self.__cuda_array_interface__ = dict(shape=(pointer.contents.length,), typestr="|u1",
                                             data=(pointer.contents.address, False), version=3)
        weakref.finalize(self, _unmap, torch.cuda.current_device(), pointer, guard)


def _root(group, slot):
    return f"/device/{group}/slot/{slot}/"


def batch_field(name):
    return name.startswith("gradient.") or name in ("metrics", "scaler.scale", "scaler._growth_tracker")


def reserve_device(space, groups):
    write_tensor(space, "/device/ready", torch.tensor(0, dtype=torch.uint64))
    for group, fields in groups.items():
        offset = 0
        for name, tensor in sorted(fields.items()):
            handle = _Handle(offset=offset, length=tensor.nbytes)
            kind = encode_langtype(tensor.shape, tensor.dtype)
            attribute = HANDLE_TYPE + b"\x03" + len(kind).to_bytes(2, "little") + kind
            for slot in range(2):
                space.set(_root(group, slot) + name, bytes(handle), attribute, DEVICE_MEMORY)
            offset += (tensor.nbytes + 255) // 256 * 256


def _layout(space, group, slot, names=None):
    root = _root(group, slot)
    fields = {}
    for name in space.list(root) if names is None else names:
        raw = space.get(root + name)
        handle = _Handle.from_buffer_copy(raw, kvspace.HEAD_LENGTH)
        attribute = raw[kvspace.HEAD_LENGTH + ctypes.sizeof(handle):]
        prefix = HANDLE_TYPE + b"\x03"
        if raw[10] != DEVICE_MEMORY or not attribute.startswith(prefix):
            raise ValueError(root + name)
        kind = attribute[len(prefix) + 2:]
        if int.from_bytes(attribute[len(prefix):len(prefix) + 2], "little") != len(kind):
            raise ValueError(root + name)
        shape, dtype = decode_langtype(kind.decode())
        if math.prod(shape) * dtype.itemsize != handle.length:
            raise ValueError(root + name)
        fields[name] = handle, shape, dtype
    return fields


def _views(pointer, fields, guard=None):
    storage = torch.as_tensor(_Storage(pointer, guard), device="cuda")
    return {name: storage.narrow(0, handle.offset, handle.length).view(dtype).view(shape)
            for name, (handle, shape, dtype) in fields.items()}


def _allocate(owner, release, fields, source):
    length = max(handle.offset + handle.length for handle, _, _ in fields.values())
    pointer = ctypes.POINTER(_Mapping)()
    _check(_library.deepxCudaAllocate(length, ctypes.byref(pointer)))
    views = _views(pointer, fields)
    if source is not None:
        for name, target in views.items():
            copy_tensor(name, target, source[name])
    handle = _Handle()
    _check(_library.deepxCudaExport(ctypes.byref(owner), pointer, ctypes.byref(handle)))
    release.callback(_release, _library.deepxCudaRevoke, handle.endpoint, handle.allocation)
    return handle


@contextmanager
def own_device_storage(directory):
    torch.cuda.synchronize()
    with exclusive(directory, "device"), ExitStack() as release:
        owner = ctypes.c_void_p()
        release.callback(_release, _library.deepxCudaShutdown, owner)
        with serialize(directory, "device.update"):
            with connect(Path(directory) / "checkpoint") as archive:
                state = read_state(archive, "training")
            with connect(directory) as space:
                store_counter(space, "/device/ready", 0)
                if state["consumed"].item() != load_counter(space, "/training/published"):
                    raise RuntimeError("device state lost beyond checkpoint, rebuild with --resume-from in a new directory")
                positions = dict(model=state["step"].item(), gradient=state["consumed"].item())
                layouts = {(group, slot): _layout(space, group, slot) for group in positions for slot in range(2)}
            handles = {key: _allocate(owner, release, fields, state if positions[key[0]] % 2 == key[1] else None)
                       for key, fields in layouts.items()}
            del state
            with connect(directory) as space:
                for (group, slot), handle in handles.items():
                    for name, (field, _, _) in layouts[group, slot].items():
                        address = space._address(value_offset(space, _root(group, slot) + name))
                        handle.offset, handle.length = field.offset, field.length
                        ctypes.memmove(address + kvspace.HEAD_LENGTH, ctypes.byref(handle), ctypes.sizeof(handle))
                store_counter(space, "/device/ready", 1)
        try:
            yield
        finally:
            with connect(directory) as space:
                store_counter(space, "/device/ready", 0)


def _map(space, group, slot, writable, names=None):
    if not load_counter(space, "/device/ready"):
        raise RuntimeError("device storage is offline")
    fields = _layout(space, group, slot, names)
    handle = _Handle.from_buffer_copy(next(iter(fields.values()))[0])
    handle.offset = 0
    handle.length = max(field.offset + field.length for field, _, _ in fields.values())
    guard = None if writable else pin(space.directory, "device." + group, slot)
    pointer = ctypes.POINTER(_Mapping)()
    acquire = _library.deepxCudaOpen if writable else _library.deepxCudaOpenReadOnly
    _check(acquire(ctypes.byref(handle), ctypes.byref(pointer)))
    return _views(pointer, fields, guard)


class TrainingDeviceWriter:
    def __init__(self, directory, parameter):
        self.directory = directory
        self.identity = _root("model", 0) + "parameter." + parameter
        self.handle = None
        self.refresh()

    def refresh(self):
        with connect(self.directory) as space:
            handle = space.get(self.identity)
            if handle == self.handle:
                return False
            self.weights = [_map(space, "model", slot, True) for slot in range(2)]
            self.gradients = [_map(space, "gradient", slot, True) for slot in range(2)]
            self.handle = handle
            return True


def read_device_state(space, group, names=None):
    number = load_counter(space, "/training/published")
    if group == "model":
        number = _value(space, f"/training/slot/{number % 2}/step").item()
    return _map(space, group, number % 2, False, names)


def read_training_state(space):
    return {**read_state(space, "training"), **read_device_state(space, "model"),
            **read_device_state(space, "gradient")}


def open_tensor(directory, name):
    torch.cuda.synchronize()
    with connect(directory) as space:
        group = "gradient" if batch_field(name) else "model"
        return read_device_state(space, group, (name,))[name]


if __name__ == "__main__":
    stopped = Event()
    signal.signal(signal.SIGTERM, lambda *_: stopped.set())
    with own_device_storage(Path(sys.argv[1])):
        print("device storage ready", flush=True)
        stopped.wait()
