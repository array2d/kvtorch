import ctypes
import math
from contextlib import ExitStack, contextmanager

import kvspace
import torch

from kvtorch.host_tensor_mapping import decode_langtype, encode_langtype
from kvtorch.shared_space import connect, exclusive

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
_library.deepxCudaClose.argtypes = [ctypes.POINTER(_Mapping)]
_library.deepxCudaRevoke.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8)]
_library.deepxCudaShutdown.argtypes = [ctypes.c_void_p]


def _check(status):
    if status:
        raise OSError(-status, "deepx-heap-cuda")


def _close(device, mapping):
    with torch.cuda.device(device):
        _check(_library.deepxCudaClose(mapping))


def _release(function, *arguments):
    _check(function(*arguments))


def _view(mapping, shape, dtype):
    mapping.__cuda_array_interface__ = dict(shape=(mapping.contents.length,), typestr="|u1",
                                            data=(mapping.contents.address, False), version=3)
    return torch.as_tensor(mapping, device="cuda").view(dtype).view(shape)


@contextmanager
def publish_device_tensor(directory, name, tensor):
    if not tensor.is_cuda or "/" in name or not name:
        raise ValueError(name)
    path = "/device/" + name
    with exclusive(directory, "device." + name), torch.cuda.device(tensor.device), ExitStack() as release:
        mapping = ctypes.POINTER(_Mapping)()
        _check(_library.deepxCudaAllocate(tensor.nbytes, ctypes.byref(mapping)))
        release.callback(_close, tensor.device, mapping)
        torch.cuda.synchronize(tensor.device)
        _view(mapping, tensor.shape, tensor.dtype).copy_(tensor.detach())
        handle = _Handle()
        owner = ctypes.c_void_p()
        release.callback(_release, _library.deepxCudaShutdown, owner)
        _check(_library.deepxCudaExport(ctypes.byref(owner), mapping, ctypes.byref(handle)))
        release.callback(_release, _library.deepxCudaRevoke, handle.endpoint, handle.allocation)
        kind = encode_langtype(tensor.shape, tensor.dtype)
        attribute = HANDLE_TYPE + b"\x03" + len(kind).to_bytes(2, "little") + kind
        with connect(directory) as space:
            space.set(path, bytes(handle), attribute, DEVICE_MEMORY)
        try:
            yield
        finally:
            with connect(directory) as space:
                space.delete(path)


def load_device_tensor(directory, name):
    path = "/device/" + name
    with connect(directory) as space:
        raw = space.get(path)
        if raw is None:
            raise KeyError(path)
        size = ctypes.sizeof(_Handle)
        attribute = raw[kvspace.HEAD_LENGTH + size:]
        prefix = HANDLE_TYPE + b"\x03"
        if raw[10] != DEVICE_MEMORY or int.from_bytes(raw[:8], "little") != size or not attribute.startswith(prefix):
            raise ValueError(path)
        kind = attribute[len(prefix) + 2:]
        if int.from_bytes(attribute[len(prefix):len(prefix) + 2], "little") != len(kind):
            raise ValueError(path)
        shape, dtype = decode_langtype(kind.decode())
        handle = _Handle.from_buffer_copy(raw, kvspace.HEAD_LENGTH)
        if math.prod(shape) * dtype.itemsize != handle.length:
            raise ValueError(path)
    result = torch.empty(shape, dtype=dtype, device="cuda")
    mapping = ctypes.POINTER(_Mapping)()
    _check(_library.deepxCudaOpen(ctypes.byref(handle), ctypes.byref(mapping)))
    try:
        return result.copy_(_view(mapping, shape, dtype))
    finally:
        _check(_library.deepxCudaClose(mapping))
