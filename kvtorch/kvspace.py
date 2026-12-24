import ctypes
import fcntl
import mmap
import os
from contextlib import contextmanager
from contextvars import ContextVar
from functools import cache
from pathlib import Path
from weakref import WeakSet

import kvspace

kvspace.configure(os.environ["KVSPACE_LIBRARY"])
_connections = ContextVar("connections", default=())
_readers = WeakSet()
_atomic = ctypes.CDLL("libatomic.so.1")
_load = _atomic.__atomic_load_8
_load.argtypes = [ctypes.c_void_p, ctypes.c_int]
_load.restype = ctypes.c_uint64
_store = _atomic.__atomic_store_8
_store.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int]
_store.restype = None
_linux = ctypes.CDLL("libc.so.6", use_errno=True)
IN_CLOSE_WRITE = 8
LANGTYPE = 1
TENSOR_TYPE = 3
HANDLE_TYPE = b"[96]uint8"


def _guard(path, flags):
    guard = open(path, "a")
    fcntl.flock(guard, flags)
    return guard


def exclusive(directory, role):
    return _guard(Path(directory) / (role + ".lock"), fcntl.LOCK_EX | fcntl.LOCK_NB)


def serialize(directory, role):
    return _guard(Path(directory) / (role + ".lock"), fcntl.LOCK_EX)


def pin(directory, role, slot):
    guard = _guard(directory / f"{role}.{slot}.lock", fcntl.LOCK_SH)
    _readers.add(guard)
    return guard


def reclaim(directory, role, slot):
    path = Path(directory).resolve() / f"{role}.{slot}.lock"
    if any(reader.name == str(path) for reader in _readers):
        raise RuntimeError(f"this process still holds {role} slot {slot}")
    return _guard(path, fcntl.LOCK_EX)


@contextmanager
def connect(directory, create=False):
    directory = Path(directory).resolve()
    active = _connections.get()
    if directory in active:
        raise RuntimeError(f"nested connection to {directory}")
    if create:
        directory.mkdir()
        (directory / "publication").touch()
    token = _connections.set((*active, directory))
    try:
        with _guard(directory / "access", fcntl.LOCK_EX):
            with kvspace.KVSpace(f"shm://{directory}/space") as space:
                space.directory = directory
                space.initializing = create
                yield space
    finally:
        _connections.reset(token)


def inline_value(space, path):
    value = space.xvalue(path)
    if value.storage != kvspace.KVSPACE_STORAGE_INLINE:
        raise ValueError(path)
    return value


def map_slot(space, role, slot, access, names=None):
    root = f"/{role}/slot/{slot}/"
    fields = space.list(root) if names is None else names
    values = {name: inline_value(space, root + name) for name in fields}
    guard = pin(space.directory, role, slot) if access == mmap.ACCESS_COPY else None
    bodies = space.map_bodies(values, access, guard)
    return {name: (body, values[name].get_attr(LANGTYPE)) for name, body in bodies.items()}


def _counter(space, path):
    value = inline_value(space, path)
    if value.get_attr(LANGTYPE) != b"uint64" or value.body_length != 8 or value.body_address % 8:
        raise ValueError(path)
    return value.body_address


def load_counter(space, path):
    return _load(_counter(space, path), 2)


def store_counter(space, path, value):
    with open(space.directory / "publication", "a"):
        _store(_counter(space, path), value, 3)


def watch(directory, path, ready):
    with connect(directory) as space:
        current = load_counter(space, path)
        if ready(current):
            return current
    descriptor = _linux.inotify_init1(os.O_CLOEXEC)
    if descriptor < 0:
        raise OSError(ctypes.get_errno(), "inotify_init1")
    with os.fdopen(descriptor, "rb", buffering=0) as events:
        marker = Path(directory) / "publication"
        if _linux.inotify_add_watch(descriptor, os.fsencode(marker), IN_CLOSE_WRITE) < 0:
            raise OSError(ctypes.get_errno(), marker)
        while True:
            with connect(directory) as space:
                current = load_counter(space, path)
            if ready(current):
                return current
            events.read(4096)


def watch_reach(directory, path, target):
    return watch(directory, path, lambda current: current >= target)


def published_number(space, name):
    return load_counter(space, f"/{name}/published")


@contextmanager
def publishing_slot(directory, name, slot, counter, number):
    with reclaim(directory, name, slot):
        with connect(directory) as space:
            destination = map_slot(space, name, slot, mmap.ACCESS_WRITE)
        yield destination
        with connect(directory) as space:
            store_counter(space, counter, number)


@contextmanager
def state_destination(directory, name, number):
    with exclusive(directory, name + ".publish"):
        with connect(directory) as space:
            if number != published_number(space, name) + 1:
                raise ValueError((name, number))
        with publishing_slot(directory, name, number % 2, f"/{name}/published", number) as destination:
            yield destination


class DeviceMapping(ctypes.Structure):
    _fields_ = [("address", ctypes.c_void_p), ("length", ctypes.c_uint64)]


class DeviceHandle(ctypes.Structure):
    _fields_ = [("endpoint", ctypes.c_uint8 * 24), ("allocation", ctypes.c_uint8 * 32),
                ("capacity", ctypes.c_uint64), ("device", ctypes.c_uint8 * 16),
                ("offset", ctypes.c_uint64), ("length", ctypes.c_uint64)]


@cache
def _cuda_library():
    library = ctypes.CDLL("libdeepx_heap_cuda.so")
    output = ctypes.POINTER(ctypes.POINTER(DeviceMapping))
    library.deepxCudaAllocate.argtypes = [ctypes.c_uint64, output]
    library.deepxCudaExport.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(DeviceMapping),
                                       ctypes.POINTER(DeviceHandle)]
    library.deepxCudaOpen.argtypes = [ctypes.POINTER(DeviceHandle), output]
    library.deepxCudaOpenReadOnly.argtypes = library.deepxCudaOpen.argtypes
    library.deepxCudaClose.argtypes = [ctypes.POINTER(DeviceMapping)]
    library.deepxCudaRevoke.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8)]
    library.deepxCudaShutdown.argtypes = [ctypes.c_void_p]
    return library


def _call(function, *arguments):
    status = function(*arguments)
    if status:
        raise OSError(-status, "deepx-heap-cuda")


def device_exchange(release):
    owner = ctypes.c_void_p()
    release.callback(_call, _cuda_library().deepxCudaShutdown, owner)
    return owner


def _extent(fields):
    return max(handle.offset + handle.length for handle, _ in fields.values())


def allocate_device_memory(fields):
    pointer = ctypes.POINTER(DeviceMapping)()
    _call(_cuda_library().deepxCudaAllocate, _extent(fields), ctypes.byref(pointer))
    return pointer


def export_device(owner, release, pointer):
    handle = DeviceHandle()
    library = _cuda_library()
    _call(library.deepxCudaExport, ctypes.byref(owner), pointer, ctypes.byref(handle))
    release.callback(_call, library.deepxCudaRevoke, handle.endpoint, handle.allocation)
    return handle


def open_device(fields, writable):
    handle = DeviceHandle.from_buffer_copy(next(iter(fields.values()))[0])
    handle.offset = 0
    handle.length = _extent(fields)
    pointer = ctypes.POINTER(DeviceMapping)()
    library = _cuda_library()
    acquire = library.deepxCudaOpen if writable else library.deepxCudaOpenReadOnly
    _call(acquire, ctypes.byref(handle), ctypes.byref(pointer))
    return pointer


def close_device(pointer):
    _call(_cuda_library().deepxCudaClose, pointer)


def device_root(group, slot):
    return f"/device/{group}/slot/{slot}/"


def reserve_device_field(space, group, name, offset, length, kind):
    handle = DeviceHandle(offset=offset, length=length)
    attributes = {LANGTYPE: HANDLE_TYPE, TENSOR_TYPE: kind}
    for slot in range(2):
        path = device_root(group, slot) + name
        value = space.allocate(path, ctypes.sizeof(handle), attributes, kvspace.KVSPACE_STORAGE_DEVICE_MEMORY)
        value.body[:] = memoryview(handle).cast("B")


def device_layout(space, group, slot, names=None):
    root = device_root(group, slot)
    fields = {}
    for name in space.list(root) if names is None else names:
        value = space.xvalue(root + name)
        if (value.storage != kvspace.KVSPACE_STORAGE_DEVICE_MEMORY or value.get_attr(LANGTYPE) != HANDLE_TYPE
                or value.body_length != ctypes.sizeof(DeviceHandle)):
            raise ValueError(root + name)
        fields[name] = DeviceHandle.from_buffer_copy(value.body), value.get_attr(TENSOR_TYPE).decode()
    return fields


def publish_device_handles(directory, layouts, handles):
    with connect(directory) as space:
        for (group, slot), handle in handles.items():
            for name, (field, _) in layouts[group, slot].items():
                handle.offset, handle.length = field.offset, field.length
                space.xvalue(device_root(group, slot) + name).body[:] = memoryview(handle).cast("B")
        store_counter(space, "/device/ready", 1)
