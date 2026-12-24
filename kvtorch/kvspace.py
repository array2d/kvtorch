import ctypes
import fcntl
import mmap
import os
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from weakref import WeakSet

import deepx_heap_cuda
import kvspace as kvspace_binding

kvspace_binding.configure(os.environ["KVSPACE_LIBRARY"])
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
HANDLE_TYPE = f"[{deepx_heap_cuda.HANDLE_SIZE}]uint8".encode()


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
            with kvspace_binding.KVSpace(f"shm://{directory}/space") as kvspace:
                kvspace.directory = directory
                kvspace.initializing = create
                yield kvspace
    finally:
        _connections.reset(token)


def inline_value(kvspace, path):
    value = kvspace.xvalue(path)
    if value.storage != kvspace_binding.KVSPACE_STORAGE_INLINE:
        raise ValueError(path)
    return value


def map_slot(kvspace, role, slot, access, names=None):
    root = f"/{role}/slot/{slot}/"
    fields = kvspace.list(root) if names is None else names
    values = {name: inline_value(kvspace, root + name) for name in fields}
    guard = pin(kvspace.directory, role, slot) if access == mmap.ACCESS_COPY else None
    bodies = kvspace.map_bodies(values, access, guard)
    return {name: (body, values[name].get_attr(LANGTYPE)) for name, body in bodies.items()}


def _counter(kvspace, path):
    value = inline_value(kvspace, path)
    if value.get_attr(LANGTYPE) != b"uint64" or value.body_length != 8 or value.body_address % 8:
        raise ValueError(path)
    return value.body_address


def load_counter(kvspace, path):
    return _load(_counter(kvspace, path), 2)


def store_counter(kvspace, path, value):
    with open(kvspace.directory / "publication", "a"):
        _store(_counter(kvspace, path), value, 3)


def watch(directory, path, ready):
    with connect(directory) as kvspace:
        current = load_counter(kvspace, path)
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
            with connect(directory) as kvspace:
                current = load_counter(kvspace, path)
            if ready(current):
                return current
            events.read(4096)


def watch_reach(directory, path, target):
    return watch(directory, path, lambda current: current >= target)


def published_number(kvspace, name):
    return load_counter(kvspace, f"/{name}/published")


@contextmanager
def publishing_slot(directory, name, slot, counter, number):
    with reclaim(directory, name, slot):
        with connect(directory) as kvspace:
            destination = map_slot(kvspace, name, slot, mmap.ACCESS_WRITE)
        yield destination
        with connect(directory) as kvspace:
            store_counter(kvspace, counter, number)


@contextmanager
def state_destination(directory, name, number):
    with exclusive(directory, name + ".publish"):
        with connect(directory) as kvspace:
            if number != published_number(kvspace, name) + 1:
                raise ValueError((name, number))
        with publishing_slot(directory, name, number % 2, f"/{name}/published", number) as destination:
            yield destination


def device_root(group, slot):
    return f"/device/{group}/slot/{slot}/"


def reserve_device_field(kvspace, group, name, offset, length, kind):
    handle = deepx_heap_cuda.Handle(offset=offset, length=length)
    attributes = {LANGTYPE: HANDLE_TYPE, TENSOR_TYPE: kind}
    for slot in range(2):
        path = device_root(group, slot) + name
        value = kvspace.allocate(path, deepx_heap_cuda.HANDLE_SIZE, attributes, kvspace_binding.KVSPACE_STORAGE_DEVICE_MEMORY)
        value.body[:] = handle.buffer


def device_layout(kvspace, group, slot, names=None):
    root = device_root(group, slot)
    fields = {}
    for name in kvspace.list(root) if names is None else names:
        value = kvspace.xvalue(root + name)
        if (value.storage != kvspace_binding.KVSPACE_STORAGE_DEVICE_MEMORY or value.get_attr(LANGTYPE) != HANDLE_TYPE
                or value.body_length != deepx_heap_cuda.HANDLE_SIZE):
            raise ValueError(root + name)
        fields[name] = deepx_heap_cuda.Handle.from_buffer_copy(value.body), value.get_attr(TENSOR_TYPE).decode()
    return fields


def publish_device_handles(directory, layouts, handles):
    with connect(directory) as kvspace:
        for (group, slot), handle in handles.items():
            for name, (field, _) in layouts[group, slot].items():
                handle.offset, handle.length = field.offset, field.length
                kvspace.xvalue(device_root(group, slot) + name).body[:] = handle.buffer
        store_counter(kvspace, "/device/ready", 1)
