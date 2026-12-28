import ctypes
import fcntl
import mmap
import os
import sys
import time
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from weakref import WeakSet, finalize

import deepx_heap_cuda
import kvlangxvalue
from kvlangxvalue import LANGTYPE
import kvspace as kvspace_binding

from .keys import field_path, fields as tree_fields

kvlangxvalue.configure(os.environ["KVLANGXVALUE_LIBRARY"], os.environ["KVSPACE_LIBRARY"])
_connections = ContextVar("connections", default=())
_readers = WeakSet()
_atomic = ctypes.CDLL(None if sys.platform == "darwin" else "libatomic.so.1")
_load = _atomic.__atomic_load_8
_load.argtypes = [ctypes.c_void_p, ctypes.c_int]
_load.restype = ctypes.c_uint64
_store = _atomic.__atomic_store_8
_store.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int]
_store.restype = None
_linux = ctypes.CDLL("libc.so.6", use_errno=True) if sys.platform == "linux" else None
IN_CLOSE_WRITE = 8
TENSOR_TYPE = 3
HANDLE_TYPE = f"[{deepx_heap_cuda.HANDLE_SIZE}]uint8".encode()


def _guard(path, flags):
    guard = open(path, "a")
    try:
        fcntl.flock(guard, flags)
    except BaseException:
        guard.close()
        raise
    return guard


def exclusive(directory, role):
    return _guard(Path(directory) / (role + ".lock"), fcntl.LOCK_EX | fcntl.LOCK_NB)


def serialize(directory, role):
    return _guard(Path(directory) / (role + ".lock"), fcntl.LOCK_EX)


class _Reader:
    def __init__(self, path):
        guard = _guard(path, fcntl.LOCK_SH)
        self.path = path
        finalize(self, guard.close)


def pin(directory, role, slot):
    reader = _Reader(directory / f"{role}.{slot}.lock")
    _readers.add(reader)
    return reader


def reclaim(directory, role, slot):
    path = Path(directory).resolve() / f"{role}.{slot}.lock"
    if any(reader.path == path for reader in _readers):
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
    slots = f"/{role}/slot/"
    typed = f"@uint8:{slot}/"
    if typed in kvspace.list(slots):
        root = slots + typed
        paths = tree_fields(kvspace, root) if names is None else (
            (name, root + field_path(name)) for name in names)
    else:
        root = f"{slots}{slot}/"
        names = kvspace.list(root) if names is None else names
        paths = ((name, root + name) for name in names)
    values = {}
    for name, path in paths:
        if name in values:
            raise ValueError(f"duplicate field {name}")
        values[name] = inline_value(kvspace, path)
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


def watch(directory, path, ready, read=load_counter):
    with connect(directory) as kvspace:
        current = read(kvspace, path)
        if ready(current):
            return current
    if _linux is None:
        # Counters remain authoritative on systems without inotify.
        while True:
            time.sleep(0.01)
            with connect(directory) as kvspace:
                current = read(kvspace, path)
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
                current = read(kvspace, path)
            if ready(current):
                return current
            events.read(4096)


def checkpointing(kvspace, path="/control/checkpointing"):
    value = inline_value(kvspace, path)
    if value.get_attr(LANGTYPE) != b"bool" or value.body_length != 1:
        raise ValueError(path)
    return bool(value.body[0])


def next_step(directory):
    with connect(directory) as kvspace:
        paused = checkpointing(kvspace)
    if paused:
        watch(directory, "/control/checkpointing", lambda active: not active, checkpointing)


def publish_step(kvspace, path, step, accumulation=1):
    target = load_counter(kvspace, "/control/requested") * accumulation
    if step > target:
        raise ValueError("step exceeds the agreed boundary")
    if step == target:
        inline_value(kvspace, "/control/checkpointing").body[0] = 1
    store_counter(kvspace, path, step)
    return step == target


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


def write_device_handle(kvspace, path, handle, kind):
    attributes = {LANGTYPE: HANDLE_TYPE, TENSOR_TYPE: kind}
    value = kvspace.allocate(path, deepx_heap_cuda.HANDLE_SIZE, attributes, kvspace_binding.KVSPACE_STORAGE_DEVICE_MEMORY)
    value.body[:] = handle.buffer


def device_handle(value):
    if (value.storage != kvspace_binding.KVSPACE_STORAGE_DEVICE_MEMORY or value.get_attr(LANGTYPE) != HANDLE_TYPE
            or value.body_length != deepx_heap_cuda.HANDLE_SIZE):
        raise ValueError("invalid device handle")
    return deepx_heap_cuda.Handle.from_buffer_copy(value.body), value.get_attr(TENSOR_TYPE).decode()


def reserve_device_field(kvspace, group, name, offset, length, kind):
    handle = deepx_heap_cuda.Handle(offset=offset, length=length)
    for slot in range(2):
        write_device_handle(kvspace, device_root(group, slot) + name, handle, kind)


def device_layout(kvspace, group, slot, names=None):
    root = device_root(group, slot)
    return {name: device_handle(kvspace.xvalue(root + name))
            for name in (kvspace.list(root) if names is None else names)}


def publish_device_handles(directory, layouts, handles):
    with connect(directory) as kvspace:
        for (group, slot), handle in handles.items():
            for name, (field, _) in layouts[group, slot].items():
                handle.offset, handle.length = field.offset, field.length
                kvspace.xvalue(device_root(group, slot) + name).body[:] = handle.buffer
        store_counter(kvspace, "/device/ready", 1)
