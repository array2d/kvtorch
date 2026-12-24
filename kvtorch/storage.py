import ctypes
import fcntl
import os
from contextlib import contextmanager
from pathlib import Path

import kvspace
import torch

kvspace.configure(os.environ["KVSPACE_LIBRARY"])
atomic = ctypes.CDLL("libatomic.so.1")
acquire = atomic.__atomic_load_8
acquire.argtypes = [ctypes.c_void_p, ctypes.c_int]
acquire.restype = ctypes.c_uint64
release = atomic.__atomic_store_8
release.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int]
release.restype = None


@contextmanager
def exclusive(path, blocking=False):
    with open(path, "a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        yield


@contextmanager
def connect(directory, create=False):
    directory = Path(directory).resolve()
    if create:
        directory.mkdir()
    with exclusive(directory / "access", blocking=True):
        with kvspace.KVSpace(f"shm://{directory}/space") as space:
            yield space


def tensor(space, path):
    offset = ctypes.c_uint64()
    status = kvspace._L().kvspaceResolveOffset(space._kv, *kvspace.key_arguments(path), ctypes.byref(offset))
    if status:
        raise OSError(-status, os.strerror(-status), path)
    address = space._address(offset.value)
    length = ctypes.c_uint64.from_address(address).value
    attributes = ctypes.c_uint16.from_address(address + 8).value
    body = address + kvspace.HEAD_LENGTH
    attribute = ctypes.string_at(body + length, attributes)
    if attribute[:3] != b"\x01" + (attributes - 3).to_bytes(2, "little") or ctypes.c_uint8.from_address(address + 10).value:
        raise ValueError(path)
    dimensions, _, datatype = attribute[3:].decode().rpartition("]")
    shape = tuple(map(int, dimensions[1:].split(","))) if dimensions else ()
    buffer = (ctypes.c_ubyte * length).from_address(body)
    return torch.frombuffer(buffer, dtype=getattr(torch, datatype)).view(shape)


def allocate(space, path, value):
    shape = "[" + ",".join(map(str, value.shape)) + "]" if value.ndim else ""
    kind = (shape + str(value.dtype).removeprefix("torch.")).encode()
    space.set(path, bytes(value.nbytes), b"\x01" + len(kind).to_bytes(2, "little") + kind)
    tensor(space, path).copy_(value.detach())


def counter(space, role):
    value = tensor(space, f"/{role}/published")
    if value.dtype != torch.uint64 or value.ndim or value.data_ptr() % 8:
        raise ValueError(role)
    return value.data_ptr()


def progress(space, role):
    return acquire(counter(space, role), 2)


def reserve(space, role, count, fields):
    allocate(space, f"/{role}/published", torch.tensor(0, dtype=torch.uint64))
    for number in range(count + 1):
        for name, value in fields.items():
            allocate(space, f"/{role}/{number}/{name}", value)


def commit(space, role, number, fields):
    if number != progress(space, role) + 1:
        raise ValueError((role, number))
    if set(space.list(f"/{role}/{number}/")) != fields.keys():
        raise ValueError("incomplete state")
    for name, value in fields.items():
        destination = tensor(space, f"/{role}/{number}/{name}")
        if destination.shape != value.shape or destination.dtype != value.dtype:
            raise ValueError(name)
        destination.copy_(value.detach())
    release(counter(space, role), number, 3)


def snapshot(space, role, number, names):
    if number > progress(space, role):
        raise ValueError((role, number))
    return {name: tensor(space, f"/{role}/{number}/{name}").clone() for name in names}
