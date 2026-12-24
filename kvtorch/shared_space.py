import fcntl
import os
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from weakref import WeakSet

import kvspace

kvspace.configure(os.environ["KVSPACE_LIBRARY"])
_connections = ContextVar("connections", default=())
_readers = WeakSet()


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
