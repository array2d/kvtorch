import fcntl
import os
from contextlib import contextmanager
from pathlib import Path

import kvspace

kvspace.configure(os.environ["KVSPACE_LIBRARY"])


@contextmanager
def exclusive(directory, role):
    guard = open(Path(directory) / (role + ".lock"), "a")
    try:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        guard.close()


@contextmanager
def connect(directory, create=False):
    directory = Path(directory)
    if create:
        directory.mkdir(parents=True, exist_ok=True)
    guard = open(directory / "access", "a")
    try:
        fcntl.flock(guard, fcntl.LOCK_EX)
        with kvspace.KVSpace(f"shm://{directory}/space") as space:
            yield space
    finally:
        guard.close()
