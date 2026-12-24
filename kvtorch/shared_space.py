import fcntl
import os
from contextlib import contextmanager
from pathlib import Path

import kvspace

kvspace.configure(os.environ["KVSPACE_LIBRARY"])


@contextmanager
def lock(path, flags):
    with open(path, "a") as guard:
        fcntl.flock(guard, flags)
        yield


def exclusive(directory, role):
    return lock(Path(directory) / (role + ".lock"), fcntl.LOCK_EX | fcntl.LOCK_NB)


@contextmanager
def connect(directory, create=False):
    directory = Path(directory).resolve()
    if create:
        directory.mkdir()
    with lock(directory / "access", fcntl.LOCK_EX):
        with kvspace.KVSpace(f"shm://{directory}/space") as space:
            yield space
