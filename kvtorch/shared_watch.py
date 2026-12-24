import ctypes
import os
from pathlib import Path

import torch

from kvtorch.host_tensor_mapping import _value
from kvtorch.shared_space import connect

_atomic = ctypes.CDLL("libatomic.so.1")
_load = _atomic.__atomic_load_8
_load.argtypes = [ctypes.c_void_p, ctypes.c_int]
_load.restype = ctypes.c_uint64
_store = _atomic.__atomic_store_8
_store.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int]
_store.restype = None
_linux = ctypes.CDLL("libc.so.6", use_errno=True)
IN_CLOSE_WRITE = 8


def _counter(space, path):
    value = _value(space, path)
    if value.dtype != torch.uint64 or value.ndim or value.data_ptr() % 8:
        raise ValueError(path)
    return value.data_ptr()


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
