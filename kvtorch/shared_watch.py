import ctypes
import errno
import mmap
import os
from pathlib import Path

import torch

from kvtorch.host_tensor_mapping import borrowed_tensor
from kvtorch.shared_space import connect

_load = ctypes.CDLL("libatomic.so.1").__atomic_load_8
_load.argtypes = [ctypes.c_void_p, ctypes.c_int]
_load.restype = ctypes.c_uint64
_store = ctypes.CDLL("libatomic.so.1").__atomic_store_8
_store.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int]
_store.restype = None

_system_call = ctypes.CDLL("libc.so.6", use_errno=True).syscall
_system_call.restype = ctypes.c_long
FUTEX = {"x86_64": 202, "aarch64": 98}[os.uname().machine]
FUTEX_WAIT = 0
FUTEX_WAKE = 1


def counter_address(space, path):
    value = borrowed_tensor(space, path)
    if value.dtype != torch.uint64 or value.ndim or value.data_ptr() % 8:
        raise ValueError(path)
    return value.data_ptr()


def load_counter(space, path):
    return _load(counter_address(space, path), 2)


def _futex(address, operation, value):
    result = _system_call(FUTEX, ctypes.c_void_p(address), operation, ctypes.c_uint32(value), None, None, 0)
    if result < 0:
        error = ctypes.get_errno()
        if operation != FUTEX_WAIT or error not in (errno.EAGAIN, errno.EINTR):
            raise OSError(error, os.strerror(error))


def notify(space, path):
    _futex(counter_address(space, path), FUTEX_WAKE, 0x7fffffff)


def store_counter(space, path, value):
    address = counter_address(space, path)
    _store(address, value, 3)
    _futex(address, FUTEX_WAKE, 0x7fffffff)


def watch(directory, path, ready):
    with connect(directory) as space:
        address = counter_address(space, path)
        current = _load(address, 2)
        if ready(current):
            return current
        page, position = divmod(address - space._address(0), mmap.PAGESIZE)
    with open(Path(directory) / "space.values.body", "r+b") as body:
        with mmap.mmap(body.fileno(), mmap.PAGESIZE, offset=page * mmap.PAGESIZE) as mapping:
            address = ctypes.addressof(ctypes.c_uint64.from_buffer(mapping, position))
            while not ready(current := _load(address, 2)):
                _futex(address, FUTEX_WAIT, current)
            return current


def watch_reach(directory, path, target):
    return watch(directory, path, lambda current: current >= target)
