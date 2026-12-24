import ctypes

import torch

from kvtorch.host_tensor_mapping import borrowed_tensor
from kvtorch.shared_space import connect

_atomic = ctypes.CDLL("libatomic.so.1")
_load = _atomic.__atomic_load_8
_load.argtypes = [ctypes.c_void_p, ctypes.c_int]
_load.restype = ctypes.c_uint64
_store = _atomic.__atomic_store_8
_store.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int]
_store.restype = None

_libc = ctypes.CDLL("libc.so.6", use_errno=True)
_syscall = _libc.syscall
_syscall.restype = ctypes.c_long
_FUTEX_WAIT = 202
_FUTEX_WAKE = 203


class _Timespec(ctypes.Structure):
    _fields_ = [("tv_sec", ctypes.c_long), ("tv_nsec", ctypes.c_long)]


def counter_address(space, path):
    value = borrowed_tensor(space, path)
    if value.dtype != torch.uint64 or value.ndim or value.data_ptr() % 8:
        raise ValueError(path)
    return value.data_ptr()


def _futex_wait(address, expected, milliseconds):
    spec = _Timespec(milliseconds // 1000, (milliseconds % 1000) * 1000000)
    _syscall(ctypes.c_long(_FUTEX_WAIT), ctypes.c_void_p(address), ctypes.c_uint32(expected),
             ctypes.byref(spec), ctypes.c_void_p(0), ctypes.c_uint32(0))


def _futex_wake(address):
    _syscall(ctypes.c_long(_FUTEX_WAKE), ctypes.c_void_p(address), ctypes.c_int(1),
             ctypes.c_void_p(0), ctypes.c_void_p(0), ctypes.c_uint32(0))


def store_counter(space, path, value):
    address = counter_address(space, path)
    _store(address, value, 3)
    _futex_wake(address)


def watch_reach(directory, path, target):
    while True:
        with connect(directory) as space:
            address = counter_address(space, path)
            current = _load(address, 2)
        if current >= target:
            return current
        _futex_wait(address, current & 0xFFFFFFFF, 100)
