import ctypes

import kvspace
import torch

from kvtorch.host_tensor_mapping import borrowed_tensor, write_tensor

_atomic = ctypes.CDLL("libatomic.so.1")
_atomic_load = _atomic.__atomic_load_8
_atomic_load.argtypes = [ctypes.c_void_p, ctypes.c_int]
_atomic_load.restype = ctypes.c_uint64
_atomic_store = _atomic.__atomic_store_8
_atomic_store.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int]
_atomic_store.restype = None


def _counter_address(space, role):
    counter = borrowed_tensor(space, f"/{role}/published")
    if counter.dtype != torch.uint64 or counter.ndim or counter.data_ptr() % 8:
        raise ValueError(role)
    return counter.data_ptr()


def published_number(space, role):
    return _atomic_load(_counter_address(space, role), 2)


def reserve_records(space, role, count, fields):
    write_tensor(space, f"/{role}/published", torch.tensor(0, dtype=torch.uint64))
    for number in range(count + 1):
        for name, value in fields.items():
            write_tensor(space, f"/{role}/{number}/{name}", value)


def commit_record(space, role, number, fields):
    if number != published_number(space, role) + 1:
        raise ValueError((role, number))
    if set(space.list(f"/{role}/{number}/")) != fields.keys():
        raise ValueError("incomplete state")
    for name, value in fields.items():
        destination = borrowed_tensor(space, f"/{role}/{number}/{name}")
        if destination.shape != value.shape or destination.dtype != value.dtype:
            raise ValueError(name)
        destination.copy_(value.detach())
    _atomic_store(_counter_address(space, role), number, 3)


def snapshot_record(space, role, number, names):
    if number > published_number(space, role):
        raise ValueError((role, number))
    return {name: borrowed_tensor(space, f"/{role}/{number}/{name}").clone() for name in names}
