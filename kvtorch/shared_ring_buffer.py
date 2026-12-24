import ctypes

import torch

from kvtorch.host_tensor_mapping import allocate_tensor, borrowed_tensor
from kvtorch.shared_watch import counter_address, store_counter

_atomic = ctypes.CDLL("libatomic.so.1")
_load = _atomic.__atomic_load_8
_load.argtypes = [ctypes.c_void_p, ctypes.c_int]
_load.restype = ctypes.c_uint64


def _written_consumed(space, name):
    return counter_address(space, f"/{name}/written"), counter_address(space, f"/{name}/consumed")


def reserve_ring(space, name, capacity, fields):
    allocate_tensor(space, f"/{name}/written", (), torch.uint64).fill_(0)
    allocate_tensor(space, f"/{name}/consumed", (), torch.uint64).fill_(0)
    for slot in range(capacity):
        for field, value in fields.items():
            allocate_tensor(space, f"/{name}/slot/{slot}/{field}", tuple(value.shape), value.dtype)


def write_ring(space, name, capacity, number, fields):
    written, consumed = _written_consumed(space, name)
    if number != _load(written, 2) + 1:
        raise ValueError((name, number))
    if number > _load(consumed, 2) + capacity:
        raise ValueError((name, number))
    slot = number % capacity
    if set(space.list(f"/{name}/slot/{slot}/")) != fields.keys():
        raise ValueError("incomplete state")
    for field, value in fields.items():
        destination = borrowed_tensor(space, f"/{name}/slot/{slot}/{field}")
        if destination.shape != value.shape or destination.dtype != value.dtype:
            raise ValueError(field)
        destination.copy_(value.detach())
    store_counter(space, f"/{name}/written", number)


def read_ring(space, name, capacity, number, fields):
    written, _ = _written_consumed(space, name)
    if number > _load(written, 2):
        raise ValueError((name, number))
    slot = number % capacity
    return {field: borrowed_tensor(space, f"/{name}/slot/{slot}/{field}") for field in fields}


def release_ring(space, name, number):
    _, consumed = _written_consumed(space, name)
    if number != _load(consumed, 2) + 1:
        raise ValueError((name, number))
    store_counter(space, f"/{name}/consumed", number)
