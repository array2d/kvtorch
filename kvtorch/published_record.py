import ctypes

import torch

from kvtorch.host_tensor_mapping import allocate_tensor, borrowed_tensor
from kvtorch.shared_watch import counter_address, store_counter

_atomic = ctypes.CDLL("libatomic.so.1")
_load = _atomic.__atomic_load_8
_load.argtypes = [ctypes.c_void_p, ctypes.c_int]
_load.restype = ctypes.c_uint64


def published_number(space, name):
    return _load(counter_address(space, f"/{name}/published"), 2)


def reserve_published(space, name):
    allocate_tensor(space, f"/{name}/published", (), torch.uint64).fill_(0)


def commit_state(space, name, number, fields):
    if number != published_number(space, name) + 1:
        raise ValueError((name, number))
    if set(space.list(f"/{name}/")) - {"published"} != fields.keys():
        raise ValueError("incomplete state")
    for field, value in fields.items():
        destination = borrowed_tensor(space, f"/{name}/{field}")
        if destination.shape != value.shape or destination.dtype != value.dtype:
            raise ValueError(field)
        destination.copy_(value.detach())
    store_counter(space, f"/{name}/published", number)


def snapshot_state(space, name, fields):
    return {field: borrowed_tensor(space, f"/{name}/{field}") for field in fields}
