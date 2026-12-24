import mmap

import torch

from kvtorch.host_tensor_mapping import _read_slot, _slot, allocate_tensor, copy_fields, write_tensor
from kvtorch.shared_space import connect, exclusive, reclaim
from kvtorch.shared_watch import load_counter, store_counter


def reserve_slots(space, name, capacity, fields):
    for slot in range(capacity):
        for field, value in fields.items():
            allocate_tensor(space, f"/{name}/slot/{slot}/{field}", value.shape, value.dtype)


def reserve_state(space, name, fields, number=0):
    reserve_slots(space, name, 2, fields)
    copy_fields(_slot(space, name, number % 2, mmap.ACCESS_WRITE), fields)
    write_tensor(space, f"/{name}/published", torch.tensor(number, dtype=torch.uint64))


def published_number(space, name):
    return load_counter(space, f"/{name}/published")


def _publish(directory, name, slot, counter, number, fields):
    with reclaim(directory, name, slot):
        with connect(directory) as space:
            destination = _slot(space, name, slot, mmap.ACCESS_WRITE)
        copy_fields(destination, fields)
        with connect(directory) as space:
            store_counter(space, counter, number)


def commit_state(directory, name, number, fields):
    with exclusive(directory, name + ".publish"):
        with connect(directory) as space:
            if number != published_number(space, name) + 1:
                raise ValueError((name, number))
        _publish(directory, name, number % 2, f"/{name}/published", number, fields)


def read_state(space, name):
    return _read_slot(space, name, published_number(space, name) % 2)
