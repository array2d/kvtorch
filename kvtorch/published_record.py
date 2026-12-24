import torch

from kvtorch.host_tensor_mapping import allocate_tensor, borrowed_tensor, copy_fields
from kvtorch.shared_watch import load_counter, store_counter


def published_number(space, name):
    return load_counter(space, f"/{name}/published")


def reserve_state(space, name, fields):
    allocate_tensor(space, f"/{name}/published", (), torch.uint64).zero_()
    for slot in range(2):
        for field, value in fields.items():
            target = allocate_tensor(space, f"/{name}/slot/{slot}/{field}", value.shape, value.dtype)
            if slot == 0:
                target.copy_(value.detach())


def commit_state(space, name, number, fields):
    if number != published_number(space, name) + 1:
        raise ValueError((name, number))
    copy_fields(space, f"/{name}/slot/{number % 2}/", fields)
    store_counter(space, f"/{name}/published", number)


def snapshot_state(space, name):
    root = f"/{name}/slot/{published_number(space, name) % 2}/"
    return {field: borrowed_tensor(space, root + field) for field in space.list(root)}
