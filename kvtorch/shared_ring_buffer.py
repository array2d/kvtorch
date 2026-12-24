import torch

from kvtorch.host_tensor_mapping import allocate_tensor, borrowed_tensor, copy_fields
from kvtorch.shared_watch import load_counter, store_counter


def reserve_ring(space, name, capacity, fields):
    allocate_tensor(space, f"/{name}/written", (), torch.uint64).zero_()
    for slot in range(capacity):
        for field, value in fields.items():
            allocate_tensor(space, f"/{name}/slot/{slot}/{field}", value.shape, value.dtype)


def write_ring(space, name, capacity, number, fields, consumed):
    path = f"/{name}/written"
    if number != load_counter(space, path) + 1 or number > consumed + capacity:
        raise ValueError((name, number))
    copy_fields(space, f"/{name}/slot/{number % capacity}/", fields)
    store_counter(space, path, number)


def read_ring(space, name, capacity, number, fields):
    written = load_counter(space, f"/{name}/written")
    if not written - capacity < number <= written or number < 1:
        raise ValueError((name, number))
    root = f"/{name}/slot/{number % capacity}/"
    return {field: borrowed_tensor(space, root + field) for field in fields}
