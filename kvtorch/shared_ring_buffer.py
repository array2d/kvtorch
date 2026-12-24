import torch

from kvtorch.host_tensor_mapping import _read_slot, _value, copy_fields, write_tensor
from kvtorch.published_record import publishing_slot, published_number, reserve_slots
from kvtorch.shared_space import connect, exclusive
from kvtorch.shared_watch import load_counter, watch_reach


def _capacity(space):
    return _value(space, "/configuration/ring_capacity").item()


def reserve_ring(space, name, fields, consumed=0):
    write_tensor(space, f"/{name}/written", torch.tensor(consumed, dtype=torch.uint64))
    reserve_slots(space, name, _capacity(space), fields)


def write_ring(directory, name, number, fields):
    with exclusive(directory, name + ".publish"):
        counter = f"/{name}/written"
        with connect(directory) as space:
            if number != load_counter(space, counter) + 1:
                raise ValueError((name, number))
            capacity = _capacity(space)
        watch_reach(directory, "/training/published", number - capacity)
        with publishing_slot(directory, name, number % capacity, counter, number) as destination:
            copy_fields(destination, fields)


def read_ring(space, name, number, fields):
    if not published_number(space, "training") < number <= load_counter(space, f"/{name}/written"):
        raise ValueError((name, number))
    return _read_slot(space, name, number % _capacity(space), fields)
