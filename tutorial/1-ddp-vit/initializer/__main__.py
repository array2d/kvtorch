import sys

import torch

from kvtorch.host_tensor_mapping import allocate_tensor, borrowed_tensor, write_tensor
from kvtorch.published_record import reserve_published
from kvtorch.shared_ring_buffer import reserve_ring
from kvtorch.shared_space import connect
from kvtorch.training_state_binding import reserve_state, state_fields
from model_loader import load_model_builder

CONFIGURATION = dict(channels=3, patch=4, image=8, tokens=4, features=16, heads=2, hidden=32,
                     layers=1, actions=4, local_batch=32, accumulation=2, batches_per_epoch=8,
                     epochs=4, learning_rate=0.04, seed=117)
STATE_NAMES = ("step", "accumulated", "epoch", "consumed", "reward", "loss")
RING_CAPACITY = 4


def initialize(directory, processes):
    settings = dict(CONFIGURATION, processes=processes)
    torch.manual_seed(settings["seed"])
    batch = settings["local_batch"] * processes
    model = load_model_builder()(settings)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], foreach=False)
    extra = {name: (torch.tensor(0.0) if name in ("reward", "loss", "step")
                    else torch.tensor(0, dtype=torch.int64)) for name in STATE_NAMES}
    with connect(directory, create=True) as space:
        for key, value in settings.items():
            write_tensor(space, "/configuration/" + key, torch.tensor(value))
        allocate_tensor(space, "/control/paused", (), torch.int64).fill_(0)
        reserve_published(space, "training")
        reserve_state(space, model, optimizer, extra)
        for field, value in state_fields(model, optimizer, extra).items():
            borrowed_tensor(space, f"/training/{field}").copy_(value)
        reserve_ring(space, "dataloader", RING_CAPACITY, dict(
            image=torch.zeros(batch, settings["channels"], settings["image"], settings["image"]),
            sample=torch.zeros(batch, dtype=torch.int64), target=torch.zeros(batch, dtype=torch.int64)))
        reserve_ring(space, "reinforcement_learning", RING_CAPACITY, dict(
            action=torch.zeros(batch, dtype=torch.int64), reward=torch.zeros(batch),
            behavior_log_probability=torch.zeros(batch), policy_step=torch.tensor(0)))
    with connect(directory) as source, connect(directory + "/checkpoint", create=True) as target:
        for key in settings:
            write_tensor(target, "/configuration/" + key, borrowed_tensor(source, "/configuration/" + key).clone())
        reserve_published(target, "training")
        for field in sorted(source.list("/training/")):
            value = borrowed_tensor(source, f"/training/{field}").clone()
            allocate_tensor(target, f"/training/{field}", tuple(value.shape), value.dtype).copy_(value)


if __name__ == "__main__":
    initialize(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 2)
