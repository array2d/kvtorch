import sys

import torch

from kvtorch.host_tensor_mapping import borrowed_tensor, write_tensor
from kvtorch.published_record import reserve_records
from kvtorch.shared_space import connect
from kvtorch.training_state_binding import reserve_fields
from model_loader import load_model_builder

CONFIGURATION = dict(channels=3, patch=4, image=8, tokens=4, features=16, heads=2, hidden=32,
                     layers=1, actions=4, local_batch=32, accumulation=2, batches_per_epoch=8,
                     epochs=4, learning_rate=0.04, seed=117)
STATE_NAMES = ("step", "accumulated", "epoch", "consumed", "reward", "loss")


def initialize(directory, processes):
    settings = dict(CONFIGURATION, processes=processes)
    torch.manual_seed(settings["seed"])
    batch = settings["local_batch"] * processes
    model = load_model_builder()(settings)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], foreach=False)
    total = settings["epochs"] * settings["batches_per_epoch"]
    extra = {name: (torch.tensor(0.0) if name in ("reward", "loss", "step")
                    else torch.tensor(0, dtype=torch.int64)) for name in STATE_NAMES}
    fields = reserve_fields(model, optimizer, extra)
    with connect(directory, create=True) as space:
        for key, value in settings.items():
            write_tensor(space, "/configuration/" + key, torch.tensor(value))
        write_tensor(space, "/control/paused", torch.tensor(0, dtype=torch.int64))
        reserve_records(space, "dataloader", total, dict(
            image=torch.zeros(batch, settings["channels"], settings["image"], settings["image"]),
            sample=torch.zeros(batch, dtype=torch.int64), target=torch.zeros(batch, dtype=torch.int64)))
        reserve_records(space, "reinforcement_learning", total, dict(
            action=torch.zeros(batch, dtype=torch.int64), reward=torch.zeros(batch),
            behavior_log_probability=torch.zeros(batch), policy_step=torch.tensor(0)))
        reserve_records(space, "training", total, fields)
        names = sorted(fields.keys())
    with connect(directory) as source, connect(directory + "/checkpoint", create=True) as target:
        for key in settings:
            write_tensor(target, "/configuration/" + key, borrowed_tensor(source, "/configuration/" + key).clone())
        state = {name: borrowed_tensor(source, "/training/0/" + name).clone() for name in names}
        reserve_records(target, "training", total, state)


if __name__ == "__main__":
    initialize(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 2)
