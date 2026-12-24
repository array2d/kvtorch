import sys
from pathlib import Path

import torch
from torchvision.models.vision_transformer import VisionTransformer

from kvtorch.host_tensor_mapping import write_tensor
from kvtorch.published_record import reserve_state
from kvtorch.shared_ring_buffer import reserve_ring
from kvtorch.shared_space import connect
from kvtorch.training_state_binding import initialize_adamw, state_fields

MODEL = dict(image_size=8, patch_size=4, num_layers=1, num_heads=2, hidden_dim=16, mlp_dim=32, num_classes=4)
CONFIGURATION = dict(local_batch=32, accumulation=2, batches_per_epoch=8, epochs=4,
                     learning_rate=0.04, seed=117, ring_capacity=4)


def initialize(directory, processes):
    settings = dict(CONFIGURATION, processes=processes)
    torch.manual_seed(settings["seed"])
    model = VisionTransformer(**MODEL)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], foreach=False)
    initialize_adamw(model, optimizer)
    fields = state_fields(model, optimizer, step=0, accumulated=0, epoch=0, consumed=0, reward=0., loss=0.)
    for destination in (directory, directory / "checkpoint"):
        with connect(destination, create=True) as space:
            for root, parameters in (("configuration", settings), ("model", MODEL)):
                for key, value in parameters.items():
                    dtype = {int: torch.int64, float: torch.float64}[type(value)]
                    write_tensor(space, f"/{root}/{key}", torch.tensor(value, dtype=dtype))
            reserve_state(space, "training", fields)
    batch = settings["local_batch"] * processes
    with connect(directory) as space:
        write_tensor(space, "/control/paused", torch.tensor(0, dtype=torch.uint64))
        reserve_ring(space, "dataloader", settings["ring_capacity"], dict(
            image=torch.empty(batch, 3, MODEL["image_size"], MODEL["image_size"]),
            sample=torch.empty(batch, dtype=torch.int64), target=torch.empty(batch, dtype=torch.int64)))
        reserve_ring(space, "reinforcement_learning", settings["ring_capacity"], dict(
            action=torch.empty(batch, dtype=torch.int64), reward=torch.empty(batch),
            behavior_log_probability=torch.empty(batch), policy_step=torch.tensor(0)))


if __name__ == "__main__":
    initialize(Path(sys.argv[1]), int(sys.argv[2]))
