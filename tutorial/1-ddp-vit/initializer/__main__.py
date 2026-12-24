import argparse
from pathlib import Path

import torch
from torchvision.models.vision_transformer import VisionTransformer

from kvtorch.host_tensor_mapping import scalars, write_tensor
from kvtorch.published_record import read_state, reserve_state
from kvtorch.shared_ring_buffer import reserve_ring
from kvtorch.shared_space import connect
from kvtorch.training_state_binding import initialize_adamw, live_training_fields

MODEL = dict(image_size=8, patch_size=4, num_layers=1, num_heads=2, hidden_dim=16, mlp_dim=32, num_classes=4)
CONFIGURATION = dict(local_batch=32, accumulation=2, batches_per_epoch=8, epochs=4,
                     learning_rate=0.04, seed=117, ring_capacity=4)


def initial_state(settings):
    torch.manual_seed(settings["seed"])
    model = VisionTransformer(**MODEL)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], foreach=False)
    initialize_adamw(model, optimizer)
    scaler = torch.amp.GradScaler("cpu", enabled=settings["mixed_precision"])
    return live_training_fields(model, optimizer, scaler, step=0, accumulated=0, epoch=0, consumed=0, reward=0., loss=0.)


def initialize(directory, settings, architecture, fields):
    consumed = fields["consumed"].item()
    dimensions = ("processes", "local_batch", "accumulation", "ring_capacity", "epochs", "batches_per_epoch")
    if min(settings[key] for key in dimensions) < 1:
        raise ValueError("training dimensions must be positive")
    if settings["epochs"] * settings["batches_per_epoch"] % settings["accumulation"]:
        raise ValueError("training must end on an optimizer boundary")
    batch = settings["local_batch"] * settings["processes"]
    for destination in (directory, directory / "checkpoint"):
        with connect(destination, create=True) as space:
            for root, parameters in (("configuration", settings), ("model", architecture)):
                for key, value in parameters.items():
                    dtype = {bool: torch.bool, int: torch.int64, float: torch.float64}[type(value)]
                    write_tensor(space, f"/{root}/{key}", torch.tensor(value, dtype=dtype))
            reserve_state(space, "training", fields, consumed if destination == directory else 0)
            if destination == directory:
                if settings["device_mapping"]:
                    from kvtorch.device_tensor_mapping import reserve_device
                    reserve_device(space, dict(
                        model={key: value for key, value in fields.items()
                               if key.startswith("parameter.") or key.endswith((".exp_avg", ".exp_avg_sq"))},
                        gradient={key: value for key, value in fields.items() if key.startswith("gradient.")}))
                write_tensor(space, "/control/paused", torch.tensor(0, dtype=torch.uint64))
                write_tensor(space, "/control/admitted", torch.tensor(consumed, dtype=torch.uint64))
                reserve_ring(space, "dataloader", dict(
                    image=torch.empty(batch, 3, architecture["image_size"], architecture["image_size"]),
                    sample=torch.empty(batch, dtype=torch.int64), target=torch.empty(batch, dtype=torch.int64)), consumed)
                reserve_ring(space, "reinforcement_learning", dict(
                    action=torch.empty(batch, dtype=torch.int64), reward=torch.empty(batch),
                    behavior_log_probability=torch.empty(batch), policy_step=torch.tensor(0)), consumed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--processes", type=int)
    source.add_argument("--resume-from", type=Path)
    parser.add_argument("--shared-device", action="store_true")
    parser.add_argument("--device-mapping", action="store_true")
    parser.add_argument("--compiled", action="store_true")
    parser.add_argument("--mixed-precision", action="store_true")
    arguments = parser.parse_args()
    if arguments.resume_from:
        if arguments.device_mapping or arguments.shared_device or arguments.compiled or arguments.mixed_precision:
            parser.error("the checkpoint supplies all execution settings")
        with connect(arguments.resume_from) as archive:
            settings = scalars(archive, "/configuration/")
            architecture = scalars(archive, "/model/")
            fields = read_state(archive, "training")
        initialize(arguments.directory, settings, architecture, fields)
    else:
        settings = dict(CONFIGURATION, processes=arguments.processes, shared_device=arguments.shared_device,
                        device_mapping=arguments.device_mapping, compiled=arguments.compiled, mixed_precision=arguments.mixed_precision)
        initialize(arguments.directory, settings, MODEL, initial_state(settings))
