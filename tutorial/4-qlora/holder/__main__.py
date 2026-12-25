import argparse
import signal
from pathlib import Path
from threading import Event

import torch
from torchvision.models.vision_transformer import VisionTransformer

from tutorial.common import cluster
from kvtorch.kvspace import connect
from kvtorch.kvtorch import (
    batch_field, initialize_adamw, live_training_fields, own_device_storage, read_state,
    reserve_device, reserve_ring, reserve_state, scalars, write_tensor,
)

MODEL = dict(image_size=8, patch_size=4, num_layers=1, num_heads=2, hidden_dim=16, mlp_dim=32, num_classes=4)
CONFIGURATION = dict(local_batch=32, accumulation=2, batches_per_epoch=8, epochs=4,
                     learning_rate=0.04, seed=117, ring_capacity=4, rank=4)


class LowRankAdapter(torch.nn.Module):
    def __init__(self, base, rank):
        super().__init__()
        self.base = base
        self.down = torch.nn.Linear(base.in_features, rank, bias=False)
        self.up = torch.nn.Linear(rank, base.out_features, bias=False)
        torch.nn.init.zeros_(self.up.weight)

    def forward(self, input):
        return self.base(input) + self.up(self.down(input))


def lora_model(architecture, rank):
    model = VisionTransformer(**architecture)
    model.heads.head = LowRankAdapter(model.heads.head, rank)
    return model


def trainable_parameters(model):
    return [(name, parameter) for name, parameter in model.named_parameters()
            if ".down." in name or ".up." in name]


def initial_state(settings, architecture=MODEL):
    torch.manual_seed(settings["seed"])
    model = lora_model(architecture, settings["rank"])
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for _, parameter in trainable_parameters(model):
        parameter.requires_grad_(True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], foreach=False)
    initialize_adamw(model, optimizer)
    scaler = torch.amp.GradScaler("cpu", enabled=settings["mixed_precision"])
    return live_training_fields(model, optimizer, scaler, step=0, accumulated=0, epoch=0, consumed=0, metrics=torch.zeros(2))


def initialize(directory, settings, architecture, fields):
    consumed = fields["consumed"].item()
    dimensions = ("processes", "local_batch", "accumulation", "ring_capacity", "epochs", "batches_per_epoch", "rank")
    if min(settings[key] for key in dimensions) < 1:
        raise ValueError("training dimensions must be positive")
    if settings["epochs"] * settings["batches_per_epoch"] % settings["accumulation"]:
        raise ValueError("training must end on an optimizer boundary")
    batch = settings["local_batch"] * settings["processes"]
    model = {key: value for key, value in fields.items()
             if key.startswith("parameter.") or key.endswith((".exp_avg", ".exp_avg_sq"))}
    gradients = {key: value for key, value in fields.items() if batch_field(key)}
    progress = {key: value for key, value in fields.items() if key not in model and key not in gradients}

    def configure(kvspace):
        for root, parameters in (("configuration", settings), ("model", architecture)):
            for key, value in parameters.items():
                dtype = {bool: torch.bool, int: torch.int64, float: torch.float64}[type(value)]
                write_tensor(kvspace, f"/{root}/{key}", torch.tensor(value, dtype=dtype))

    with connect(directory, create=True) as kvspace:
        configure(kvspace)
        reserve_state(kvspace, "training", progress, consumed)
        reserve_device(kvspace, dict(model=model, gradient=gradients))
        write_tensor(kvspace, "/control/paused", torch.tensor(0, dtype=torch.uint64))
        write_tensor(kvspace, "/control/admitted", torch.tensor(consumed, dtype=torch.uint64))
        reserve_ring(kvspace, "dataloader", dict(
            image=torch.empty(batch, 3, architecture["image_size"], architecture["image_size"]),
            sample=torch.empty(batch, dtype=torch.int64), target=torch.empty(batch, dtype=torch.int64)), consumed)
    with connect(directory / "checkpoint", create=True) as archive:
        configure(archive)
        reserve_state(archive, "training", fields)


def hold(directory):
    stopped = Event()
    signal.signal(signal.SIGTERM, lambda *_: stopped.set())
    with own_device_storage(directory):
        (directory / "device-ready").touch()
        print("device storage ready", flush=True)
        stopped.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--processes", type=int)
    source.add_argument("--resume-from", type=Path)
    source.add_argument("--cluster", type=Path)
    source.add_argument("--hold-only", action="store_true")
    parser.add_argument("--shared-device", action="store_true")
    parser.add_argument("--compiled", action="store_true")
    parser.add_argument("--mixed-precision", action="store_true")
    arguments = parser.parse_args()
    if arguments.cluster:
        cluster.initialize_vision(arguments.directory, arguments.cluster, CONFIGURATION, initial_state,
                                  initialize)
    elif arguments.hold_only:
        if arguments.shared_device or arguments.compiled or arguments.mixed_precision:
            parser.error("--hold-only takes no execution settings")
    elif arguments.resume_from:
        if arguments.shared_device or arguments.compiled or arguments.mixed_precision:
            parser.error("the checkpoint supplies all execution settings")
        with connect(arguments.resume_from) as archive:
            settings = scalars(archive, "/configuration/")
            architecture = scalars(archive, "/model/")
            fields = read_state(archive, "training")
        initialize(arguments.directory, settings, architecture, fields)
    else:
        settings = dict(CONFIGURATION, processes=arguments.processes, shared_device=arguments.shared_device,
                        compiled=arguments.compiled, mixed_precision=arguments.mixed_precision)
        initialize(arguments.directory, settings, MODEL, initial_state(settings))
    hold(arguments.directory)
