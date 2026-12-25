import argparse
import signal
from pathlib import Path
from threading import Event

import torch
from torchvision.models.vision_transformer import VisionTransformer

from kvtorch.config import read_config
from kvtorch.kvspace import connect
from kvtorch.kvtorch import (
    batch_field,
    frozen_parameters,
    initialize_adamw,
    live_training_fields,
    own_device_storage,
    read_frozen_parameters,
    read_state,
    reserve_device,
    reserve_ring,
    reserve_state,
    scalars,
    write_tensor,
)


def settings(run):
    with connect(run) as space:
        return read_config(space, "/configuration/"), read_config(space, "/job/")


def initialize_vision(directory, archive, defaults, initial, initialize, *, frozen=False):
    cfg, job = settings(directory.parent)
    architecture = cfg["model"]
    params = dict(defaults, seed=cfg["seed"], local_batch=cfg["batch"], processes=cfg["workers_per_pod"],
                  epochs=1, accumulation=cfg["accumulation"], batches_per_epoch=cfg["steps"] * cfg["accumulation"],
                  learning_rate=cfg["lr"], shared_device=False, mixed_precision=False, compiled=False,
                  pod=job["pod"], pods=job["pods"])
    if "noise_scale" in cfg:
        params["noise_scale"] = cfg["noise_scale"]
    restore = job["restore"]
    extra = {}
    if restore["step"]:
        with connect(archive / restore["snapshot"]) as saved:
            expected = dict(job=job["job"], config=cfg, pods=job["pods"], pod=job["pod"], **restore)
            if read_config(saved, "/checkpoint/") != expected:
                raise ValueError("wrong checkpoint")
            fields = read_state(saved, "training")
            if (fields["step"].item() != restore["step"] or
                    fields["consumed"].item() != restore["step"] * cfg["accumulation"]):
                raise ValueError("wrong training cursor")
            if frozen:
                extra["frozen"] = read_frozen_parameters(saved)
    else:
        fields = initial(params, architecture)
    initialize(directory, params, architecture, fields, **extra)


MODEL = dict(image_size=8, patch_size=4, num_layers=1, num_heads=2, hidden_dim=16, mlp_dim=32, num_classes=10)


CONFIGURATION = dict(local_batch=32, accumulation=2, batches_per_epoch=8, epochs=4,
                     learning_rate=0.04, seed=117, ring_capacity=4,
                     preference_temperature=0.1, preference_beta=0.1)


def initial_state(settings, architecture=MODEL):
    torch.manual_seed(settings["seed"])
    model = VisionTransformer(**architecture)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], foreach=False)
    initialize_adamw(model, optimizer)
    scaler = torch.amp.GradScaler("cpu", enabled=settings["mixed_precision"])
    return live_training_fields(model, optimizer, scaler, step=0, accumulated=0, epoch=0, consumed=0, metrics=torch.zeros(2))


def initialize(directory, settings, architecture, fields, frozen=None):
    consumed = fields["consumed"].item()
    dimensions = ("processes", "local_batch", "accumulation", "ring_capacity", "epochs", "batches_per_epoch")
    if min(settings[key] for key in dimensions) < 1:
        raise ValueError("training dimensions must be positive")
    if settings["epochs"] * settings["batches_per_epoch"] % settings["accumulation"]:
        raise ValueError("training must end on an optimizer boundary")
    batch = settings["local_batch"] * settings["processes"]
    model = {key: value for key, value in fields.items()
             if key.startswith("parameter.") or key.endswith((".exp_avg", ".exp_avg_sq"))}
    gradients = {key: value for key, value in fields.items() if batch_field(key)}
    progress = {key: value for key, value in fields.items() if key not in model and key not in gradients}

    frozen = frozen_parameters(fields, frozen)

    def configure(kvspace):
        for key, value in frozen.items():
            write_tensor(kvspace, "/frozen/" + key, value)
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
            chosen_label=torch.empty(batch, dtype=torch.int64),
            rejected_label=torch.empty(batch, dtype=torch.int64),
            sample=torch.empty(batch, dtype=torch.int64)), consumed)
        reserve_ring(kvspace, "reference", dict(
            chosen_log_probability=torch.empty(batch),
            rejected_log_probability=torch.empty(batch),
            policy_step=torch.tensor(0)), consumed)
    with connect(directory / "checkpoint", create=True) as archive:
        configure(archive)
        reserve_state(archive, "training", fields)


def resume(directory, checkpoint):
    with connect(checkpoint) as archive:
        settings = scalars(archive, "/configuration/")
        architecture = scalars(archive, "/model/")
        fields = read_state(archive, "training")
        frozen = read_frozen_parameters(archive)
    initialize(directory, settings, architecture, fields, frozen)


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
        initialize_vision(arguments.directory, arguments.cluster, CONFIGURATION, initial_state,
                                  initialize, frozen=True)
    elif arguments.hold_only:
        if arguments.shared_device or arguments.compiled or arguments.mixed_precision:
            parser.error("--hold-only takes no execution settings")
    elif arguments.resume_from:
        if arguments.shared_device or arguments.compiled or arguments.mixed_precision:
            parser.error("the checkpoint supplies all execution settings")
        resume(arguments.directory, arguments.resume_from)
    else:
        settings = dict(CONFIGURATION, processes=arguments.processes, shared_device=arguments.shared_device,
                        compiled=arguments.compiled, mixed_precision=arguments.mixed_precision)
        initialize(arguments.directory, settings, MODEL, initial_state(settings))
    hold(arguments.directory)
