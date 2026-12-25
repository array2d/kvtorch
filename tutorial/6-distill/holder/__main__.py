import argparse
import hashlib
import os
import signal
import tempfile
from pathlib import Path
from threading import Event
from urllib.request import urlopen

import numpy as np
import torch
from torch.nn.functional import interpolate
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

FILES = {
    "mnist": ("https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz",
        "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"),
}


def raw(key):
    folder = Path(os.environ.get("KVTORCH_DATA", Path.home() / ".cache" / "kvtorch")) / "raw"
    path = folder / key
    url, digest = FILES[key]
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            source = Path(temp) / key
            with urlopen(url, timeout=120) as response:
                source.write_bytes(response.read())
            if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
                raise ValueError(f"unexpected download: {url}")
            source.replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"unexpected dataset content: {path}")
    return path


def load_dataset(key):
    if key != "mnist":
        raise ValueError(key)
    with np.load(raw(key), allow_pickle=False) as data:
        return torch.from_numpy(data["x_train"]), torch.from_numpy(data["y_train"]).long()


def image_batch(images, ids, size):
    batch = images[ids]
    if batch.dtype == torch.uint8:
        batch = batch.float() / 255
    if batch.ndim == 3:
        batch = batch[:, None]
    batch = interpolate(batch, size=(size, size), mode="bilinear", align_corners=False)
    return batch.expand(-1, 3, -1, -1).contiguous()


def settings(run):
    with connect(run) as space:
        return read_config(space, "/configuration/"), read_config(space, "/job/")


def teacher(model, cfg):
    # Fit the frozen teacher on a deterministic prefix of the training split.
    images, labels = load_dataset(cfg["dataset"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, foreach=False)
    for ids in torch.arange(256).split(32):
        optimizer.zero_grad(set_to_none=True)
        logits = model(image_batch(images, ids, cfg["model"]["image_size"]))
        torch.nn.functional.cross_entropy(logits, labels[ids]).backward()
        optimizer.step()
    return {"parameter." + k: v.detach() for k, v in model.named_parameters()}


def initialize_vision(directory, archive, defaults, initial, initialize, *, frozen=False, teacher_model=None):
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
        if teacher_model:
            extra["frozen"] = teacher(teacher_model(**architecture), cfg)
    initialize(directory, params, architecture, fields, **extra)


MODEL = dict(image_size=8, patch_size=4, num_layers=1, num_heads=2, hidden_dim=16, mlp_dim=32, num_classes=10)


CONFIGURATION = dict(local_batch=32, accumulation=2, batches_per_epoch=8, epochs=4,
                     learning_rate=0.04, seed=117, ring_capacity=4, temperature=2.0)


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
            sample=torch.empty(batch, dtype=torch.int64)), consumed)
        reserve_ring(kvspace, "teacher", dict(
            logits=torch.empty(batch, architecture["num_classes"]),
            policy_step=torch.tensor(0, dtype=torch.int64)), consumed)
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
                                  initialize, frozen=True, teacher_model=VisionTransformer)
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
        fields = initial_state(settings)
        frozen = teacher(VisionTransformer(**MODEL), dict(dataset="mnist", model=MODEL))
        initialize(arguments.directory, settings, MODEL, fields, frozen)
    hold(arguments.directory)
