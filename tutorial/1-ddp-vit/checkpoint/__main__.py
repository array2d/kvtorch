import argparse
from pathlib import Path

import torch

from kvtorch.config import read_config, write_config
from kvtorch.kvspace import (
    connect,
    exclusive,
    published_number,
    store_counter,
    watch_reach,
)
from kvtorch.kvtorch import (
    copy_fields,
    publishing_state,
    read_frozen_parameters,
    read_state,
    read_training_state,
    reserve_state,
    scalars,
    write_tensor,
)


def settings(run):
    with connect(run) as space:
        return read_config(space, "/configuration/"), read_config(space, "/job/")


def checkpoint_vision(run, archive, frozen=False):
    torch.cuda.synchronize()  # Establish a CUDA context before importing a device mapping.
    cfg, job = settings(run)
    step = job["restore"]["step"]
    archive.mkdir(parents=True, exist_ok=True)
    watch_reach(run, "/control/ready", 1)
    while step < cfg["steps"]:
        step = watch_reach(run, "/control/requested", step + 1)
        number = step * cfg["accumulation"]
        watch_reach(run / "live", "/training/published", number)
        with connect(run / "live") as source:
            fields = read_training_state(source)
            if (published_number(source, "training") != number or fields["step"].item() != step
                    or fields["consumed"].item() != number):
                raise ValueError("checkpoint boundary missed")
            weights = read_frozen_parameters(source) if frozen else {}
        snapshot = f"{job['session']}-{step}"
        with connect(archive / snapshot, create=True) as saved:
            write_config(saved, "/checkpoint/", dict(job=job["job"], config=cfg, pod=job["pod"],
                         pods=job["pods"], snapshot=snapshot, step=step))
            for key, value in weights.items():
                write_tensor(saved, "/frozen/" + key, value)
            reserve_state(saved, "training", fields, number, indexed=True)
        del fields
        with connect(run) as space:
            store_counter(space, "/control/saved", step)


def checkpoint(directory, interval):
    if interval < 1:
        raise ValueError("checkpoint interval must be positive")
    archive = directory / "checkpoint"
    with connect(archive) as target:
        settings = scalars(target, "/configuration/")
        count = published_number(target, "training")
        consumed = read_state(target, "training")["consumed"].item()
    total = settings["epochs"] * settings["batches_per_epoch"]
    stream = torch.cuda.Stream()
    while consumed < total:
        watch_reach(directory, "/training/published", min(consumed + interval, total))
        count += 1
        with publishing_state(archive, "training", count) as destination:
            with connect(directory) as source:
                fields = read_training_state(source)
            with torch.cuda.stream(stream):
                copy_fields(destination, fields, non_blocking=True)
            stream.synchronize()
            consumed = fields["consumed"].item()
            del fields
        print(f"checkpoint={count} consumed={consumed}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--interval", type=int, default=8)
    parser.add_argument("--cluster", type=Path)
    arguments = parser.parse_args()
    if arguments.cluster:
        checkpoint_vision(arguments.directory, arguments.cluster, frozen=False)
        raise SystemExit(0)
    with exclusive(arguments.directory, "checkpoint"):
        checkpoint(arguments.directory, arguments.interval)
