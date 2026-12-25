import argparse
from pathlib import Path

import torch

from tutorial.common import cluster
from kvtorch.kvspace import connect, exclusive, published_number, watch_reach
from kvtorch.kvtorch import copy_fields, publishing_state, read_state, read_training_state, scalars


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
        cluster.checkpoint_vision(arguments.directory, arguments.cluster, frozen=False)
        raise SystemExit(0)
    with exclusive(arguments.directory, "checkpoint"):
        checkpoint(arguments.directory, arguments.interval)
