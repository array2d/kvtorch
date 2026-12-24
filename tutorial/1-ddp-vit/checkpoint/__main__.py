import argparse
from pathlib import Path

import torch

from kvtorch.device_tensor_mapping import read_training_state
from kvtorch.host_tensor_mapping import copy_fields, scalars
from kvtorch.published_record import published_number, publishing_state, read_state
from kvtorch.shared_space import connect, exclusive
from kvtorch.shared_watch import watch_reach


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
    arguments = parser.parse_args()
    with exclusive(arguments.directory, "checkpoint"):
        checkpoint(arguments.directory, arguments.interval)
