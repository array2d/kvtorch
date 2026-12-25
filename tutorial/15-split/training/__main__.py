"""Consume a pod-local corpus. The checkpoint process validates each snapshot."""

import sys
from pathlib import Path

if __package__:
    from .engine import run_training
else:
    from engine import run_training
from kvtorch.kvspace import connect
from kvtorch.kvtorch import _value


def load(run, cfg, rank, world):
    with connect(run / "input") as space:
        root = f"/input/rank/@uint32:{rank}/"
        # Read directly from the mapped body. The only token copy is host to device.
        return _value(space, root + "sample").clone(), _value(space, root + "tokens").cuda()


if __name__ == "__main__":
    run_training(Path(sys.argv[1]), Path(sys.argv[2]), load, None, "split")
