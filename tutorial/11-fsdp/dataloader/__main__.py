"""Publish the byte corpus once per pod. Ranks take disjoint windows."""
import sys
from pathlib import Path

from tutorial.common.cluster import settings
from tutorial.common.datasets import raw
from kvtorch.kvspace import connect
from kvtorch.kvtorch import write_tensor
import torch


if __name__ == "__main__":
    run = Path(sys.argv[1])
    cfg, _ = settings(run)
    tokens = torch.frombuffer(bytearray(raw(cfg["dataset"]).read_bytes()), dtype=torch.uint8)
    with connect(run / "input", create=True) as space:
        write_tensor(space, "/input/tokens", tokens)
    (run / "input-ready").touch()
