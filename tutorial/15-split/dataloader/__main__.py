"""Publish the byte corpus once per pod. Ranks take disjoint windows."""

import hashlib
import os
import sys
import tempfile
from pathlib import Path
from urllib.request import urlopen

import torch

from kvtorch.config import read_config
from kvtorch.kvspace import (
    connect,
)
from kvtorch.kvtorch import (
    write_tensor,
)

FILES = {
    "austen": (
        "https://www.gutenberg.org/cache/epub/1342/pg1342.txt",
        "db9ada266958b1876bb95abedc2e9531813daafcb2ff9c6cf1218d1bfe856883",
    ),
}


def raw(key, download=False):
    folder = Path(os.environ["KVTORCH_DATA"]) / "raw"
    path = folder / key
    url, digest = FILES[key]
    if not path.exists() and download:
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


def corpus(cfg):
    return torch.frombuffer(bytearray(raw(cfg["dataset"]).read_bytes()), dtype=torch.uint8)


def windows(tokens, cfg, rank, world):
    batch, length = cfg["batch"], cfg["length"]
    count = (len(tokens) - 1) // length
    group = batch * world
    if group > count:
        raise ValueError("not enough non-overlapping windows for the global microbatch")
    rows = cfg["steps"] * cfg["accumulation"]
    offsets = (cfg["seed"] + torch.arange(rows)[:, None] * group + rank * batch + torch.arange(batch)) % count
    # Materialize real windows once per rank. Successive passes wrap at the corpus boundary.
    data = tokens.unfold(0, length + 1, length)[offsets]
    return offsets, data


if __name__ == "__main__":
    if sys.argv[1:] == ["--download"]:
        print(raw("austen", True))
        sys.exit(0)
    run = Path(sys.argv[1])
    with connect(run) as space:
        cfg = read_config(space, "/configuration/")
        job = read_config(space, "/job/")
    tokens = corpus(cfg)
    with connect(run / "input", create=True) as space:
        workers = cfg["workers_per_pod"]
        first = job["pod"] * workers
        for rank in range(first, first + workers):
            offsets, data = windows(tokens, cfg, rank, workers * job["pods"])
            root = f"/input/rank/@uint32:{rank}/"
            write_tensor(space, root + "sample", offsets)
            write_tensor(space, root + "tokens", data)
    (run / "input-ready").touch()
