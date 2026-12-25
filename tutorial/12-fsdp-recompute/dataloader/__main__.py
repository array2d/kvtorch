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
    "austen": ("https://www.gutenberg.org/cache/epub/1342/pg1342.txt",
        "db9ada266958b1876bb95abedc2e9531813daafcb2ff9c6cf1218d1bfe856883"),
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


def settings(run):
    with connect(run) as space:
        return read_config(space, "/configuration/"), read_config(space, "/job/")


if __name__ == "__main__":
    if sys.argv[1:] == ["--download"]:
        for name in FILES:
            print(raw(name, download=True))
        sys.exit(0)
    run = Path(sys.argv[1])
    cfg, _ = settings(run)
    tokens = torch.frombuffer(bytearray(raw(cfg["dataset"]).read_bytes()), dtype=torch.uint8)
    with connect(run / "input", create=True) as space:
        write_tensor(space, "/input/tokens", tokens)
    (run / "input-ready").touch()
