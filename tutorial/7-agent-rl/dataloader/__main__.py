import hashlib
import io
import os
import sys
import tempfile
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import torch
from torch.nn.functional import interpolate

from kvtorch.config import read_config
from kvtorch.kvspace import (
    connect,
    exclusive,
    load_counter,
)
from kvtorch.kvtorch import (
    scalars,
    write_ring,
)

FILES = {
    "libras": ("https://archive.ics.uci.edu/static/public/181/libras+movement.zip",
        "486f22f63919002a991be4042d7c7489a56cbd5f40f2930a24f80744c93e7105"),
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


def table(key, member, delimiter=",", skip=0):
    with ZipFile(raw(key)) as data:
        return torch.from_numpy(np.loadtxt(io.BytesIO(data.read(member)), dtype=np.float32,
                                           delimiter=delimiter, skiprows=skip))


def trajectories(x, scale):
    points = x.reshape(len(x), -1, 2) / scale
    alpha = torch.linspace(0, 1, 40)[:, None]
    coords = torch.lerp(points[:, :-1, None, :], points[:, 1:, None, :], alpha)
    col, row = (coords * 31).round().long().clamp(0, 31).flatten(1, 2).unbind(-1)
    result = torch.zeros(len(x), 32 * 32)
    result.scatter_(1, (31 - row) * 32 + col, 1.)
    return result.view(-1, 32, 32)


def load_dataset(key):
    if key != "libras":
        raise ValueError(key)
    data = table(key, "movement_libras.data")
    return trajectories(data[:, :-1], 1), data[:, -1].long() - 1


def image_batch(images, ids, size):
    batch = images[ids]
    if batch.dtype == torch.uint8:
        batch = batch.float() / 255
    if batch.ndim == 3:
        batch = batch[:, None]
    batch = interpolate(batch, size=(size, size), mode="bilinear", align_corners=False)
    return batch.expand(-1, 3, -1, -1).contiguous()


def indices(count, seed, world, batch, steps):
    if batch * world * steps > count:
        raise ValueError(f"need {batch * world * steps} distinct examples, only {count} available")
    ids = torch.randperm(count, generator=torch.Generator().manual_seed(seed))
    return ids[:batch * world * steps].view(steps, world, batch)


def settings(run):
    with connect(run) as space:
        return read_config(space, "/configuration/"), read_config(space, "/job/")


def load(directory):
    ring = "dataloader"
    if os.environ.get("KVTORCH_CLUSTER"):
        cfg, job = settings(Path(directory).parent)
        epochs = 1
        steps = cfg["steps"] * cfg["accumulation"]
    else:
        with connect(directory) as space:
            cfg = scalars(space, "/configuration/")
            cfg["model"] = scalars(space, "/model/")
        cfg.update(dataset="libras", workers_per_pod=cfg["processes"], batch=cfg["local_batch"])
        job = dict(pods=1, pod=0)
        epochs, steps = cfg["epochs"], cfg["batches_per_epoch"]

    images, labels = load_dataset(cfg["dataset"])
    if cfg["model"]["num_classes"] != 15:
        raise ValueError("incompatible classifier head, start a new run for libras")
    workers, batch = cfg["workers_per_pod"], cfg["batch"]
    # Reconstruct the same row IDs after a restart, including partial epochs.
    batches = torch.cat([indices(len(images), cfg["seed"] + epoch, job["pods"] * workers, batch, steps)
                         for epoch in range(epochs)])
    first = job["pod"] * workers
    with connect(directory) as space:
        start = load_counter(space, f"/{ring}/written")
    for index in range(start, len(batches)):
        sample = batches[index, first:first + workers].flatten()
        x = image_batch(images, sample, cfg["model"]["image_size"])
        y = labels[sample]
        fields = dict(sample=sample, image=x)
        fields["target"] = y
        write_ring(directory, ring, index + 1, fields)
    print(f"dataset={cfg['dataset']} rows={len(labels)} pod={job['pod']} batches={len(batches)-start}", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--download"]:
        for name in FILES:
            print(raw(name))
        sys.exit(0)
    with exclusive(sys.argv[1], "dataloader"):
        load(sys.argv[1])
