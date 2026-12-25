import hashlib
import os
import sys
import tempfile
from pathlib import Path
from urllib.request import urlopen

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
    "k49": ("https://codh.rois.ac.jp/kmnist/dataset/k49/k49-train-imgs.npz",
        "1c42adc463ed8efe598cf002f6ecafbca6d8c38f0551f7a35e0b23755fca1c8d"),
    "k49label": ("https://codh.rois.ac.jp/kmnist/dataset/k49/k49-train-labels.npz",
        "fbfef4750ce9aa70b6072f0bca7daa9e80e2d79b379d5ae923265a63396260e4"),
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
    if key != "k49":
        raise ValueError(key)
    def array(name):
        with np.load(raw(name), allow_pickle=False) as data:
            return torch.from_numpy(data["arr_0"])
    return array(key), array(key + "label").long()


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


def synthesize(directory):
    ring = "synthesizer"
    if os.environ.get("KVTORCH_CLUSTER"):
        cfg, job = settings(Path(directory).parent)
        epochs = 1
        steps = cfg["steps"] * cfg["accumulation"]
    else:
        with connect(directory) as space:
            cfg = scalars(space, "/configuration/")
            cfg["model"] = scalars(space, "/model/")
        cfg.update(dataset="k49", workers_per_pod=cfg["processes"], batch=cfg["local_batch"])
        job = dict(pods=1, pod=0)
        epochs, steps = cfg["epochs"], cfg["batches_per_epoch"]

    images, labels = load_dataset(cfg["dataset"])
    if cfg["model"]["num_classes"] != 49:
        raise ValueError("incompatible classifier head, start a new run for k49")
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
        g = torch.Generator().manual_seed(cfg["seed"] + index * job["pods"] + job["pod"])
        x.add_(torch.randn(x.shape, generator=g), alpha=cfg["noise_scale"]).clamp_(0, 1)
        write_ring(directory, ring, index + 1, fields)
    print(f"dataset={cfg['dataset']} rows={len(labels)} pod={job['pod']} batches={len(batches)-start}", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--download"]:
        for name in FILES:
            print(raw(name))
        sys.exit(0)
    with exclusive(sys.argv[1], "synthesizer"):
        synthesize(sys.argv[1])
