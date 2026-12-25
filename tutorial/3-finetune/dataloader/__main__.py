import gzip
import hashlib
import os
import sys
import tempfile
from pathlib import Path
from urllib.request import urlopen

import torch
from torch.nn.functional import interpolate
from torch.utils.data import DataLoader, TensorDataset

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
    "fashion": ("https://storage.googleapis.com/tensorflow/tf-keras-datasets/train-images-idx3-ubyte.gz",
        "3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84"),
    "fashionlabel": ("https://storage.googleapis.com/tensorflow/tf-keras-datasets/train-labels-idx1-ubyte.gz",
        "a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845"),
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


def load_dataset(key):
    if key != "fashion":
        raise ValueError(key)
    def idx(name, offset):
        with gzip.open(raw(name)) as f:
            return torch.frombuffer(bytearray(f.read()), dtype=torch.uint8, offset=offset)
    return idx(key, 16).view(-1, 28, 28), idx(key + "label", 8).long()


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


def vision_input(directory, ring):
    cfg, job = settings(Path(directory).parent)
    images, labels = load_dataset(cfg["dataset"])
    workers, batch = cfg["workers_per_pod"], cfg["batch"]
    batches = indices(len(images), cfg["seed"], job["pods"] * workers, batch,
                      cfg["steps"] * cfg["accumulation"])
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


def load(directory):
    if os.environ.get("KVTORCH_CLUSTER"):
        return vision_input(directory, "dataloader")
    with connect(directory) as kvspace:
        settings = scalars(kvspace, "/configuration/")
        model = scalars(kvspace, "/model/")
        begin = load_counter(kvspace, "/dataloader/written")
    batch = settings["local_batch"] * settings["processes"]
    size = batch * settings["batches_per_epoch"]
    generator = torch.Generator().manual_seed(settings["seed"])
    images = torch.randn(size, 3, model["image_size"], model["image_size"], generator=generator)
    features = torch.nn.functional.adaptive_avg_pool2d(images, model["patch_size"]).flatten(1)
    teacher = torch.randn(features.shape[1], model["num_classes"], generator=generator)
    targets = (features @ teacher).argmax(1)
    dataset = TensorDataset(torch.arange(size), images, targets)
    for epoch in range(begin // settings["batches_per_epoch"], settings["epochs"]):
        generator.manual_seed(settings["seed"] + epoch)
        batches = DataLoader(dataset, batch_size=batch, shuffle=True, generator=generator)
        for index, (sample, image, target) in enumerate(batches, 1):
            number = epoch * len(batches) + index
            if number <= begin:
                continue
            write_ring(directory, "dataloader", number, dict(sample=sample, image=image, target=target))


if __name__ == "__main__":
    if sys.argv[1:] == ["--download"]:
        for name in FILES:
            print(raw(name, download=True))
        sys.exit(0)
    with exclusive(sys.argv[1], "dataloader"):
        load(sys.argv[1])
