"""Public training sets for the independent tutorials. Keep raw files local to each pod."""
import argparse
import gzip
import hashlib
import io
import os
from pathlib import Path
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import torch
from torch.nn.functional import interpolate

FILES = {
    "alice": ("https://www.gutenberg.org/cache/epub/11/pg11.txt",
        "01b38ea4c710a84bc18d0bd41271a5a1a92b94e97b2812f4dece97d4a694725e"),
    "austen": ("https://www.gutenberg.org/cache/epub/1342/pg1342.txt",
        "db9ada266958b1876bb95abedc2e9531813daafcb2ff9c6cf1218d1bfe856883"),
    "shelley": ("https://www.gutenberg.org/cache/epub/84/pg84.txt",
        "2b97b7f8aad508649481d8dd4f6b54f9b965ddb3ba634e9151c815f537b49e42"),
    "opt": ("https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip",
        "0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0"),
    "pen": ("https://archive.ics.uci.edu/static/public/81/pen+based+recognition+of+handwritten+digits.zip",
        "1e02bea023613c2b11c9492f6f34caf975420455934f3527d270cee9a1f03b64"),
    "semeion": ("https://archive.ics.uci.edu/static/public/178/semeion+handwritten+digit.zip",
        "6fb091394714cddda5751d4e1c2781ab094e7cf15de07917fb40e581f19efc75"),
    "mnist": ("https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz",
        "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"),
    "fashion": ("https://storage.googleapis.com/tensorflow/tf-keras-datasets/train-images-idx3-ubyte.gz",
        "3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84"),
    "fashionlabel": ("https://storage.googleapis.com/tensorflow/tf-keras-datasets/train-labels-idx1-ubyte.gz",
        "a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845"),
    "kmnist": ("https://codh.rois.ac.jp/kmnist/dataset/kmnist/kmnist-train-imgs.npz",
        "11d69e17c8fd294905864aef177fd10c2185e5a3655f4da03d72ea5a64c17a72"),
    "k49": ("https://codh.rois.ac.jp/kmnist/dataset/k49/k49-train-imgs.npz",
        "1c42adc463ed8efe598cf002f6ecafbca6d8c38f0551f7a35e0b23755fca1c8d"),
    "sat": ("https://archive.ics.uci.edu/static/public/146/statlog+landsat+satellite.zip",
        "7c54e0e11c872a1b0b647da370d596dcb06746159cce4121d92ccd70b7d7ce3c"),
    "wine": ("https://archive.ics.uci.edu/static/public/186/wine+quality.zip",
        "3ed56667f4b828242bd732d7d1dd7f2861e54432239d7fa63877014cbb0304d4"),
    "kmnistlabel": ("https://codh.rois.ac.jp/kmnist/dataset/kmnist/kmnist-train-labels.npz",
        "a325c877035602cb9b9ba54f4194a2a1b5f718026a463db5b5e0cdc124c03720"),
    "k49label": ("https://codh.rois.ac.jp/kmnist/dataset/k49/k49-train-labels.npz",
        "fbfef4750ce9aa70b6072f0bca7daa9e80e2d79b379d5ae923265a63396260e4"),
    "libras": ("https://archive.ics.uci.edu/static/public/181/libras+movement.zip",
        "486f22f63919002a991be4042d7c7489a56cbd5f40f2930a24f80744c93e7105"),
}
BOOKS = ("alice", "austen", "shelley")
SETS = ("opt", "pen", "fashion", "kmnist", "semeion", "mnist", "libras", "k49", "sat", "wine") + BOOKS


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


def load(key):
    if key in BOOKS:
        tokens = torch.frombuffer(bytearray(raw(key).read_bytes()), dtype=torch.uint8)
        return tokens[:-1], tokens[1:]
    if key == "mnist":
        with np.load(raw(key), allow_pickle=False) as data:
            return torch.from_numpy(data["x_train"]), torch.from_numpy(data["y_train"]).long()
    if key in ("kmnist", "k49"):
        def array(name):
            with np.load(raw(name), allow_pickle=False) as data:
                return torch.from_numpy(data["arr_0"])
        return array(key), array(key + "label").long()
    if key == "fashion":
        def idx(name, offset):
            with gzip.open(raw(name)) as f:
                return torch.frombuffer(bytearray(f.read()), dtype=torch.uint8, offset=offset)
        return idx(key, 16).view(-1, 28, 28), idx(key + "label", 8).long()
    if key == "opt":
        data = table(key, "optdigits.tra")
        return data[:, :-1].reshape(-1, 8, 8) / 16, data[:, -1].long()
    if key == "pen":
        data = table(key, "pendigits.tra")
        return trajectories(data[:, :-1], 100), data[:, -1].long()
    if key == "libras":
        data = table(key, "movement_libras.data")
        return trajectories(data[:, :-1], 1), data[:, -1].long() - 1
    if key == "semeion":
        data = table(key, "semeion.data", None)
        return data[:, :256].view(-1, 16, 16), data[:, 256:].argmax(1)
    if key == "sat":
        data = table(key, "sat.trn", None)
        images = data[:, :-1].reshape(-1, 3, 3, 4).permute(0, 3, 1, 2)[:, :3]
        return images / 255, torch.unique(data[:, -1], return_inverse=True)[1]
    if key == "wine":
        data = table(key, "winequality-red.csv", ";", 1)
        x = data[:, :-1]
        return (x - x.mean(0)) / x.std(0), data[:, -1:]
    raise ValueError(key)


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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    parser.add_argument("names", nargs="*")
    args = parser.parse_args()
    for name in args.names or SETS:
        if name not in SETS:
            parser.error(name)
        if args.download:
            raw(name, True)
            if name + "label" in FILES:
                raw(name + "label", True)
        x, y = load(name)
        assert len(x) == len(y) and torch.isfinite(x).all() and torch.isfinite(y).all()
        print(name, tuple(x.shape), tuple(y.shape), y.min().item(), y.max().item(), flush=True)
