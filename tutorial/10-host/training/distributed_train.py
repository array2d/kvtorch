"""One DDP process per GPU. Only the local leader publishes replicated state."""

import hashlib
import io
import math
import os
import sys
import tempfile
from datetime import timedelta
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from kvtorch.config import read_config
from kvtorch.kvspace import (
    connect,
    exclusive,
    published_number,
    store_counter,
    watch_reach,
)
from kvtorch.kvtorch import (
    _value,
    commit_state,
    initialize_adamw,
    live_training_fields,
    read_state,
    reserve_state,
    restore_adamw,
)

FILES = {
    "wine": ("https://archive.ics.uci.edu/static/public/186/wine+quality.zip",
        "3ed56667f4b828242bd732d7d1dd7f2861e54432239d7fa63877014cbb0304d4"),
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


def table(key, member, delimiter=",", skip=0):
    with ZipFile(raw(key)) as data:
        return torch.from_numpy(np.loadtxt(io.BytesIO(data.read(member)), dtype=np.float32,
                                           delimiter=delimiter, skiprows=skip))


def load_dataset(key):
    if key != "wine":
        raise ValueError(key)
    data = table(key, "winequality-red.csv", ";", 1)
    x = data[:, :-1]
    return (x - x.mean(0)) / x.std(0), data[:, -1:]


def indices(count, seed, world, batch, steps):
    if batch * world * steps > count:
        raise ValueError(f"need {batch * world * steps} distinct examples, only {count} available")
    ids = torch.randperm(count, generator=torch.Generator().manual_seed(seed))
    return ids[:batch * world * steps].view(steps, world, batch)


def rank_root(pod, rank):
    return f"/pod/@uint32:{pod}/rank/@uint32:{rank}/"


def report(run, local, number, sample, loss, pod=None):
    value = loss.detach().float().item()
    if not math.isfinite(value):
        raise ValueError("non-finite rank loss")
    rank = dist.get_rank()
    if pod is None:
        pod = rank // int(os.environ["LOCAL_WORLD_SIZE"])
    root = rank_root(pod, rank)
    # Readers use the same local connection lock. Publish only after all fields are ready.
    with connect(run) as space:
        if _value(space, root + "local").item() != local:
            raise ValueError("local rank mismatch")
        _value(space, root + "sample").copy_(sample)
        _value(space, root + "loss").fill_(value)
        store_counter(space, root + "published", number)


def create_model(cfg, device):
    width = cfg["features"]
    layers = []
    for hidden in cfg.get("hidden", []):
        layers.extend([nn.Linear(width, hidden, device=device), nn.GELU()])
        width = hidden
    output = nn.Linear(width, 1, device=device)
    return nn.Sequential(*layers, output) if layers else output


def train(run, archive, cfg, job, local_rank, device):
    rank, world = dist.get_rank(), dist.get_world_size()
    leader = local_rank == 0
    if "dataset" in cfg:
        features, targets = load_dataset(cfg["dataset"])
        order = indices(len(features), cfg["seed"], world, cfg["batch"], cfg["steps"])
    torch.manual_seed(cfg["seed"])
    model = create_model(cfg, device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["optimizer"]["lr"],
                            betas=tuple(cfg["optimizer"]["betas"]), foreach=False)
    scaler = torch.amp.GradScaler(device.type, enabled=False)
    step = job["restore"]["step"]
    if step:
        with connect(archive / job["restore"]["snapshot"]) as saved:
            record = read_config(saved, "/checkpoint/")
            if (record != dict(job=job["job"], pod=job["pod"], pods=job["pods"],
                               config=cfg, **job["restore"]) or published_number(saved, "training") != step):
                raise ValueError("local archive differs from global manifest")
            state = read_state(saved, "training")
            if state["step"].item() != step or state["consumed"].item() != step:
                raise ValueError("local step differs from global manifest")
        restore_adamw(model, opt, scaler, state)
    else:
        initialize_adamw(model, opt)
        state = live_training_fields(model, opt, scaler, step=0, consumed=0, accumulated=0)
    if leader:
        with connect(run / "live", create=True) as space:
            reserve_state(space, "training", state, step, indexed=True)
    del state
    network = DistributedDataParallel(model, device_ids=[local_rank] if device.type == "cuda" else None)
    if step and step < cfg["steps"]:
        # This stateless MLP uses every parameter. Rebuild DDP's initial gradient
        # buckets before the first real replay step, matching an uninterrupted run.
        network(torch.zeros(1, cfg["features"], device=device)).sum().backward()
        opt.zero_grad(set_to_none=True)
    if leader:
        with connect(run) as space:
            store_counter(space, "/control/ready", 1)
    print(f"rank={rank} world={world} restored={step} backend={dist.get_backend()} device={device} "
          f"parameters={sum(p.numel() for p in model.parameters())} global_batch={world * cfg['batch']}",
          flush=True)
    while step < cfg["steps"]:
        target = watch_reach(run, "/control/requested", step + 1)
        for n in range(step + 1, target + 1):
            # Generate a separate replayable shard for each global rank.
            seed = cfg["seed"] + (n - 1) * world + rank
            if "dataset" in cfg:
                sample = order[n - 1, rank]
                x, y = features[sample].to(device), targets[sample].to(device)
            else:
                generator = torch.Generator(device=device).manual_seed(seed)
                x = torch.randn(cfg["batch"], cfg["features"], generator=generator, device=device)
                y = x.sum(dim=1, keepdim=True)
                sample = torch.arange(cfg["batch"]) + (seed - cfg["seed"]) * cfg["batch"]
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(network(x), y)
            loss.backward()
            opt.step()
            # After the update each replica contributes to the same scalar metric.
            report(run, local_rank, n, sample, loss, job["pod"])
            metric = loss.detach()
            dist.all_reduce(metric)
            if leader:
                mean_loss = (metric / world).item()
                if not math.isfinite(mean_loss):
                    raise ValueError("non-finite global loss")
                fields = live_training_fields(model, opt, scaler, step=n, consumed=n, accumulated=0)
                commit_state(run / "live", "training", n, fields)
                print(f"pod={job['pod']} published={n} loss={mean_loss:.9g}", flush=True)
        watch_reach(run, "/control/committed", target)
        step = target
    print(f"rank={rank} completed={step}", flush=True)


def main(run, archive, endpoint, local_rank=0):
    torch.set_num_threads(1)
    with connect(run) as space:
        job = read_config(space, "/job/")
        cfg = read_config(space, "/configuration/")
    workers = cfg.get("workers_per_pod", 1)
    if type(workers) is not int or not 0 <= local_rank < workers:
        raise ValueError("invalid local rank or worker count")
    rank = job["pod"] * workers + local_rank
    backend = cfg.get("backend", "gloo")
    if backend == "nccl":
        if not dist.is_nccl_available() or torch.cuda.device_count() < workers:
            raise RuntimeError("NCCL requires a visible GPU per worker and a PyTorch build with NCCL")
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    elif backend == "gloo":
        device = torch.device("cpu")
    else:
        raise ValueError(f"unsupported training backend {backend!r}")
    with exclusive(run, f"training-{local_rank}"):
        dist.init_process_group(backend, init_method="tcp://" + endpoint, rank=rank,
                                world_size=job["pods"] * workers, timeout=timedelta(seconds=120))
        try:
            train(run, archive, cfg, job, local_rank, device)
        finally:
            dist.destroy_process_group()


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 0)
