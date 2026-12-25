"""Local KVSpace layout and lifecycle for multi-pod tutorial roles."""
import math
import os
from pathlib import Path
import socket

import torch
import torch.distributed as dist

from kvtorch.config import read_config, write_config
from .datasets import image_batch, indices, load
from kvtorch.kvspace import connect, load_counter, published_number, store_counter, watch_reach
from kvtorch.kvtorch import (
    _value, read_frozen_parameters, read_ring, read_state, read_training_state, reserve_state,
    write_ring, write_tensor,
)


def settings(run):
    with connect(run) as space:
        return read_config(space, "/configuration/"), read_config(space, "/job/")


def rank_root(pod, rank):
    return f"/pod/@uint32:{pod}/rank/@uint32:{rank}/"


def reserve_ranks(space, cfg, job):
    pod = job["pod"]
    ip = os.environ.get("POD_IP")
    if not ip:
        try:
            ip = socket.gethostbyname(socket.gethostname())
        except socket.gaierror:
            ip = "127.0.0.1"
    write_config(space, f"/pod/@uint32:{pod}/", {"ip": ip})
    workers = cfg.get("workers_per_pod", 1)
    for local in range(workers):
        root = rank_root(pod, pod * workers + local)
        write_tensor(space, root + "local", torch.tensor(local))
        write_tensor(space, root + "sample", torch.full((cfg["batch"],), -1, dtype=torch.long))
        write_tensor(space, root + "loss", torch.zeros(()))
        write_tensor(space, root + "published", torch.zeros((), dtype=torch.uint64))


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


def vision_input(directory, ring, mode):
    cfg, job = settings(Path(directory).parent)
    images, labels = load(cfg["dataset"])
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
        if mode == "preference":
            fields.update(chosen_label=y, rejected_label=(y + 1) % cfg["model"]["num_classes"])
        elif mode != "distill":
            fields["target"] = y
        if mode == "augment":
            g = torch.Generator().manual_seed(cfg["seed"] + index * job["pods"] + job["pod"])
            x.add_(torch.randn(x.shape, generator=g), alpha=cfg["noise_scale"]).clamp_(0, 1)
        write_ring(directory, ring, index + 1, fields)
    print(f"dataset={cfg['dataset']} rows={len(labels)} pod={job['pod']} batches={len(batches)-start}", flush=True)


def teacher(model, cfg):
    # Fit the frozen teacher on a deterministic prefix of the training split.
    images, labels = load(cfg["dataset"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, foreach=False)
    for ids in torch.arange(256).split(32):
        optimizer.zero_grad(set_to_none=True)
        logits = model(image_batch(images, ids, cfg["model"]["image_size"]))
        torch.nn.functional.cross_entropy(logits, labels[ids]).backward()
        optimizer.step()
    return {"parameter." + k: v.detach() for k, v in model.named_parameters()}


def initialize_vision(directory, archive, defaults, initial, initialize, *, frozen=False, teacher_model=None):
    cfg, job = settings(directory.parent)
    architecture = cfg["model"]
    params = dict(defaults, seed=cfg["seed"], local_batch=cfg["batch"], processes=cfg["workers_per_pod"],
                  epochs=1, accumulation=cfg["accumulation"], batches_per_epoch=cfg["steps"] * cfg["accumulation"],
                  learning_rate=cfg["lr"], shared_device=False, mixed_precision=False, compiled=False,
                  pod=job["pod"], pods=job["pods"])
    if "noise_scale" in cfg:
        params["noise_scale"] = cfg["noise_scale"]
    restore = job["restore"]
    extra = {}
    if restore["step"]:
        with connect(archive / restore["snapshot"]) as saved:
            expected = dict(job=job["job"], config=cfg, pods=job["pods"], pod=job["pod"], **restore)
            if read_config(saved, "/checkpoint/") != expected:
                raise ValueError("wrong checkpoint")
            fields = read_state(saved, "training")
            if (fields["step"].item() != restore["step"] or
                    fields["consumed"].item() != restore["step"] * cfg["accumulation"]):
                raise ValueError("wrong training cursor")
            if frozen:
                extra["frozen"] = read_frozen_parameters(saved)
    else:
        fields = initial(params, architecture)
        if teacher_model:
            extra["frozen"] = teacher(teacher_model(**architecture), cfg)
    initialize(directory, params, architecture, fields, **extra)


def checkpoint_vision(run, archive, frozen=False):
    torch.cuda.synchronize()  # Establish a CUDA context before importing a device mapping.
    cfg, job = settings(run)
    step = job["restore"]["step"]
    archive.mkdir(parents=True, exist_ok=True)
    watch_reach(run, "/control/ready", 1)
    while step < cfg["steps"]:
        step = watch_reach(run, "/control/requested", step + 1)
        number = step * cfg["accumulation"]
        watch_reach(run / "live", "/training/published", number)
        with connect(run / "live") as source:
            fields = read_training_state(source)
            if (published_number(source, "training") != number or fields["step"].item() != step
                    or fields["consumed"].item() != number):
                raise ValueError("checkpoint boundary missed")
            weights = read_frozen_parameters(source) if frozen else {}
        snapshot = f"{job['session']}-{step}"
        with connect(archive / snapshot, create=True) as saved:
            write_config(saved, "/checkpoint/", dict(job=job["job"], config=cfg, pod=job["pod"],
                         pods=job["pods"], snapshot=snapshot, step=step))
            for key, value in weights.items():
                write_tensor(saved, "/frozen/" + key, value)
            reserve_state(saved, "training", fields, number, indexed=True)
        del fields
        with connect(run) as space:
            store_counter(space, "/control/saved", step)


def ready(directory, local, network, begin, image_size):
    if begin:
        # Our fixed ViTs have no mutable buffers. Rebuild DDP buckets before
        # replay so gradient reductions follow the uninterrupted order.
        if any(p.grad is not None for p in network.parameters()):
            raise ValueError("cluster recovery requires an optimizer boundary")
        with torch.random.fork_rng(devices=[local]):
            network(torch.zeros(1, 3, image_size, image_size, device=f"cuda:{local}")).sum().backward()
        network.zero_grad(set_to_none=True)
    dist.barrier(device_ids=[local])
    if local == 0:
        with connect(Path(directory).parent) as space:
            store_counter(space, "/control/ready", 1)


def vision_report(directory, local, number, partition, loss, ring):
    with connect(directory) as space:
        ids = read_ring(space, ring, number, ("sample",))["sample"][partition]
    report(Path(directory).parent, local, number, ids, loss)
