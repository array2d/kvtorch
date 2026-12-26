"""Check one pod's final FSDP snapshot. Compare replays only at matching global ranks."""
import argparse
import hashlib
import importlib
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from kvtorch.config import read_config, write_config
from kvtorch.kvspace import connect, load_counter
from kvtorch.kvtorch import _value


def inspect(run, full=False, workers=1):
    with connect(run) as source:
        cfg = read_config(source, "/configuration/")
        job = read_config(source, "/job/")
    example = cfg["tutorial"]
    if not example.split("-")[0].isdigit() or "." in example or "/" in example:
        raise ValueError("invalid tutorial name")
    step = cfg["steps"]
    world = job["pods"] * cfg["workers_per_pod"]
    first = job["pod"] * cfg["workers_per_pod"]
    ranks = list(range(first, first + cfg["workers_per_pod"]))
    shards = importlib.import_module(f"tutorial.{example}.checkpoint.__main__")
    shapes = shards.schema(cfg)
    training = importlib.import_module(f"tutorial.{example}.training.__main__")
    _, order = training.batches(run, cfg, world)
    assert order.unique().numel() == order.numel()
    archive = run.parents[1] / "archive"
    snapshot = f"{job['session']}-{step}"
    with connect(archive / snapshot / "index") as index:
        assert read_config(index, "/checkpoint/") == dict(pod=job["pod"], snapshot=snapshot,
                                                           step=step, ranks=ranks)
    with connect(run) as source:
        for counter in ("requested", "saved", "committed"):
            assert load_counter(source, "/control/" + counter) == step
        for rank in ranks:
            root = shards.rank_root(job["pod"], rank)
            assert load_counter(source, root + "published") == step
            assert math.isfinite(_value(source, root + "loss").item())
            assert torch.equal(_value(source, root + "sample"), order[-1, rank])

    def verify(rank):
        digest = hashlib.sha256()
        meta = shards.record(job, cfg, snapshot, step, rank)
        count, size, fields = 0, 0, 0
        with connect(shards.directory(archive, snapshot, rank)) as saved:
            shards.validate(saved, meta, shapes)
            for name, _, _ in shards.layout(shapes, rank, world):
                for kind in shards.KINDS:
                    key = shards.shard_key(kind, name, rank)
                    tensor = _value(saved, key)
                    size += tensor.nbytes
                    fields += 1
                    if kind == "parameter":
                        count += tensor.numel()
                    if full:
                        digest.update(str((key, tensor.dtype, tuple(tensor.shape))).encode())
                        for chunk in tensor.flatten().split(1 << 20):
                            assert torch.isfinite(chunk).all(), key
                            digest.update(chunk.view(torch.uint8).numpy())
        return dict(rank=rank, parameters=count, tensor_bytes=size, fields=fields,
                    sha256=digest.hexdigest() if full else None)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(verify, ranks):
            print(json.dumps(result), flush=True)


def reshard(source, destination, pods):
    manifest = json.loads((source / "control/latest.json").read_text())
    base, token = manifest["base"], manifest["checkpoint"]
    config = base["config"]
    workers = config["workers_per_pod"]
    previous = base["pods"] * workers
    world = pods * workers
    if world < 2 or previous * config["batch"] % world:
        raise ValueError("preserve the global batch across at least two ranks")
    updated = dict(config, batch=previous * config["batch"] // world)
    example = config["tutorial"]
    if example not in ("11-fsdp", "12-fsdp-recompute", "13-fsdp-offload"):
        raise ValueError(example)
    shards = importlib.import_module(f"tutorial.{example}.checkpoint.__main__")
    shapes = shards.schema(config)
    snapshot, step = token["snapshot"], token["step"]
    if not snapshot or Path(snapshot).name != snapshot or snapshot == "..":
        raise ValueError("invalid snapshot")
    destination.mkdir()
    for rank in range(world):
        pod = rank // workers
        tensors = {}
        for name, start, shape in shards.layout(shapes, rank, world):
            for kind in shards.KINDS:
                tensors[kind, name] = torch.empty(shape, dtype=shards.field_dtype(config, kind, name))
        for old_rank in range(previous):
            old_pod = old_rank // workers
            archive = source / f"pod-{old_pod}" / "archive"
            path = shards.directory(archive, snapshot, old_rank)
            if not path.is_dir():
                raise FileNotFoundError(path)
            before = shards.record(dict(base, pod=old_pod), config, snapshot, step, old_rank)
            with connect(path) as saved:
                shards.validate(saved, before, shapes)
                for name, offset, shape in shards.layout(shapes, old_rank, previous):
                    start, count = shards.bounds(shapes[name][0], rank, world)
                    left, right = max(start, offset), min(start + count, offset + shape[0])
                    if left >= right:
                        continue
                    for kind in shards.KINDS:
                        key = shards.shard_key(kind, name, old_rank)
                        rows = _value(saved, key)[left - offset:right - offset]
                        tensors[kind, name][left - start:right - start].copy_(rows)
        archive = destination / f"pod-{pod}" / "archive"
        after = shards.record(dict(base, pods=pods, pod=pod), updated, snapshot, step, rank)
        shards.write_shard(shards.directory(archive, snapshot, rank), after, shapes, tensors)
        if (rank + 1) % workers == 0:
            with connect(archive / snapshot / "index", create=True) as index:
                write_config(index, "/checkpoint/", dict(pod=pod, snapshot=snapshot, step=step,
                                                         ranks=list(range(pod * workers, rank + 1))))
    (destination / "config.json").write_text(json.dumps(updated))
    control = destination / "control"
    control.mkdir()
    pending = control / "pending"
    pending.write_text(json.dumps(dict(base=dict(base, pods=pods, config=updated), checkpoint=token)))
    pending.rename(control / "latest.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--full", action="store_true", help="stream every field and hash its contents")
    parser.add_argument("--workers", type=int, default=1, help="parallel local shard readers")
    parser.add_argument("--reshard", type=Path, help="new job root for the committed snapshot")
    parser.add_argument("--pods", type=int)
    args = parser.parse_args()
    if (args.reshard is None) != (args.pods is None):
        parser.error("--reshard and --pods must be specified together")
    if args.reshard:
        reshard(args.run, args.reshard, args.pods)
    else:
        inspect(args.run, args.full, args.workers)
