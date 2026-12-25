"""Check one pod's final FSDP snapshot. Compare replays only at matching global ranks."""
import argparse
import hashlib
import importlib
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from kvtorch.config import read_config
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
    shards = importlib.import_module(f"tutorial.{example}.training.__main__")
    shapes = shards.schema(cfg)
    _, order = shards.batches(run, cfg, world)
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
        count, size, nonzero = 0, 0, False
        with connect(shards.directory(archive, snapshot, rank)) as saved:
            shards.validate(saved, meta, shapes)
            for name in shapes:
                for kind in shards.KINDS:
                    key = shards.shard_key(kind, name, rank)
                    tensor = _value(saved, key)
                    size += tensor.nbytes
                    if kind == "parameter":
                        count += tensor.numel()
                    if full:
                        digest.update(str((key, tensor.dtype, tuple(tensor.shape))).encode())
                        for chunk in tensor.flatten().split(1 << 20):
                            assert torch.isfinite(chunk).all(), key
                            digest.update(chunk.view(torch.uint8).numpy())
                            if kind == "optimizer/exp_avg" and not nonzero:
                                nonzero = bool(torch.count_nonzero(chunk))
        if full:
            assert nonzero, "all first moments are zero"
        return dict(rank=rank, parameters=count, tensor_bytes=size, fields=len(shapes)*len(shards.KINDS),
                    sha256=digest.hexdigest() if full else None)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(verify, ranks):
            print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--full", action="store_true", help="stream every field and hash its contents")
    parser.add_argument("--workers", type=int, default=1, help="parallel local shard readers")
    args = parser.parse_args()
    inspect(args.run, args.full, args.workers)
