"""Inspect a dataset run with checkpoints at step 1 and the final step. Compare the printed archive digest across pods."""
import argparse
import hashlib
import importlib
import json
import math
from pathlib import Path

import torch

from kvtorch.config import read_config
from kvtorch.kvspace import connect, load_counter, published_number
from kvtorch.kvtorch import _value, read_state


def leaves(space, root="/"):
    for name in space.list(root):
        path = root + name
        if name.endswith("/"):
            yield from leaves(space, path)
        else:
            yield path


def inspect(run, dump=None):
    with connect(run) as source:
        cfg = read_config(source, "/configuration/")
        job = read_config(source, "/job/")
    example = cfg["tutorial"]
    if not example.split("-")[0].isdigit() or "." in example or "/" in example:
        raise ValueError("invalid tutorial name")
    if "dataset" not in cfg or cfg["steps"] < 2 or job["restore"]["step"] > 1:
        raise ValueError("expected a dataset run with targets 1 and final, optionally resumed at 1")
    count = cfg["steps"] * cfg.get("accumulation", 1)
    workers = cfg["workers_per_pod"]
    pod = job["pod"]
    world = workers * job["pods"]
    role = "synthesizer" if example == "8-synthetic-data" else "dataloader"
    module = "training.distributed_train" if example == "10-host" else role + ".__main__"
    loader = importlib.import_module(f"tutorial.{example}.{module}")
    rank_root = importlib.import_module(f"tutorial.{example}.control.__main__").rank_root
    rows, _ = loader.load_dataset(cfg["dataset"])
    batches = loader.indices(len(rows), cfg["seed"], world, cfg["batch"], count)
    assert batches.unique().numel() == batches.numel()
    tree = {}
    with connect(run) as space:
        if dump:
            tree["run"] = sorted(leaves(space))
        for counter in ("requested", "saved", "committed"):
            assert load_counter(space, "/control/" + counter) == cfg["steps"]
        for local in range(workers):
            rank = pod * workers + local
            root = rank_root(pod, rank)
            assert _value(space, root + "local").item() == local
            assert load_counter(space, root + "published") == count
            assert math.isfinite(_value(space, root + "loss").item())
            assert torch.equal(_value(space, root + "sample"), batches[-1, rank])
    with connect(run / "live") as live:
        assert published_number(live, "training") == count
        if dump:
            tree["live"] = sorted(leaves(live))
        if "producers" in cfg:
            for producer in cfg["producers"]:
                assert load_counter(live, f"/{producer}/written") == count
            capacity = _value(live, "/configuration/ring_capacity").item()
            # Restoring a checkpoint starts a fresh ring after the archived cursor.
            restored = job["restore"]["step"] * cfg["accumulation"]
            for n in range(max(restored, count - capacity) + 1, count + 1):
                path = f"/{cfg['producers'][0]}/slot/{n % capacity}/sample"
                expected = batches[n-1, pod*workers:(pod+1)*workers].flatten()
                assert torch.equal(_value(live, path), expected)
    archive = run.parents[1] / "archive"
    hashes = {}
    for step in (1, cfg["steps"]):
        snapshot = f"{job['session']}-{step}" if step > job["restore"]["step"] else job["restore"]["snapshot"]
        with connect(archive / snapshot) as saved:
            record = read_config(saved, "/checkpoint/")
            assert record == dict(job=job["job"], pod=pod, pods=job["pods"], config=cfg, snapshot=snapshot, step=step)
            fields = read_state(saved, "training")
            assert fields["step"].item() == step
            assert fields["consumed"].item() == step * cfg.get("accumulation", 1)
            if dump and step == cfg["steps"]:
                tree["archive"] = sorted(leaves(saved))
            if "reference" in cfg.get("producers", []) or "teacher" in cfg.get("producers", []):
                with connect(run / "live") as live:
                    for name in live.list("/frozen/"):
                        assert torch.equal(_value(live, "/frozen/" + name), _value(saved, "/frozen/" + name))
            digest = hashlib.sha256()
            for name, value in sorted(fields.items()):
                assert torch.isfinite(value).all(), name
                digest.update(str((name, value.dtype, tuple(value.shape))).encode())
                digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
            hashes[step] = digest.hexdigest()
            if step == 1:
                previous = {k: v.clone() for k, v in fields.items() if k.startswith("parameter.")}
            else:
                changed = sum(not torch.equal(v, fields[k]) for k, v in previous.items())
                assert changed > 0
    if dump:
        dump.write_text(json.dumps(tree, indent=2))
    print(json.dumps(dict(dataset=cfg["dataset"], rows=len(rows), examples=batches.numel(),
                          ranks=workers, parameters_changed=changed, fields=len(fields), hashes=hashes)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--dump", type=Path)
    args = parser.parse_args()
    inspect(args.run, args.dump)
