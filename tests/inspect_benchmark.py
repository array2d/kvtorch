"""Validate a pod's last commit and stream the full state into a comparison digest."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import torch

from kvtorch.config import read_config
from kvtorch.kvspace import connect, load_counter, published_number
from kvtorch.kvtorch import _value, read_state


def check_inputs(run, cfg, job, samples):
    raw = (Path(os.environ["KVTORCH_DATA"]) / "raw" / cfg["dataset"]).read_bytes()
    assert (
        hashlib.sha256(raw).hexdigest() == "db9ada266958b1876bb95abedc2e9531813daafcb2ff9c6cf1218d1bfe856883"
    )
    corpus = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
    length = cfg["length"]
    windows = corpus.unfold(0, length + 1, length)
    local_count = cfg["workers_per_pod"] * cfg["batch"]
    group = local_count * job["pods"]
    assert group <= len(windows)
    rows = cfg["steps"] * cfg["accumulation"]
    ids = (
        torch.arange(rows * group).reshape(rows, job["pods"], local_count)[:, job["pod"]] + cfg["seed"]
    ) % len(windows)
    assert samples == ids[-1].tolist()
    if (run / "input-ready").exists():
        with connect(run / "input") as space:
            for local, expected in enumerate(ids.split(cfg["batch"], dim=1)):
                rank = job["pod"] * cfg["workers_per_pod"] + local
                root = f"/input/rank/@uint32:{rank}/"
                torch.testing.assert_close(_value(space, root + "sample"), expected)
                torch.testing.assert_close(_value(space, root + "tokens"), windows[expected])


def inspect(run):
    with connect(run) as space:
        cfg = read_config(space, "/configuration/")
        job = read_config(space, "/job/")
        step = cfg["steps"]
        for key in ("requested", "saved", "committed"):
            assert load_counter(space, "/control/" + key) == step
        workers = cfg["workers_per_pod"]
        samples = []
        for local in range(workers):
            rank = job["pod"] * workers + local
            root = f"/pod/@uint32:{job['pod']}/rank/@uint32:{rank}/"
            assert _value(space, root + "local").item() == local
            assert load_counter(space, root + "published") == step
            assert math.isfinite(_value(space, root + "loss").item())
            samples.extend(_value(space, root + "sample").tolist())
        assert len(set(samples)) == workers * cfg["batch"]
    check_inputs(run, cfg, job, samples)
    snapshot = f"{job['session']}-{step}"
    path = run.parents[1] / "archive" / snapshot
    digest = hashlib.sha256()
    size = parameters = 0
    with connect(path) as saved:
        expected = dict(
            job=job["job"], pods=job["pods"], pod=job["pod"], config=cfg, snapshot=snapshot, step=step
        )
        assert read_config(saved, "/checkpoint/") == expected
        assert published_number(saved, "training") == step
        state = read_state(saved, "training")
        assert state["step"].item() == step
        assert state["consumed"].item() == step * cfg["accumulation"]
        for key, tensor in sorted(state.items()):
            if key.startswith("parameter."):
                parameters += tensor.numel()
                name = key.removeprefix("parameter.")
                assert state["optimizer." + name + ".step"].item() == step
                for other in (
                    "gradient." + name,
                    "optimizer." + name + ".exp_avg",
                    "optimizer." + name + ".exp_avg_sq",
                ):
                    assert state[other].shape == tensor.shape
            size += tensor.nbytes
            digest.update(str((key, tensor.dtype, tuple(tensor.shape))).encode())
            for part in tensor.reshape(-1).split(1 << 20):
                assert torch.isfinite(part).all(), key
                digest.update(part.view(torch.uint8).numpy())
        d = cfg["width"]
        assert parameters == cfg["layers"] * (12 * d * d + 2 * d) + (513 + cfg["length"]) * d
        return dict(fields=len(state), parameters=parameters, tensor_bytes=size, sha256=digest.hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    print(json.dumps(inspect(parser.parse_args().run)))
