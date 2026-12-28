# Generated from tools/control_plane/control.py and protocol.py by make sync-control.
"""The only local role that accesses the cross-host control store."""

import argparse
import os
import socket
from pathlib import Path

import torch

from kvtorch.config import write_config
from kvtorch.kvspace import (
    LANGTYPE,
    connect,
    exclusive,
    load_counter,
    store_counter,
    watch_reach,
)
from kvtorch.kvtorch import (
    write_tensor,
)

import json
import math
from datetime import timedelta

from torch.distributed import TCPStore


def _validate(value):
    if type(value) is dict and value:
        for key, item in value.items():
            if type(key) is not str or not key or "/" in key:
                raise ValueError("control keys must be nonempty path segments")
            _validate(item)
    elif type(value) is list and value:
        for item in value:
            _validate(item)
    elif type(value) in (str, bool):
        return
    elif type(value) is int and -(2**63) <= value < 2**63:
        return
    elif type(value) is float and math.isfinite(value):
        return
    else:
        raise TypeError("control records accept only scalar configuration and nonempty maps/lists")


def encode(record):
    _validate(record)
    data = json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    if len(data) > 16384:
        raise ValueError("control record exceeds 16 KiB")
    return data


class Control:
    """Each key has one meaning within an attempt. Identical retries are safe."""

    def __init__(self, host, port, job, *, server=False, timeout=120):
        if not job or "/" in job:
            raise ValueError("job must be one path segment")
        self.prefix = job + "/"
        self.store = TCPStore(host, port, None, server, timedelta(seconds=timeout),
                              wait_for_workers=False)

    def publish(self, key, record):
        data = encode(record)
        if self.store.compare_set(self.prefix + key, b"", data) != data:
            raise ValueError(f"conflicting control record {key}")

    def read(self, key):
        data = self.store.get(self.prefix + key)
        if len(data) > 16384:
            raise ValueError("oversized control record")
        value = json.loads(data)
        _validate(value)
        return value

    def require_all(self, prefix, pods, record):
        keys = [f"{prefix}/{pod}" for pod in range(pods)]
        self.store.wait([self.prefix + key for key in keys])
        for pod, key in enumerate(keys):
            if encode(self.read(key)) != encode(dict(record, pod=pod)):
                raise ValueError(f"unexpected receipt from pod {pod}")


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


def run(args):
    link = Control(args.host, args.port, args.job, timeout=args.store_timeout)
    spec = link.read("config")
    if spec["job"] != args.job or not 0 <= args.pod < spec["pods"]:
        raise ValueError("unexpected job or pod")
    session, restore = spec["session"], spec["restore"]
    start = restore["step"]
    with connect(args.run, create=True) as space:
        write_config(space, "/configuration/", spec["config"])
        write_config(space, "/job/", {k: v for k, v in spec.items() if k != "config"} | {"pod": args.pod})
        write_tensor(space, "/control/checkpointing", torch.tensor(start < spec["config"]["steps"]))
        reserve_ranks(space, spec["config"], dict(spec, pod=args.pod))
        for key in ("requested", "saved", "committed", "ready"):
            path = f"/control/{key}"
            space.allocate(path, 8, {LANGTYPE: b"uint64"})
            store_counter(space, path, 0 if key == "ready" else start)
    (args.run / "configured").touch()
    watch_reach(args.run, "/control/ready", 1)
    link.publish(f"{session}/ready/{args.pod}", dict(restore, pod=args.pod))
    seq = 0
    while start < spec["config"]["steps"]:
        seq += 1
        prefix = f"{session}/{seq}"
        token = link.read(prefix + "/request")
        target = token["step"]
        if (not start < target <= spec["config"]["steps"]
                or token["snapshot"] != f"{session}-{target}"):
            raise ValueError("invalid checkpoint request")
        with connect(args.run) as space:
            space.xvalue("/control/checkpointing").body[0] = 0
            store_counter(space, "/control/requested", target)
        watch_reach(args.run, "/control/saved", target)
        with connect(args.run) as space:
            if load_counter(space, "/control/saved") != target:
                raise ValueError("local archive step does not match request")
        link.publish(f"{prefix}/saved/{args.pod}", dict(token, pod=args.pod))
        if link.read(prefix + "/committed") != token:
            raise ValueError("wrong global commit")
        with connect(args.run) as space:
            if target == spec["config"]["steps"]:
                space.xvalue("/control/checkpointing").body[0] = 0
            store_counter(space, "/control/committed", target)
        link.publish(f"{prefix}/observed/{args.pod}", dict(token, pod=args.pod))
        start = target


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, default=29510)
    parser.add_argument("--store-timeout", type=int, default=120, help="control store timeout in seconds")
    parser.add_argument("--pod", type=int, required=True)
    parser.add_argument("--job", required=True)
    args = parser.parse_args()
    with exclusive(args.run.parent, "control"):
        run(args)
