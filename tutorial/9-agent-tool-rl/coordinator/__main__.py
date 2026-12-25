# Generated from tools/control_plane/coordinator.py and protocol.py by make sync-control.
"""Own the job's TCPStore and the sole global checkpoint manifest."""

import argparse
import fcntl
from json import loads
import os
from pathlib import Path
from uuid import uuid4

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


def coordinate(args):
    cfg = loads(args.config.read_text())
    steps = cfg["steps"]
    if args.pods < 1 or type(steps) is not int or steps < 1:
        raise ValueError("positive pod count and training steps required")
    base = dict(job=args.job, pods=args.pods, config=cfg)
    manifest = args.root / "latest.json"
    previous = dict(step=0, snapshot="initial")
    if args.resume:
        saved = loads(manifest.read_text())
        if saved["base"] != base:
            raise ValueError("job, topology or configuration changed")
        previous = saved["checkpoint"]
    elif manifest.exists():
        raise FileExistsError("use --resume or choose a fresh job directory")
    start = previous["step"]
    targets = [n for n in args.targets if n > start]
    if not args.manual and start < steps:
        if targets != sorted(set(targets)) or any(n > steps for n in targets):
            raise ValueError("checkpoint steps must be increasing and within the run")
        if not targets or targets[-1] != steps:
            targets.append(steps)
    link = Control(args.host, args.port, args.job, server=True, timeout=args.store_timeout)
    session = uuid4().hex
    link.publish("config", dict(base, session=session, restore=previous))
    print(f"port={link.store.port} session={session} restored={start}", flush=True)
    link.require_all(f"{session}/ready", args.pods, previous)
    seq = 0
    while start < steps:
        if args.manual:
            target = int(input(f"Checkpoint step [{start+1}..{steps}] > "))
            if not start < target <= steps:
                raise ValueError("target outside the remaining steps")
        else:
            target = targets[seq]
        seq += 1
        token = dict(step=target, snapshot=f"{session}-{target}")
        prefix = f"{session}/{seq}"
        link.publish(prefix + "/request", token)
        link.require_all(prefix + "/saved", args.pods, token)
        pending = args.root / f"{session}.tmp"
        pending.write_bytes(encode(dict(base=base, checkpoint=token)))
        os.replace(pending, manifest)
        link.publish(prefix + "/committed", token)
        print(f"global checkpoint={target} pods={args.pods}", flush=True)
        link.require_all(prefix + "/observed", args.pods, token)
        start = target


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, default=29510)
    parser.add_argument("--store-timeout", type=int, default=120, help="control store timeout in seconds")
    parser.add_argument("--job", required=True)
    parser.add_argument("--pods", type=int, required=True)
    parser.add_argument("--config", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--targets", type=int, nargs="+", default=[])
    mode.add_argument("--manual", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    with (args.root / "coordinator.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        coordinate(args)
