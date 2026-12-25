"""Own the job's TCPStore and the sole global checkpoint manifest."""
import argparse
import fcntl
import json
import os
from pathlib import Path
from uuid import uuid4

from tutorial.common.control import Control, encode


def coordinate(args):
    cfg = json.loads(args.config.read_text())
    steps = cfg["steps"]
    if args.pods < 1 or type(steps) is not int or steps < 1:
        raise ValueError("positive pod count and training steps required")
    base = dict(job=args.job, pods=args.pods, config=cfg)
    manifest = args.root / "latest.json"
    previous = dict(step=0, snapshot="initial")
    if args.resume:
        saved = json.loads(manifest.read_text())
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
