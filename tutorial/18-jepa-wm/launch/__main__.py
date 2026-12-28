"""Supervise independently deployed roles on one pod of a fixed training group."""

import argparse
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from kvtorch.config import read_config
from kvtorch.kvspace import connect


def settings(run):
    with connect(run) as space:
        return read_config(space, "/configuration/"), read_config(space, "/job/")


def launch(args):
    started = time.monotonic()
    args.root.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="attempt-", dir=args.root)) / "run"
    archive = args.root / "archive"
    print(f"pod={args.pod} run={run}", flush=True)
    children = {}
    deadline = started + args.timeout

    def start(role, *argv, local=None, env=None, holder=False):
        script = getattr(args, role, None) or args.roles / role
        label = role if local is None else f"{role}-{local}"
        children["holder" if holder else label] = subprocess.Popen(
            [sys.executable, "-u", script, *argv], env=env
        )

    def check():
        for role, child in children.items():
            code = child.poll()
            if role == "checkpoint" and code == -signal.SIGKILL:
                start("checkpoint", run, archive, env=env)
                continue
            if code or (role == "holder" and code is not None):
                raise SystemExit(f"{role} exited with status {code}")
        if time.monotonic() > deadline:
            raise SystemExit("pod timed out")
        time.sleep(0.1)

    try:
        start(
            "control",
            run,
            "--job",
            args.job,
            "--pod",
            str(args.pod),
            "--host",
            args.host,
            "--port",
            str(args.port),
            "--store-timeout",
            str(args.store_timeout),
        )
        while not (run / "configured").exists():
            check()
        cfg, job = settings(run)
        workers = cfg.get("workers_per_pod", 1)
        if type(workers) is not int or workers < 1:
            raise ValueError("workers_per_pod must be a positive integer")
        host, port = args.ddp.rsplit(":", 1)
        env = dict(
            os.environ,
            KVTORCH_CLUSTER="1",
            WORLD_SIZE=str(job["pods"] * workers),
            LOCAL_WORLD_SIZE=str(workers),
            MASTER_ADDR=host,
            MASTER_PORT=port,
        )
        env.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if cfg["backend"] != "nccl":
            raise ValueError("JEPA-WM training requires NCCL")
        for local in range(workers):
            worker = dict(env, LOCAL_RANK=str(local))
            start("dataloader", run, local=local, env=worker)
        while any(not (run / f"input-{local}-ready").exists() for local in range(workers)):
            check()
        start("checkpoint", run, archive, "--hold", env=env, holder=True)
        start("checkpoint", run, archive, env=env)
        for local in range(workers):
            worker = dict(env, RANK=str(args.pod * workers + local), LOCAL_RANK=str(local))
            start("training", run, local=local, env=worker)
        while any(p.poll() != 0 for name, p in children.items() if name != "holder"):
            check()
        print(f"pod={args.pod} launch_s={time.monotonic() - started:.6f}", flush=True)
    finally:
        for proc in children.values():
            if proc.poll() is None:
                proc.terminate()
        for proc in children.values():
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--roles", type=Path, required=True, help="local role repository parent")
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, default=29510)
    parser.add_argument("--store-timeout", type=int, default=900, help="control store timeout in seconds")
    parser.add_argument("--pod", type=int, required=True)
    parser.add_argument("--job", required=True)
    parser.add_argument("--ddp", required=True, help="pod 0 training host:port")
    parser.add_argument("--timeout", type=int, default=86400)
    for role in ("control", "training", "checkpoint", "dataloader"):
        parser.add_argument("--" + role, type=Path)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    launch(parser.parse_args())
