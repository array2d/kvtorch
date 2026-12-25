"""Supervise independently deployed roles on one pod of a fixed training group."""
import argparse
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from tutorial.common.cluster import settings


def launch(args):
    args.root.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="attempt-", dir=args.root)) / "run"
    archive = args.root / "archive"
    print(f"pod={args.pod} run={run}", flush=True)
    children = {}
    deadline = time.monotonic() + args.timeout

    def start(role, *argv, local=None, env=None):
        script = getattr(args, role, None) or args.roles / role
        command = ["-m", "tutorial.common.pod_control"] if role == "control" else [script]
        label = role if local is None else f"{role}-{local}"
        children[label] = subprocess.Popen([sys.executable, "-u", *command, *argv], env=env)

    def check():
        for role, child in children.items():
            code = child.poll()
            if code or (role == "holder" and code is not None):
                raise SystemExit(f"{role} exited with status {code}")
        if time.monotonic() > deadline:
            raise SystemExit("pod timed out")
        time.sleep(0.1)

    try:
        start("control", run, "--job", args.job, "--pod", str(args.pod), "--host", args.host,
              "--port", str(args.port), "--store-timeout", str(args.store_timeout))
        while not (run / "configured").exists():
            check()
        cfg, job = settings(run)
        workers = cfg.get("workers_per_pod", 1)
        if type(workers) is not int or workers < 1:
            raise ValueError("workers_per_pod must be a positive integer")
        vision = "model" in cfg
        host, port = args.ddp.rsplit(":", 1)
        env = dict(os.environ, KVTORCH_CLUSTER="1", WORLD_SIZE=str(job["pods"] * workers),
                   LOCAL_WORLD_SIZE=str(workers), MASTER_ADDR=host, MASTER_PORT=port)
        env.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if "fsdp" in cfg:
            if vision or cfg["backend"] != "nccl":
                raise ValueError("FSDP tutorials require NCCL and a decoder configuration")
            start("dataloader", run, env=env)
            while not (run / "input-ready").exists():
                check()
            start("checkpoint", run, archive, env=env)
        elif vision:
            if cfg["backend"] != "nccl":
                raise ValueError("registered GPU tutorials require NCCL")
            live = run / "live"
            start("holder", live, "--cluster", archive, env=env)
            while not (live / "device-ready").exists():
                check()
            start("checkpoint", run, "--cluster", archive, env=env)
            for role in cfg["producers"]:
                if role not in ("dataloader", "synthesizer", "reinforcement_learning", "teacher", "reference"):
                    raise ValueError(role)
                start(role, live, env=env)
        else:
            start("checkpoint", run, archive, env=env)
        for local in range(workers):
            worker = dict(env, RANK=str(args.pod * workers + local), LOCAL_RANK=str(local))
            argv = [live] if vision else [run, archive, args.ddp, str(local)]
            start("training", *argv, local=local, env=worker)
        while any(p.poll() != 0 for name, p in children.items() if name != "holder"):
            check()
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
    parser.add_argument("--store-timeout", type=int, default=120, help="control store timeout in seconds")
    parser.add_argument("--pod", type=int, required=True)
    parser.add_argument("--job", required=True)
    parser.add_argument("--ddp", required=True, help="pod 0 training host:port")
    parser.add_argument("--timeout", type=int, default=180)
    for role in ("training", "checkpoint", "holder", "dataloader", "synthesizer",
                 "reinforcement_learning", "teacher", "reference"):
        parser.add_argument("--" + role, type=Path)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    launch(parser.parse_args())
