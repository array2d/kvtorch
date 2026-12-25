"""Optional per-pod supervisor. Each role may live in its own repository."""
import argparse
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from kvtorch.config import read_config
from kvtorch.kvspace import connect


def launch(args):
    args.root.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="attempt-", dir=args.root)) / "run"
    archive = args.root / "archive"
    print(f"pod={args.pod} run={run}", flush=True)
    children = {}
    deadline = time.monotonic() + args.timeout

    def start(role, *argv, label=None):
        children[label or role] = subprocess.Popen([sys.executable, getattr(args, role), run, *argv])

    def check():
        for role, child in children.items():
            code = child.poll()
            if code:
                raise SystemExit(f"{role} exited with status {code}")
        if time.monotonic() > deadline:
            raise SystemExit("pod timed out")
        time.sleep(0.1)

    try:
        start("control", "--job", args.job, "--pod", str(args.pod), "--host", args.host,
              "--port", str(args.port))
        while not (run / "configured").exists():
            check()
        with connect(run) as space:
            workers = read_config(space, "/configuration/").get("workers_per_pod", 1)
        if type(workers) is not int or workers < 1:
            raise ValueError("workers_per_pod must be a positive integer")
        start("checkpoint", archive)
        for local_rank in range(workers):
            start("training", archive, args.ddp, str(local_rank), label=f"training-{local_rank}")
        while any(p.poll() != 0 for p in children.values()):
            check()
    finally:
        for proc in children.values():
            if proc.poll() is None:
                proc.terminate()
        for proc in children.values():
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--host", required=True, help="control server address")
    parser.add_argument("--port", type=int, default=29510)
    parser.add_argument("--pod", type=int, required=True)
    parser.add_argument("--job", required=True)
    parser.add_argument("--ddp", required=True, help="pod 0 training host:port")
    parser.add_argument("--timeout", type=int, default=180)
    for role in ("control", "training", "checkpoint"):
        parser.add_argument("--" + role, type=Path, default=Path(__file__).resolve().parent / role)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    launch(parser.parse_args())
