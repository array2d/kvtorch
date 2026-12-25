"""Exercise actual TCPStore coordination, local KVSpaces and separate DDP traffic."""
import json
import os
import runpy
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

from kvtorch.config import read_config
from kvtorch.kvspace import connect, load_counter, published_number
from kvtorch.kvtorch import read_state

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/ddp"
# Exercise a deployed copy of the generated control protocol.
CONTROL = ROOT / "tutorial/1-ddp-vit"
Control = runpy.run_path(str(CONTROL / "coordinator"))["Control"]
HOST = "127.0.0.1"


def reject(error, function, *args):
    try:
        function(*args)
    except error:
        return
    raise AssertionError(f"expected {error}")


def check_control():
    link = Control(HOST, 0, "test", server=True, timeout=3)
    token = {"step": 4, "snapshot": "attempt-4", "pod": 0}
    link.publish("saved/0", token)
    link.publish("saved/0", token)
    reject(ValueError, link.publish, "saved/0", dict(token, step=6))
    reject(TypeError, link.publish, "bad", {"nested": [torch.ones(1)]})
    reject(TypeError, link.publish, "bad", {"payload": bytes(1)})
    reject(ValueError, link.publish, "bad", {"name": "x" * 16384})
    assert not link.store.check(["test/bad"])
    reject(ValueError, link.require_all, "saved", 1, {"step": 4, "snapshot": "stale-4"})
    print("PASS metadata only, bounded records, idempotent retries, stale receipt rejected", flush=True)


def attempt(root, name, *, crash=False, resume=False):
    coord = root / "coordinator"
    dirs = [root / str(i) / name for i in range(2)]
    stores = [d.parent / "archive" for d in dirs]
    config = root / "config.json"
    cfg = json.loads((FIXTURE / "smoke.json").read_text())
    cfg.update(workers_per_pod=2, hidden=[8, 8])
    root.mkdir(parents=True, exist_ok=True)
    config.write_text(json.dumps(cfg))
    children = {}
    deadline = time.monotonic() + 90

    def start(label, *args):
        log = root / f"{name}-{label}.log"
        with log.open("w") as f:
            proc = subprocess.Popen([sys.executable, *args], stdout=f, stderr=subprocess.STDOUT,
                                    stdin=subprocess.PIPE if label == "coord" else subprocess.DEVNULL)
        children[log] = proc
        return proc

    def wait_for(ready):
        while not ready():
            if any(p.poll() not in (None, 0) for p in children.values()):
                raise RuntimeError("a role failed")
            if time.monotonic() > deadline:
                raise TimeoutError(name)
            time.sleep(0.05)

    def reached(directory, counter, n):
        with connect(directory) as space:
            return load_counter(space, "/control/" + counter) == n

    def published(directory, n):
        with connect(directory / "live") as space:
            return published_number(space, "training") == n

    try:
        for directory in dirs:
            directory.parent.mkdir(parents=True, exist_ok=True)
        server = start("coord", CONTROL / "coordinator", coord, "--host", HOST, "--port", "0",
                       "--job", "trial", "--pods", "2", "--config", config, "--manual",
                       *(["--resume"] if resume else []))
        log = root / f"{name}-coord.log"
        wait_for(lambda: "port=" in log.read_text())
        port = log.read_text().split("port=")[1].split()[0]
        with socket.socket() as sock:
            sock.bind((HOST, 0))
            endpoint = f"{HOST}:{sock.getsockname()[1]}"
        for i, directory in enumerate(dirs):
            start(f"control-{i}", CONTROL / "control", directory, "--host", HOST,
                  "--port", port, "--job", "trial", "--pod", str(i))
        wait_for(lambda: all((d / "configured").exists() for d in dirs))
        for i, directory in enumerate(dirs):
            with connect(directory) as space:
                assert read_config(space, "/configuration/") == json.loads(config.read_text())
            for local in range(cfg["workers_per_pod"]):
                start(f"training-{i}-{local}", FIXTURE / "train.py", directory, stores[i], endpoint, str(local))
            checkpoint = start(f"checkpoint-{i}", FIXTURE / "checkpoint.py", directory, stores[i])
        wait_for(lambda: all(reached(d, "ready", 1) for d in dirs))
        for directory in dirs:
            with connect(directory / "live") as space:
                assert published_number(space, "training") == (2 if resume else 0)
        if not resume:
            server.stdin.write(b"2\n")
            server.stdin.flush()
            wait_for(lambda: all(reached(d, "committed", 2) for d in dirs))
        if crash:
            # Pod 1 loses its archive worker. It can train but cannot acknowledge step 4.
            checkpoint.kill()
            checkpoint.wait()
            children.pop(root / f"{name}-checkpoint-1.log")
        server.stdin.write(b"4\n6\n")
        server.stdin.close()
        if crash:
            wait_for(lambda: reached(dirs[0], "saved", 4) and published(dirs[1], 4))
            assert reached(dirs[1], "requested", 4)
            assert reached(dirs[1], "saved", 2)
            assert all(reached(d, "committed", 2) for d in dirs)
        else:
            wait_for(lambda: all(p.poll() == 0 for p in children.values()))
        record = json.loads((coord / "latest.json").read_text())["checkpoint"]
        assert record["step"] == (2 if crash else 6)
        if crash:
            print("PASS request=4, saves=[4,2], globally committed=2", flush=True)
            return
        states = []
        for archive, directory in zip(stores, dirs):
            for path in (directory / "live", archive / record["snapshot"]):
                with connect(path) as space:
                    assert published_number(space, "training") == 6
                    states.append({k: v.clone() for k, v in read_state(space, "training").items()})
        for fields in states[1:]:
            torch.testing.assert_close(fields, states[0], rtol=0, atol=0)
        steps = [v.item() for k, v in states[0].items() if k.startswith("optimizer.") and k.endswith(".step")]
        assert len(steps) == 6 and all(n == 6 for n in steps)
        print(f"PASS {name} config, manual commands, local and archived state agree", flush=True)
        return states[0]
    except BaseException:
        for log in children:
            if log.stat().st_size:
                print(log.name, log.read_text()[-2000:], file=sys.stderr)
        raise
    finally:
        for p in children.values():
            if p.poll() is None:
                p.kill()
        for p in children.values():
            p.wait()
            if p.stdin:
                p.stdin.close()


if __name__ == "__main__":
    os.environ["GLOO_SOCKET_IFNAME"] = "lo0" if sys.platform == "darwin" else "lo"
    check_control()
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        reference = attempt(root / "control", "continuous")
        attempt(root / "fault", "interrupted", crash=True)
        result = attempt(root / "fault", "replay", resume=True)
        torch.testing.assert_close(reference, result, rtol=0, atol=0)
        print(f"PASS recovery matches uninterrupted AdamW, all {len(result)} fields, zero tolerance")
