import argparse
import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

import kvtorch.training as training
from kvtorch.storage import connect, progress, snapshot


def documented_paths(count):
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text()
    tree = readme.split("## KVTree\n", 1)[1].split("```text\n/\n", 1)[1].split("```", 1)[0]
    parents = []
    for line in tree.splitlines():
        prefix, name = line.split("── ")
        depth = len(prefix) // 4
        parents[depth:] = [name]
        path = "/" + "".join(parents)
        if "{number}" in path:
            for number in range(count + 1):
                yield path.format(number=number)
        else:
            yield path


def stored_paths(space, directory="/"):
    for name in space.list(directory):
        path = directory + name
        yield path
        if name.endswith("/"):
            yield from stored_paths(space, path)


def check_tree(directory):
    with connect(directory) as space, connect(directory / "checkpoint") as archive:
        expected = set(documented_paths(training.total(training.configuration(space))))
        checkpoint = {path for path in expected if path.startswith(("/configuration/", "/training/"))}
        for store, paths in ((space, expected), (archive, checkpoint)):
            difference = set(stored_paths(store)) ^ paths
            if difference:
                raise AssertionError(f"README KVTree differs at {sorted(difference)}")


def interrupt_after_commit(space, role, number, fields):
    original_commit(space, role, number, fields)
    if number == 5:
        os.kill(os.getpid(), signal.SIGKILL)


def experiment(directory, processes, backend, interrupt):
    training.initialize(directory, processes)
    check_tree(directory)
    command = [sys.executable, "-m", "kvtorch.training"]
    launcher = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={processes}"]
    arguments = ["training", str(directory), "--backend", backend]
    workers = [subprocess.Popen([*command, role, directory]) for role in ("loader", "actor", "checkpoint")]
    try:
        if interrupt:
            failure = subprocess.run([*launcher, __file__, *arguments], capture_output=True, text=True, timeout=150)
            with connect(directory) as space:
                if failure.returncode == 0 or progress(space, "training") != 5 or "SIGKILL" not in failure.stderr:
                    raise RuntimeError(failure.stdout + failure.stderr)
        subprocess.run([*launcher, "-m", "kvtorch.training", *arguments], check=True, timeout=180)
        for worker in workers:
            if worker.wait(timeout=30):
                raise RuntimeError(worker.args)
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.terminate()
            worker.wait()


def check_full_batch(space, number, accumulation):
    previous = snapshot(space, "training", number - 1, ("weight", "gradient", "accumulated"))
    inputs = snapshot(space, "loader", number, ("context",))["context"]
    trajectory = snapshot(space, "actor", number, training.TRAJECTORY)
    weight = previous["weight"].requires_grad_()
    scores = torch.nn.functional.linear(inputs, weight).log_softmax(1)
    chosen = scores.gather(1, trajectory["action"][:, None])[:, 0]
    ratio = (chosen - trajectory["behavior_log_probability"]).exp()
    loss = -(ratio * trajectory["reward"]).mean() / accumulation
    gradient = torch.autograd.grad(loss, weight)[0]
    if previous["accumulated"].item():
        gradient += previous["gradient"]
    recorded = snapshot(space, "training", number, ("gradient",))["gradient"]
    torch.testing.assert_close(recorded, gradient, rtol=1e-5, atol=1e-7)
    return (recorded - gradient).abs().max().item()


def verify(reference, recovered):
    with connect(reference) as control, connect(recovered) as restarted, connect(recovered / "checkpoint") as archive:
        settings = training.configuration(control)
        count = training.total(settings)
        for space in (control, restarted, archive):
            if progress(space, "training") != count:
                raise RuntimeError("incomplete training")
        for number in range(1, count + 1):
            for name in training.STATE:
                path = f"/training/{number}/{name}"
                if not control.get(path) == restarted.get(path) == archive.get(path):
                    raise RuntimeError(path)
        state = snapshot(restarted, "training", 5, training.STATE)
        if state["accumulated"].item() != 1 or not state["gradient"].count_nonzero():
            raise RuntimeError("missing accumulated gradient")
        error = max(check_full_batch(restarted, index, settings["accumulation"]) for index in range(1, count + 1))
        print(f"PASS: {count} full-batch gradients, maximum absolute error {error:.3g}")
        print(f"PASS: {count * len(training.STATE)} training fields identical after restart and checkpoint")


if __name__ == "__main__":
    if "RANK" in os.environ:
        original_commit = training.commit
        training.commit = interrupt_after_commit
        training.main()
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument("--processes", type=int, required=True)
        parser.add_argument("--backend", required=True)
        arguments = parser.parse_args()
        with tempfile.TemporaryDirectory() as temporary:
            reference, recovered = Path(temporary) / "reference", Path(temporary) / "recovered"
            experiment(reference, arguments.processes, arguments.backend, False)
            experiment(recovered, arguments.processes, arguments.backend, True)
            verify(reference, recovered)
