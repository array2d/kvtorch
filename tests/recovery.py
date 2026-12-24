import os
import signal
import subprocess
import sys
import tempfile
from importlib import import_module
from pathlib import Path

import torch
from torchvision.models.vision_transformer import VisionTransformer

from kvtorch.host_tensor_mapping import borrowed_tensor, scalars
from kvtorch.published_record import commit_state, published_number, snapshot_state
from kvtorch.shared_ring_buffer import read_ring
from kvtorch.shared_space import connect

TUTORIAL = "tutorial.1-ddp-vit."
PROCESSES, BACKEND = sys.argv[1:3]
LAUNCH = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node", PROCESSES]


def stored_paths(space, directory="/"):
    for name in space.list(directory):
        path = directory + name
        yield path
        if name.endswith("/"):
            yield from stored_paths(space, path)


def check_tree(directory):
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text()
    tree = readme.split("## KVTree", 1)[1].split("```text\n/\n", 1)[1].split("```", 1)[0]
    with connect(directory) as space, connect(directory / "checkpoint") as archive:
        model = VisionTransformer(**scalars(space, "/model/"))
        capacity = scalars(space, "/configuration/")["ring_capacity"]
        parents, paths = [], set()
        for line in tree.splitlines():
            prefix, name = line.split("── ")
            parents[len(prefix) // 4:] = [name]
            template = "/" + "".join(parents)
            count = 2 if template.startswith("/training/") else capacity
            names = model.state_dict() if "{name}" in template else ("",)
            for slot in range(count):
                paths.update(template.format(slot=slot, name=key) for key in names)
        assert set(stored_paths(space)) == paths, set(stored_paths(space)) ^ paths
        checkpoint = {key for key in paths if key.startswith(("/configuration/", "/model/", "/training/"))}
        assert set(stored_paths(archive)) == checkpoint, set(stored_paths(archive)) ^ checkpoint


class InterruptedState(dict):
    def items(self):
        yield "parameter.heads.head.weight", self["parameter.heads.head.weight"]
        os.kill(os.getpid(), signal.SIGKILL)


def interrupt(space, role, number, fields):
    if sys.argv[4] == "partial" and number == 6:
        fields = InterruptedState(fields)
    commit_state(space, role, number, fields)
    if sys.argv[4] == "published" and number == 8:
        os.kill(os.getpid(), signal.SIGKILL)


def check_interruption(directory, point, expected):
    failure = subprocess.run([*LAUNCH, __file__, PROCESSES, BACKEND, directory, point],
                             timeout=150, capture_output=True, text=True)
    if not failure.returncode or "SIGKILL" not in failure.stderr:
        raise RuntimeError(failure.stdout + failure.stderr)
    with connect(directory) as space:
        assert published_number(space, "training") == expected
        state = snapshot_state(space, "training")
        assert state["consumed"].item() == expected
        assert state["accumulated"].item() == expected % 2
        if point == "partial":
            assert state["gradient.heads.head.weight"].count_nonzero()
            assert not torch.equal(state["parameter.heads.head.weight"],
                                   borrowed_tensor(space, "/training/slot/0/parameter.heads.head.weight"))
            assert borrowed_tensor(space, "/training/slot/0/consumed").item() == 4
        print(f"PASS {point}: resume at batch {expected + 1}", flush=True)


def experiment(directory, interrupted):
    command = [sys.executable, "-m"]
    subprocess.run([*command, TUTORIAL + "initializer", directory, PROCESSES], check=True)
    check_tree(directory)
    workers = []

    def start(role):
        workers.append(subprocess.Popen([*command, TUTORIAL + role, directory]))

    try:
        start("dataloader")
        start("reinforcement_learning")
        if interrupted:
            check_interruption(directory, "partial", 5)
            check_interruption(directory, "published", 8)
            start("checkpoint")
        subprocess.run([*LAUNCH, "-m", TUTORIAL + "training", directory, BACKEND], check=True, timeout=180)
        if not interrupted:
            start("checkpoint")
        for worker in workers:
            if worker.wait(timeout=45):
                raise RuntimeError(worker.args)
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.terminate()
            worker.wait()


def verify_full_batch(space, number, settings):
    previous = f"/training/slot/{(number - 1) % 2}/"
    model = VisionTransformer(**scalars(space, "/model/"))
    model.load_state_dict({name: borrowed_tensor(space, previous + "parameter." + name)
                           for name, _ in model.named_parameters()})
    capacity = settings["ring_capacity"]
    images = read_ring(space, "dataloader", capacity, number, ("image",))["image"]
    actions = read_ring(space, "reinforcement_learning", capacity, number,
                        ("action", "reward", "behavior_log_probability"))
    chosen = model(images).log_softmax(1).gather(1, actions["action"][:, None])[:, 0]
    ratio = (chosen - actions["behavior_log_probability"]).exp()
    (-(ratio * actions["reward"]).mean() / settings["accumulation"]).backward()
    recorded = snapshot_state(space, "training")
    for name, parameter in model.named_parameters():
        field = "gradient." + name
        expected = parameter.grad + borrowed_tensor(space, previous + field)
        torch.testing.assert_close(recorded[field], expected, rtol=1e-4, atol=1e-6)


def verify(reference, recovered):
    with connect(reference) as control, connect(recovered) as restarted:
        settings = scalars(control, "/configuration/")
        total = settings["epochs"] * settings["batches_per_epoch"]
        assert settings["learning_rate"] == 0.04
        assert control.get("/configuration/learning_rate")[24:] == b"\x01\x07\x00float64"
        original = snapshot_state(control, "training")
        assert original["parameter.heads.head.weight"].count_nonzero()
        assert original["step"].item() == total // settings["accumulation"]
        assert original["learning_rate.0"].item() == settings["learning_rate"]
        verify_full_batch(control, total, settings)
        for directory in (reference, recovered):
            with connect(directory / "checkpoint") as archive:
                archived = snapshot_state(archive, "training")
                assert archived["consumed"].item() == total
                for name, value in original.items():
                    assert torch.equal(value, archived[name]), name
        for slot in range(2):
            root = f"/training/slot/{slot}/"
            for name in original:
                assert control.get(root + name) == restarted.get(root + name), name
        print(f"PASS float64 learning rate, full batch gradient, {len(original)} fields in both slots and checkpoints")


if __name__ == "__main__":
    if "RANK" in os.environ:
        training = import_module(TUTORIAL + "training.__main__")
        training.commit_state = interrupt
        training.main(sys.argv[3], BACKEND)
    else:
        with tempfile.TemporaryDirectory() as temporary:
            reference, recovered = Path(temporary) / "reference", Path(temporary) / "recovered"
            experiment(reference, False)
            experiment(recovered, True)
            verify(reference, recovered)
