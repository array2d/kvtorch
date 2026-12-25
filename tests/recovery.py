import os
import signal
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path

import torch
from torchvision.models.vision_transformer import VisionTransformer

from kvtorch import kvspace as kvspace_protocol
from kvtorch.kvspace import connect, published_number, reclaim, store_counter, watch_reach
from kvtorch.kvtorch import (
    _value, commit_state, initialize_adamw, live_training_fields, open_tensor, read_device_state, read_ring,
    read_state, read_training_state, reserve_ring, reserve_state, restore_adamw, scalars, write_ring, write_tensor,
)

TUTORIAL = "tutorial.1-ddp-vit."
PROCESSES, BACKEND = sys.argv[1:3]
LAUNCH = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node", PROCESSES]


@contextmanager
def rejects(exception):
    try:
        yield
    except exception:
        return
    raise AssertionError(exception)


def check_lifetime(directory):
    fields = dict(value=torch.tensor([3.]), target=torch.tensor(1))
    with connect(directory, create=True) as kvspace:
        write_tensor(kvspace, "/configuration/ring_capacity", torch.tensor(1))
        reserve_state(kvspace, "training", fields)
        reserve_ring(kvspace, "input", fields)
    write_ring(directory, "input", 1, fields)
    with connect(directory) as kvspace:
        first = read_state(kvspace, "training")["value"].requires_grad_()
        second = read_state(kvspace, "training")["value"]
        retained = read_ring(kvspace, "input", 1, ("value",))["value"][:]
        with rejects(RuntimeError), connect(directory):
            pass
    loss = first.square()
    second.fill_(7)
    loss.backward()
    assert first.grad.item() == 6
    commit_state(directory, "training", 1, fields)
    with connect(directory) as kvspace, rejects(ValueError):
        read_ring(kvspace, "input", 1, ("value",))
    with rejects(RuntimeError):
        commit_state(directory, "training", 2, fields)
    with rejects(RuntimeError):
        write_ring(directory, "input", 2, fields)
    del first, second, loss, retained
    commit_state(directory, "training", 2, fields)
    with rejects(ValueError):
        write_ring(directory, "input", 2, dict(value=torch.tensor([8.]), target=torch.tensor(1.)))
    with connect(directory) as kvspace:
        for number in (1, 2):
            with rejects(ValueError):
                read_ring(kvspace, "input", number, ("value",))
    write_ring(directory, "input", 2, fields)
    print("PASS autograd isolation, alias lifetime, ring reuse and nested connections", flush=True)


def check_notification(directory):
    with connect(directory, create=True) as kvspace:
        write_tensor(kvspace, "/number", torch.tensor(0, dtype=torch.uint64))
    reading, writing = os.pipe()
    child = os.fork()
    if not child:
        os.close(writing)
        os.read(reading, 1)
        store = kvspace_protocol._store

        def die_after_store(*arguments):
            store(*arguments)
            os.kill(os.getpid(), signal.SIGKILL)

        kvspace_protocol._store = die_after_store
        with connect(directory) as kvspace:
            store_counter(kvspace, "/number", 1)
        os._exit(1)
    os.close(reading)
    checks = 0

    def ready(number):
        nonlocal checks
        checks += 1
        if checks == 2:
            os.write(writing, b"1")
        return number == 1

    signal.alarm(10)
    kvspace_protocol.watch(directory, "/number", ready)
    signal.alarm(0)
    os.close(writing)
    assert os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]) == -signal.SIGKILL
    print("PASS wake on publisher death before close", flush=True)


def check_binding():
    model = torch.nn.BatchNorm1d(3)
    optimizer = torch.optim.AdamW(model.parameters(), amsgrad=True)
    scaler = torch.amp.GradScaler("cpu")
    initialize_adamw(model, optimizer)
    scaler.scale(model(torch.randn(4, 3)).square().sum()).backward()
    scaler.step(optimizer)
    scaler.update()
    before = live_training_fields(model, optimizer, scaler, accumulated=0)
    restored = torch.nn.BatchNorm1d(3).cuda()
    restored.weight.grad = torch.ones_like(restored.weight)
    target = torch.optim.AdamW(restored.parameters(), amsgrad=True, capturable=True)
    scaling = torch.amp.GradScaler("cuda")
    restore_adamw(restored, target, scaling, before)
    assert restored.weight.grad is None
    assert target.state[restored.weight]["step"].is_cuda
    assert torch.equal(restored.running_mean.cpu(), model.running_mean)
    assert torch.equal(target.state[restored.weight]["max_exp_avg_sq"].cpu(), optimizer.state[model.weight]["max_exp_avg_sq"])
    scaling.scale(restored(torch.randn(4, 3, device="cuda")).sum()).backward()
    restored.weight.grad.fill_(float("inf"))
    scaling.step(target)
    scaling.update()
    assert target.state[restored.weight]["step"].item() == 1
    assert scaling.get_scale() == scaler.get_scale() / 2
    print("PASS buffers, AdamW maximum moment, device step, stale gradients and overflow", flush=True)


def check_device(directory):
    def resources():
        return len(os.listdir("/proc/self/fd")), len(os.listdir("/proc/self/task"))

    torch.cuda.synchronize()
    with connect(directory / "checkpoint") as archive:
        state = {name: value.clone() for name, value in read_state(archive, "training").items()}
    with connect(directory) as kvspace:
        assert state["consumed"].item() == published_number(kvspace, "training")
        for group in ("model", "gradient"):
            for name, value in read_device_state(kvspace, group).items():
                assert torch.equal(value.cpu(), state[name]), name
            del value
    allocated = torch.cuda.memory_allocated()
    saved = open_tensor(directory, "parameter.encoder.ln.weight")[:2]
    assert torch.cuda.memory_allocated() == allocated
    slot = state["step"].item() % 2
    with rejects(RuntimeError), reclaim(directory, "device.model", slot):
        pass
    del saved
    with reclaim(directory, "device.model", slot):
        pass
    before = resources()
    for _ in range(12):
        assert torch.equal(open_tensor(directory, "parameter.encoder.ln.weight").cpu(),
                           state["parameter.encoder.ln.weight"])
    assert resources() == before, (resources(), before)
    print("PASS registered model, moments, gradients, slice lifetime and 12 imports", flush=True)


def stored_paths(kvspace, directory="/"):
    for name in kvspace.list(directory):
        path = directory + name
        yield path
        if name.endswith("/"):
            yield from stored_paths(kvspace, path)


def check_tree(directory):
    protocol = (Path(__file__).resolve().parents[1] / "docs" / "state.md").read_text()
    tree = protocol.split("## KVTree", 1)[1].split("```text\n/\n", 1)[1].split("```", 1)[0]
    with connect(directory) as kvspace, connect(directory / "checkpoint") as archive:
        model = VisionTransformer(**scalars(kvspace, "/model/"))
        settings = scalars(kvspace, "/configuration/")
        capacity = settings["ring_capacity"]
        scaler = torch.amp.GradScaler("cpu", enabled=settings["mixed_precision"])
        dynamic = {"scale", "_growth_tracker"} & scaler.state_dict().keys()
        static = scaler.state_dict().keys() - dynamic
        parents, paths = [], set()
        for line in tree.splitlines():
            prefix, name = line.split("── ")
            parents[len(prefix) // 4:] = [name]
            template = "/" + "".join(parents)
            count = 2 if template.startswith(("/training/", "/device/")) else capacity
            names = model.state_dict() if "{name}" in template else ("",)
            for slot in range(count):
                paths.update(template.format(slot=slot, name=key, dynamic=changing, static=fixed)
                             for key in names
                             for changing in (dynamic if "{dynamic}" in template else ("",))
                             for fixed in (static if "{static}" in template else ("",)))
        assert set(stored_paths(kvspace)) == paths, set(stored_paths(kvspace)) ^ paths
        checkpoint = {key for key in paths if key.startswith(("/configuration/", "/model/", "/training/"))}
        for key in paths:
            if key.startswith(("/device/model/slot/", "/device/gradient/slot/")):
                checkpoint.add("/training/slot/" + key.split("/slot/")[1])
        assert set(stored_paths(archive)) == checkpoint, set(stored_paths(archive)) ^ checkpoint


class InterruptedState(dict):
    def items(self):
        yield "step", self["step"]
        os.kill(os.getpid(), signal.SIGKILL)


def interrupt(directory, role, number, fields):
    if sys.argv[4] == "reference" and number == 2:
        with connect(directory) as kvspace:
            store_counter(kvspace, "/control/paused", 0)
    if sys.argv[4] == "reference" and number == 5:
        with connect(directory) as kvspace:
            store_counter(kvspace, "/control/paused", 1)
    assert all(value.device.type == "cpu" and value.ndim == 0 for value in fields.values())
    if sys.argv[4] == "partial" and number == 6:
        fields = InterruptedState(fields)
    commit_state(directory, role, number, fields)
    if sys.argv[4] == "published" and number == 8:
        os.kill(os.getpid(), signal.SIGKILL)


def check_interruption(directory, point, expected):
    failure = subprocess.run([*LAUNCH, __file__, PROCESSES, BACKEND, directory, point],
                             timeout=150, capture_output=True, text=True)
    if not failure.returncode or "SIGKILL" not in failure.stderr:
        raise RuntimeError(failure.stdout + failure.stderr)
    with connect(directory) as kvspace:
        assert published_number(kvspace, "training") == expected
        state = read_state(kvspace, "training")
        assert state["consumed"].item() == expected
        assert state["accumulated"].item() == expected % 2
        if point == "partial":
            assert _value(kvspace, "/training/slot/0/step").item() == 3
            assert _value(kvspace, "/training/slot/0/consumed").item() == 4
        print(f"PASS {point}: resume at batch {expected + 1}", flush=True)


def verify_full_batch(directory, number, recorded):
    with connect(directory) as kvspace:
        settings = scalars(kvspace, "/configuration/")
        architecture = scalars(kvspace, "/model/")
        previous = read_training_state(kvspace)
        images = read_ring(kvspace, "dataloader", number, ("image",))["image"]
        actions = read_ring(kvspace, "reinforcement_learning", number,
                            ("action", "reward", "behavior_log_probability"))
    model = VisionTransformer(**architecture)
    model.load_state_dict({name: previous["parameter." + name].cpu() for name, _ in model.named_parameters()})
    mixed = settings["mixed_precision"]
    scale = previous["scaler.scale"].item() if mixed else 1
    if mixed:
        model.cuda()
        if settings["compiled"]:
            model.compile()
    partitions = settings["processes"] if mixed else 1
    for selection in torch.arange(len(images)).chunk(partitions):
        with torch.autocast("cuda", enabled=mixed):
            logits = model(images[selection].to(next(model.parameters()).device))
        chosen = logits.float().log_softmax(1).gather(1, actions["action"][selection, None].to(logits.device))[:, 0]
        ratio = (chosen - actions["behavior_log_probability"][selection].to(logits.device)).exp()
        (-(ratio * actions["reward"][selection].to(logits.device)).mean() / settings["accumulation"] * scale).backward()
    for name, parameter in model.named_parameters():
        field = "gradient." + name
        expected = (parameter.grad.cpu() / partitions + previous[field].cpu()) / scale
        torch.testing.assert_close(recorded[field].cpu(), expected, rtol=1e-4, atol=1e-6)
    print("PASS full batch gradient", flush=True)


def experiment(directory, mode, archive=None):
    command = [sys.executable, "-m"]
    options = ["--processes", PROCESSES]
    options.extend({"gloo": ["--shared-device"], "nccl": []}[BACKEND])
    if os.getenv("COMPILED") == "1":
        options.append("--compiled")
    if os.getenv("MIXED_PRECISION") == "1":
        options.append("--mixed-precision")
    if archive:
        options = ["--resume-from", archive]
    workers = []

    owner = None

    def start_owner():
        launch = [*command, TUTORIAL + "holder", directory, *options]
        process = subprocess.Popen(launch, stdout=subprocess.PIPE)
        if process.stdout.readline() != b"device storage ready\n":
            raise RuntimeError("device storage failed to start")
        return process

    def restart_owner():
        process = subprocess.Popen([*command, TUTORIAL + "holder", directory, "--hold-only"],
                                   stdout=subprocess.PIPE)
        if process.stdout.readline() != b"device storage ready\n":
            raise RuntimeError("device storage failed to restart")
        return process

    def start(role, *options):
        workers.append(subprocess.Popen([*command, TUTORIAL + role, directory, *options]))

    def wait_for_archive():
        signal.alarm(60)
        watch_reach(directory / "checkpoint", "/training/published", 1)
        signal.alarm(0)
        check_device(directory)

    def kill_workers():
        for worker in workers:
            if worker.poll() is None:
                worker.kill()
            worker.wait()
        workers.clear()

    try:
        owner = start_owner()
        check_tree(directory)
        check_device(directory)
        start("dataloader")
        start("reinforcement_learning")
        if mode == "interrupted":
            check_interruption(directory, "optimizer", 5)
            check_interruption(directory, "partial", 5)
            interrupted = subprocess.run([sys.executable, __file__, PROCESSES, BACKEND, directory, "checkpoint"],
                                         timeout=45)
            assert interrupted.returncode == -signal.SIGKILL
            with connect(directory / "checkpoint") as target:
                assert published_number(target, "training") == 0
                assert read_state(target, "training")["consumed"].item() == 0
            print("PASS unfinished checkpoint discarded", flush=True)
            start("checkpoint", "--interval", "5")
            wait_for_archive()
            kill_workers()
            experiment(directory.parent / "rebuilt", "rebuilt", directory / "checkpoint")
            start("dataloader")
            start("reinforcement_learning")
            check_interruption(directory, "published", 8)
            with connect(directory / "checkpoint") as target:
                assert read_state(target, "training")["consumed"].item() == 5
            start("checkpoint")
        launch = [__file__, PROCESSES, BACKEND, directory, mode] if mode == "reference" else ["-m", TUTORIAL + "training", directory]
        training = subprocess.Popen([*LAUNCH, *launch])
        workers.append(training)
        if mode == "reference":
            signal.alarm(180)
            watch_reach(directory, "/reinforcement_learning/written", 6)
            signal.alarm(0)
            start("checkpoint", "--interval", "5")
            wait_for_archive()
            tensor = open_tensor(directory, "parameter.encoder.ln.weight")
            owner.kill()
            owner.wait()
            with rejects(OSError):
                open_tensor(directory, "parameter.encoder.ln.weight")
            owner = restart_owner()
            assert torch.equal(tensor, open_tensor(directory, "parameter.encoder.ln.weight"))
            del tensor
            check_device(directory)
            with connect(directory) as kvspace:
                store_counter(kvspace, "/control/paused", 0)
            print("PASS storage restart with live training and sampling processes", flush=True)
        if training.wait(timeout=240):
            raise RuntimeError(training.args)
        if mode == "rebuilt":
            with connect(directory / "checkpoint") as target:
                assert published_number(target, "training") == 0
                assert read_state(target, "training")["consumed"].item() == 5
            print("PASS training finished without a checkpoint process", flush=True)
            start("checkpoint", "--interval", "100")
        for worker in workers:
            if worker.wait(timeout=45):
                raise RuntimeError(worker.args)
        check_device(directory)
    finally:
        kill_workers()
        if owner is not None:
            owner.terminate()
            owner.wait(timeout=15)


def verify(reference, recovered):
    with connect(reference) as control, connect(recovered) as restarted:
        settings = scalars(control, "/configuration/")
        total = settings["epochs"] * settings["batches_per_epoch"]
        assert settings["learning_rate"] == 0.04
        assert control.xvalue("/configuration/learning_rate").get_attr(kvspace_protocol.LANGTYPE) == b"float64"
        with connect(reference / "checkpoint") as archive:
            original = read_state(archive, "training")
        assert original["parameter.heads.head.weight"].count_nonzero()
        assert original["step"].item() == total // settings["accumulation"]
        assert original["learning_rate.0"].item() == settings["learning_rate"]
        for directory in (reference, recovered):
            with connect(directory / "checkpoint") as archive:
                archived = read_state(archive, "training")
                assert archived["consumed"].item() == total
                for name, value in original.items():
                    assert torch.equal(value, archived[name]), name
        for slot in range(2):
            root = f"/training/slot/{slot}/"
            for name in read_state(control, "training"):
                assert control.get(root + name) == restarted.get(root + name), name
        print(f"PASS {recovered.name} float64 learning rate, {len(original)} archive fields and both progress slots")


if __name__ == "__main__":
    if sys.argv[-1] == "checkpoint":
        checkpoint = import_module(TUTORIAL + "checkpoint.__main__")

        def stop_copy(destination, fields, non_blocking):
            name = "parameter.heads.head.weight"
            destination[name].copy_(fields[name])
            os.kill(os.getpid(), signal.SIGKILL)

        checkpoint.copy_fields = stop_copy
        checkpoint.checkpoint(Path(sys.argv[3]), 5)
    elif "RANK" in os.environ:
        training = import_module(TUTORIAL + "training.__main__")
        original_admit = training.admit

        def pause_between_ranks(directory, number, rank):
            if sys.argv[4] == "reference" and number == 2:
                if rank == 0:
                    original_admit(directory, number, rank)
                    with connect(directory) as kvspace:
                        store_counter(kvspace, "/control/paused", 1)
                    return
                watch_reach(directory, "/control/paused", 1)
            original_admit(directory, number, rank)

        if sys.argv[4] == "reference":
            original_progress = training.training_progress

            def check_progress(model, optimizer, scaler, **progress):
                if progress["consumed"] == 32:
                    if os.getenv("COMPILED") == "1":
                        assert torch._dynamo.utils.counters["stats"]["unique_graphs"] > 0
                    verify_full_batch(sys.argv[3], 32, live_training_fields(model, optimizer, scaler, **progress))
                return original_progress(model, optimizer, scaler, **progress)

            training.training_progress = check_progress
            parallel = training.DistributedDataParallel

            def compare_replicas(network, inputs):
                weights = torch.nn.utils.parameters_to_vector(network.parameters()).detach()
                copies = [torch.empty_like(weights) for _ in range(int(PROCESSES))]
                torch.distributed.all_gather(copies, weights)
                assert all(torch.equal(copy, weights) for copy in copies)

            def checked_network(*arguments, **options):
                network = parallel(*arguments, **options)
                network.register_forward_pre_hook(compare_replicas)
                return network

            training.DistributedDataParallel = checked_network

        if sys.argv[4] == "optimizer":
            bind = training.RegisteredAdamW._bind

            def interrupt_update(optimizer, parameter, name, target):
                bind(optimizer, parameter, name, target)
                if optimizer.state[parameter]["step"].item() == 3:
                    torch.cuda.synchronize()
                    os.kill(os.getpid(), signal.SIGKILL)

            training.RegisteredAdamW._bind = interrupt_update

        training.admit = pause_between_ranks
        training.commit_state = interrupt
        training.main(sys.argv[3])
    else:
        with tempfile.TemporaryDirectory() as temporary:
            check_lifetime(Path(temporary) / "lifetime")
            check_notification(Path(temporary) / "notification")
            check_binding()
            reference, recovered = Path(temporary) / "reference", Path(temporary) / "recovered"
            experiment(reference, "reference")
            experiment(recovered, "interrupted")
            verify(reference, recovered)
            verify(reference, Path(temporary) / "rebuilt")
