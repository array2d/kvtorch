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

from kvtorch import shared_watch
from kvtorch.host_tensor_mapping import _value, scalars, write_tensor
from kvtorch.published_record import commit_state, published_number, read_state, reserve_state
from kvtorch.shared_ring_buffer import read_ring, reserve_ring, write_ring
from kvtorch.shared_space import connect, reclaim
from kvtorch.shared_watch import store_counter, watch_reach
from kvtorch.training_state_binding import initialize_adamw, restore_adamw, live_training_fields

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
    with connect(directory, create=True) as space:
        write_tensor(space, "/configuration/ring_capacity", torch.tensor(1))
        reserve_state(space, "training", fields)
        reserve_ring(space, "input", fields)
    write_ring(directory, "input", 1, fields)
    with connect(directory) as space:
        first = read_state(space, "training")["value"].requires_grad_()
        second = read_state(space, "training")["value"]
        retained = read_ring(space, "input", 1, ("value",))["value"][:]
        with rejects(RuntimeError), connect(directory):
            pass
    loss = first.square()
    second.fill_(7)
    loss.backward()
    assert first.grad.item() == 6
    commit_state(directory, "training", 1, fields)
    with connect(directory) as space, rejects(ValueError):
        read_ring(space, "input", 1, ("value",))
    with rejects(RuntimeError):
        commit_state(directory, "training", 2, fields)
    with rejects(RuntimeError):
        write_ring(directory, "input", 2, fields)
    del first, second, loss, retained
    commit_state(directory, "training", 2, fields)
    with rejects(ValueError):
        write_ring(directory, "input", 2, dict(value=torch.tensor([8.]), target=torch.tensor(1.)))
    with connect(directory) as space:
        for number in (1, 2):
            with rejects(ValueError):
                read_ring(space, "input", number, ("value",))
    write_ring(directory, "input", 2, fields)
    print("PASS autograd isolation, alias lifetime, ring reuse and nested connections", flush=True)


def check_notification(directory):
    with connect(directory, create=True) as space:
        write_tensor(space, "/number", torch.tensor(0, dtype=torch.uint64))
    reading, writing = os.pipe()
    child = os.fork()
    if not child:
        os.close(writing)
        os.read(reading, 1)
        store = shared_watch._store

        def die_after_store(*arguments):
            store(*arguments)
            os.kill(os.getpid(), signal.SIGKILL)

        shared_watch._store = die_after_store
        with connect(directory) as space:
            store_counter(space, "/number", 1)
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
    shared_watch.watch(directory, "/number", ready)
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
    from kvtorch.device_tensor_mapping import open_tensor, read_device_state

    def resources():
        return len(os.listdir("/proc/self/fd")), len(os.listdir("/proc/self/task"))

    torch.cuda.synchronize()
    with connect(directory) as space:
        state = read_state(space, "training")
        for group in ("model", "gradient"):
            for name, value in read_device_state(space, group).items():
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
        settings = scalars(space, "/configuration/")
        capacity = settings["ring_capacity"]
        scaler = torch.amp.GradScaler("cpu", enabled=settings["mixed_precision"])
        parents, paths = [], set()
        for line in tree.splitlines():
            prefix, name = line.split("── ")
            parents[len(prefix) // 4:] = [name]
            template = "/" + "".join(parents)
            if template.startswith("/device/") and not settings["device_mapping"]:
                continue
            count = 2 if template.startswith(("/training/", "/device/")) else capacity
            names = model.state_dict() if "{name}" in template else ("",)
            for slot in range(count):
                fields = scaler.state_dict() if "{field}" in template else ("",)
                paths.update(template.format(slot=slot, name=key, field=field) for key in names for field in fields)
        assert set(stored_paths(space)) == paths, set(stored_paths(space)) ^ paths
        checkpoint = {key for key in paths if key.startswith(("/configuration/", "/model/", "/training/"))}
        assert set(stored_paths(archive)) == checkpoint, set(stored_paths(archive)) ^ checkpoint


class InterruptedState(dict):
    def items(self):
        yield "parameter.heads.head.weight", self["parameter.heads.head.weight"]
        os.kill(os.getpid(), signal.SIGKILL)


def interrupt(directory, role, number, fields):
    if sys.argv[4] == "reference" and number == 2:
        with connect(directory) as space:
            store_counter(space, "/control/paused", 0)
    if sys.argv[4] == "reference" and number == 5 and os.getenv("DEVICE_MAPPING") == "1":
        with connect(directory) as space:
            store_counter(space, "/control/paused", 1)
    if sys.argv[4] == "reference" and number == 32:
        verify_full_batch(directory, number, fields)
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
    with connect(directory) as space:
        assert published_number(space, "training") == expected
        state = read_state(space, "training")
        assert state["consumed"].item() == expected
        assert state["accumulated"].item() == expected % 2
        if point == "partial":
            assert state["gradient.heads.head.weight"].count_nonzero()
            assert not torch.equal(state["parameter.heads.head.weight"],
                                   _value(space, "/training/slot/0/parameter.heads.head.weight"))
            assert _value(space, "/training/slot/0/consumed").item() == 4
        print(f"PASS {point}: resume at batch {expected + 1}", flush=True)


def verify_full_batch(directory, number, recorded):
    with connect(directory) as space:
        settings = scalars(space, "/configuration/")
        architecture = scalars(space, "/model/")
        previous = read_state(space, "training")
        images = read_ring(space, "dataloader", number, ("image",))["image"]
        actions = read_ring(space, "reinforcement_learning", number,
                            ("action", "reward", "behavior_log_probability"))
    model = VisionTransformer(**architecture)
    model.load_state_dict({name: previous["parameter." + name] for name, _ in model.named_parameters()})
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
        expected = (parameter.grad.cpu() / partitions + previous[field]) / scale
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
    registered = os.getenv("DEVICE_MAPPING") == "1"
    if registered:
        options.append("--device-mapping")
    if archive:
        options = ["--resume-from", archive]
    subprocess.run([*command, TUTORIAL + "initializer", directory, *options], check=True)
    check_tree(directory)
    workers = []

    owner = None

    def start_owner():
        process = subprocess.Popen([*command, "kvtorch.device_tensor_mapping", directory], stdout=subprocess.PIPE)
        if process.stdout.readline() != b"device storage ready\n":
            raise RuntimeError("device storage failed to start")
        return process

    def start(role):
        workers.append(subprocess.Popen([*command, TUTORIAL + role, directory]))

    def kill_workers():
        for worker in workers:
            if worker.poll() is None:
                worker.kill()
            worker.wait()
        workers.clear()

    try:
        if registered:
            owner = start_owner()
            check_device(directory)
        start("dataloader")
        start("reinforcement_learning")
        start("checkpoint")
        if mode == "interrupted":
            if registered:
                check_interruption(directory, "optimizer", 5)
                check_device(directory)
            check_interruption(directory, "partial", 5)
            count = 0
            while True:
                count = watch_reach(directory / "checkpoint", "/training/published", count + 1)
                with connect(directory / "checkpoint") as target:
                    if read_state(target, "training")["consumed"].item() == 5:
                        break
            kill_workers()
            if registered:
                check_device(directory)
            experiment(directory.parent / "rebuilt", "rebuilt", directory / "checkpoint")
            start("dataloader")
            start("reinforcement_learning")
            check_interruption(directory, "published", 8)
            start("checkpoint")
        launch = [__file__, PROCESSES, BACKEND, directory, mode] if mode == "reference" else ["-m", TUTORIAL + "training", directory]
        training = subprocess.Popen([*LAUNCH, *launch])
        workers.append(training)
        if registered and mode == "reference":
            from kvtorch.device_tensor_mapping import open_tensor
            signal.alarm(180)
            watch_reach(directory, "/reinforcement_learning/written", 6)
            signal.alarm(0)
            tensor = open_tensor(directory, "parameter.encoder.ln.weight")
            owner.kill()
            owner.wait()
            with rejects(OSError):
                open_tensor(directory, "parameter.encoder.ln.weight")
            owner = start_owner()
            assert torch.equal(tensor, open_tensor(directory, "parameter.encoder.ln.weight"))
            del tensor
            check_device(directory)
            with connect(directory) as space:
                store_counter(space, "/control/paused", 0)
            print("PASS storage restart with live training and sampling processes", flush=True)
        if training.wait(timeout=240):
            raise RuntimeError(training.args)
        for worker in workers:
            if worker.wait(timeout=45):
                raise RuntimeError(worker.args)
        if registered:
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
        assert control.get("/configuration/learning_rate")[24:] == b"\x01\x07\x00float64"
        original = read_state(control, "training")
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
            for name in original:
                assert control.get(root + name) == restarted.get(root + name), name
        print(f"PASS {recovered.name} float64 learning rate, {len(original)} fields in both slots and checkpoints")


if __name__ == "__main__":
    if "RANK" in os.environ:
        training = import_module(TUTORIAL + "training.__main__")
        original_admit = training.admit

        def pause_between_ranks(directory, number, rank):
            if sys.argv[4] == "reference" and number == 2:
                if rank == 0:
                    original_admit(directory, number, rank)
                    with connect(directory) as space:
                        store_counter(space, "/control/paused", 1)
                    return
                watch_reach(directory, "/control/paused", 1)
            original_admit(directory, number, rank)

        if sys.argv[4] == "reference" and os.getenv("DEVICE_MAPPING") == "1":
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
