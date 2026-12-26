"""CPU checks for FSDP geometry, mixed dtypes and immutable shard recovery."""
import importlib
import json
import subprocess
import sys
import time
import tempfile
from contextlib import ExitStack
from functools import partial
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from inspect_shards import reshard
from kvtorch.kvspace import connect, load_counter, store_counter, checkpointing, publish_step, next_step
from kvtorch.config import read_config
from kvtorch.kvtorch import _value, write_tensor

ROOT = Path(__file__).resolve().parents[1]
training = importlib.import_module("tutorial.13-fsdp-offload.training.__main__")
shards = importlib.import_module("tutorial.13-fsdp-offload.checkpoint.__main__")
plan, ShardAdamW = training.plan, training.ShardAdamW
CONFIG = json.loads((ROOT / "tutorial/13-fsdp-offload/config.json").read_text())


class ShardTest(unittest.TestCase):
    def test_sizes(self):
        cfg = json.loads((ROOT / "tutorial/13-fsdp-offload/100b.json").read_text())
        info = plan(cfg, 16)
        self.assertEqual(info["parameters"], 100675430400)
        self.assertEqual(info["largest_rank_elements"] * 16, info["parameters"])
        self.assertEqual(info["state_bytes_per_largest_rank"], 100675430400)
        self.assertEqual(info["snapshot_bytes"], 1208147148800 + 2 * 80 * (12 * 10240**2 + 2 * 10240))
        for world in (136, 264, 1024):
            self.assertEqual(plan(cfg, world)["snapshot_bytes"], info["snapshot_bytes"])
        cfg["fsdp"]["block_dtype"] = "float32"
        self.assertEqual(plan(cfg, 16)["snapshot_bytes"], info["parameters"] * 16)
        self.assertEqual(shards.bounds(5, 3, 4), (5, 0))

    def test_uneven_shards(self):
        # Reconstruct a tiny tensor only in this CPU test, never in a trainer or archiver.
        name = "blocks.0.down.weight"
        matrix = torch.arange(39).reshape(13, 3).float()
        shapes = {name: matrix.shape}
        cfg = dict(CONFIG, workers_per_pod=2)
        chunks = []
        with tempfile.TemporaryDirectory() as tmp:
            for rank, part in enumerate(matrix.chunk(4)):
                job = dict(job="demo", pods=2, pod=rank // 2)
                record = shards.record(job, cfg, "test-1", 1, rank)
                path = shards.directory(tmp, "test-1", rank)
                src = {(k, name): part.to(shards.field_dtype(cfg, k, name)) for k in shards.KINDS}
                shards.write_shard(path, record, shapes, src)
                dst = {k: torch.zeros_like(v) for k, v in src.items()}
                shards.restore_shard(path, record, shapes, dst)
                torch.testing.assert_close(src, dst, rtol=0, atol=0)
                chunks.append(dst["parameter", name])
                with connect(path) as space:
                    root = "/parameter/blocks/@uint32:0/down/weight/"
                    self.assertEqual(space.list(root), [f"@uint32:{rank}"])
                    with self.assertRaises(ValueError):
                        shards.validate(space, dict(record, step=2), shapes)
                    with self.assertRaises(ValueError):
                        shards.validate(space, dict(record, rank=(rank + 1) % 4), shapes)
                    _value(space, shards.shard_key("layout", name, rank) + "/start").add_(1)
                    with self.assertRaises(ValueError):
                        shards.validate(space, record, shapes)
        torch.testing.assert_close(torch.cat(chunks).float(), matrix, rtol=0, atol=0)

    def test_repartition(self):
        config = dict(CONFIG, workers_per_pod=2, batch=2,
                      decoder=dict(width=8, heads=2, layers=1, length=3))
        shapes = shards.schema(config)
        snapshot = "session-1"
        values = {(kind, name): torch.arange(torch.Size(shape).numel()).reshape(shape).to(
            shards.field_dtype(config, kind, name)) for name, shape in shapes.items() for kind in shards.KINDS}
        base = dict(job="trial", pods=2, config=config)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "control").mkdir()
            (root / "control/latest.json").write_text(json.dumps(dict(
                base=base, checkpoint=dict(step=1, snapshot=snapshot))))
            for rank in range(4):
                job = dict(base, pod=rank // 2)
                meta = shards.record(job, config, snapshot, 1, rank)
                archive = root / f"pod-{rank // 2}" / "archive"
                tensors = {(kind, name): values[kind, name][start:start + shape[0]]
                           for name, start, shape in shards.layout(shapes, rank, 4) for kind in shards.KINDS}
                shards.write_shard(shards.directory(archive, snapshot, rank), meta, shapes, tensors)
            reshard(root, root / "backup", 2)
            for pods in (1, 4, 2):
                target = root / f"new-{pods}"
                source = root
                if pods == 2:
                    (root / "pod-1/archive/session-1/rank-3").rename(root / "lost")
                    source = root / "backup"
                reshard(source, target, pods)
                updated = json.loads((target / "control/latest.json").read_text())["base"]["config"]
                world = pods * 2
                old = training.indices(32, 117, 4, 2, 2)
                new = training.indices(32, 117, world, updated["batch"], 2)
                self.assertTrue(torch.equal(old[1].flatten(), new[1].flatten()))
                for rank in range(world):
                    meta = shards.record(dict(base, pods=pods, pod=rank // 2), updated, snapshot, 1, rank)
                    archive = target / f"pod-{rank // 2}" / "archive"
                    reference = {(kind, name): values[kind, name][start:start + shape[0]]
                                 for name, start, shape in shards.layout(shapes, rank, world) for kind in shards.KINDS}
                    output = {key: torch.empty_like(value) for key, value in reference.items()}
                    shards.restore_shard(shards.directory(archive, snapshot, rank), meta, shapes, output)
                    torch.testing.assert_close(output, reference, rtol=0, atol=0)
            with self.assertRaises(FileNotFoundError):
                reshard(root, root / "incomplete", 1)
            self.assertFalse((root / "incomplete/control/latest.json").exists())

    def test_live_optimizer(self):
        from torch.distributed.fsdp import fully_shard

        config = dict(CONFIG, workers_per_pod=1, decoder=dict(width=8, heads=2, layers=1, length=3))
        job = dict(pods=1, pod=0, restore=dict(step=0))
        shapes = shards.schema(config)
        with tempfile.TemporaryDirectory() as temporary, ExitStack() as stack:
            root = Path(temporary)
            shards.prepare(root, root / "archive", config, job, stack)
            fields = training.live_fields(root, config, shapes, 0, 1, True)
            reader = shards.live_fields(root, config, shapes, 0, 1, False)
            torch.distributed.init_process_group("gloo", rank=0, world_size=1,
                                                 init_method=(root / "mesh").as_uri())
            stack.callback(torch.distributed.destroy_process_group)
            mesh = torch.distributed.device_mesh.init_device_mesh("cpu", (1,))
            with patch("torch.distributed.fsdp.fully_shard", partial(fully_shard, mesh=mesh)):
                model = training.build(config, 0, fields)
            optimizer = training.ShardAdamW(model, 0, 1, 0, config["lr"], fields)
            for step in (1, 2):
                model.zero_grad(set_to_none=False)
                for name, parameter in model.named_parameters():
                    gradient = parameter.grad.to_local()
                    self.assertEqual(gradient.data_ptr(), fields["gradient", name].data_ptr())
                    self.assertEqual(gradient.count_nonzero().item(), 0)
                    gradient.fill_(step)
                optimizer.update()
                for name, parameter in model.named_parameters():
                    weight = parameter.to_local()
                    if weight.dtype == torch.float32:
                        self.assertEqual(weight.data_ptr(), fields["parameter", name].data_ptr())
                    torch.testing.assert_close(weight, reader["parameter", name].to(weight.dtype), rtol=0, atol=0)
                torch.testing.assert_close(reader, fields, rtol=0, atol=0)

    def test_accumulation(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary) / "run"
            with connect(run, create=True) as kvspace:
                write_tensor(kvspace, "/control/requested", torch.tensor(2, dtype=torch.uint64))
                write_tensor(kvspace, "/control/checkpointing", torch.tensor(False))
                write_tensor(kvspace, "/rank/published", torch.tensor(0, dtype=torch.uint64))
                for number in range(1, 7):
                    publish_step(kvspace, "/rank/published", number, accumulation=3)
                    self.assertEqual(checkpointing(kvspace), number == 6)
                with self.assertRaises(ValueError):
                    publish_step(kvspace, "/rank/published", 7, accumulation=3)

    def test_delayed_pod(self):
        roles = ROOT / "tutorial/13-fsdp-offload"
        config = dict(CONFIG, workers_per_pod=1, steps=3, decoder=dict(width=8, heads=2, layers=1, length=3))
        shapes = shards.schema(config)
        with tempfile.TemporaryDirectory() as temporary, ExitStack() as stack:
            root = Path(temporary)
            runs = [root / f"pod-{pod}" / "run" for pod in range(2)]
            archives = [root / f"archive-{pod}" for pod in range(2)]
            (root / "config.json").write_text(json.dumps(config))

            def start(role, *arguments):
                child = subprocess.Popen([sys.executable, "-u", roles / role, *arguments],
                                         stdout=subprocess.PIPE, text=True)
                stack.callback(child.stdout.close)
                stack.callback(child.wait)
                stack.callback(child.kill)
                return child

            def wait(condition):
                deadline = time.monotonic() + 20
                while not condition():
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(0.01)

            def counter(run, name):
                with connect(run) as kvspace:
                    return load_counter(kvspace, "/control/" + name)

            coordinator = start("coordinator", root / "control", "--job", "trial", "--host", "127.0.0.1",
                                "--port", "0", "--pods", "2", "--config", root / "config.json", "--targets", "2", "3")
            port = coordinator.stdout.readline().split()[0].split("=")[1]
            controls, fields = [], []
            for pod, run in enumerate(runs):
                run.parent.mkdir()
                controls.append(start("control", run, "--host", "127.0.0.1", "--port", port,
                                      "--job", "trial", "--pod", str(pod)))
                wait(lambda: (run / "configured").exists())
                with connect(run) as kvspace:
                    self.assertTrue(checkpointing(kvspace))
                    job = read_config(kvspace, "/job/")
                shards.prepare(run, archives[pod], config, job, stack)
                fields.append(training.live_fields(run, config, shapes, pod, 2, True))
                with connect(run) as kvspace:
                    store_counter(kvspace, "/control/ready", 1)

            def update(pod, step):
                run = runs[pod]
                with patch("kvtorch.kvspace.watch", side_effect=AssertionError("unexpected wait")):
                    next_step(run)
                for tensor in fields[pod].values():
                    tensor.fill_(step)
                with connect(run) as kvspace:
                    publish_step(kvspace, shards.rank_root(pod, pod) + "published", step)
                    self.assertEqual(checkpointing(kvspace), step in (2, 3))

            fast = start("checkpoint", runs[0], archives[0])
            interrupted = start("checkpoint", runs[1], archives[1])
            wait(lambda: counter(runs[0], "requested") == 2)
            update(0, 1)
            update(0, 2)
            wait(lambda: counter(runs[0], "saved") == 2)
            self.assertFalse((root / "control/latest.json").exists())
            sleeper = subprocess.Popen([sys.executable, "-c",
                "import sys; from kvtorch.kvspace import next_step; print('ready',flush=True); next_step(sys.argv[1])",
                runs[0]], stdout=subprocess.PIPE, text=True)
            stack.callback(sleeper.stdout.close)
            stack.callback(sleeper.wait)
            stack.callback(sleeper.kill)
            self.assertEqual(sleeper.stdout.readline().strip(), "ready")
            with self.assertRaises(subprocess.TimeoutExpired):
                sleeper.wait(0.2)
            interrupted.kill()
            interrupted.wait()
            update(1, 1)
            update(1, 2)
            self.assertEqual(counter(runs[0], "committed"), 0)
            slow = start("checkpoint", runs[1], archives[1])
            self.assertEqual(sleeper.wait(20), 0)
            for pod, run in enumerate(runs):
                wait(lambda: counter(run, "requested") == 3)
                self.assertEqual(counter(run, "committed"), 2)
                update(pod, 3)
            for process in [coordinator, fast, slow, *controls]:
                self.assertEqual(process.wait(20), 0)
            for pod, archive in enumerate(archives):
                restored = root / f"restore-{pod}"
                restored.mkdir()
                snapshot = f"{job['session']}-2"
                shards.prepare(restored, archive, config, dict(job, pod=pod, restore=dict(step=2, snapshot=snapshot)), stack)
                restored_fields = training.live_fields(restored, config, shapes, pod, 2, True)
                for tensor in restored_fields.values():
                    self.assertTrue(torch.all(tensor == 2))
                for step in (2, 3):
                    path = shards.directory(archive, f"{job['session']}-{step}", pod)
                    with connect(path) as saved:
                        for kind, name in fields[pod]:
                            tensor = _value(saved, shards.shard_key(kind, name, pod))
                            self.assertTrue(torch.all(tensor == step))
                            del tensor

    def optimizer(self, model, world, rate):
        fields = {(kind, "weight"): torch.zeros_like(model.weight, dtype=torch.float32) for kind in shards.KINDS}
        fields["parameter", "weight"] = model.weight.detach().float()
        fields["gradient", "weight"] = torch.zeros_like(model.weight)
        model.weight.grad = fields["gradient", "weight"]
        return ShardAdamW(model, 0, world, 0, rate, fields)

    @patch.object(training, "local_view", side_effect=lambda tensor, *args: tensor.detach())
    def test_small_updates(self, _):
        model = torch.nn.Linear(2, 1, bias=False, dtype=torch.bfloat16)
        model.weight.detach().fill_(1)
        optimizer = self.optimizer(model, 1, 0.0001)
        weight = torch.nn.Parameter(model.weight.float().detach())
        reference = torch.optim.AdamW([weight], lr=0.0001, foreach=False)
        for step in range(64):
            model.weight.grad.fill_(1)
            weight.grad = model.weight.grad.float()
            optimizer.update()
            reference.step()
            if step == 31:
                fields = {key: value.clone() for key, value in optimizer.fields.items()}
                model.weight.grad = fields["gradient", "weight"]
                optimizer = ShardAdamW(model, 0, 1, step + 1, 0.0001, fields)
        self.assertLess(model.weight.max().item(), 1)
        torch.testing.assert_close(optimizer.fields["parameter", "weight"], weight, rtol=0, atol=0)
        torch.testing.assert_close(model.weight, weight.bfloat16(), rtol=0, atol=0)

    def test_unpublished(self):
        cfg = dict(CONFIG, workers_per_pod=2)
        meta = shards.record(dict(job="trial", pods=1, pod=0), cfg, "trial-1", 1, 0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "partial"
            with self.assertRaises(KeyError):
                shards.write_shard(path, meta, {"head.weight": (4, 2)}, {})
            with connect(path) as space, self.assertRaises(FileNotFoundError):
                shards.validate(space, meta, {"head.weight": (4, 2)})

    @patch.object(training, "local_view", side_effect=lambda tensor, *args: tensor.detach())
    def test_local_update(self, _):
        torch.manual_seed(91)
        for dtype in (torch.float32, torch.bfloat16):
            model = torch.nn.Linear(16, 8, bias=False, dtype=dtype)
            weight = torch.nn.Parameter(model.weight.detach().float().clone())
            baseline = torch.optim.AdamW([weight], lr=0.001, foreach=False)
            opt = self.optimizer(model, 2, 0.001)
            for step in (1, 2):
                model.weight.grad.normal_()
                weight.grad = model.weight.grad.float()
                baseline.step()
                opt.update()
                fields = opt.fields
                torch.testing.assert_close(model.weight, weight.to(dtype), rtol=0, atol=0)
                for key in ("exp_avg", "exp_avg_sq"):
                    torch.testing.assert_close(fields["optimizer/" + key, "weight"],
                                               baseline.state[weight][key], rtol=0, atol=0)
                torch.testing.assert_close(fields["parameter", "weight"], weight, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
