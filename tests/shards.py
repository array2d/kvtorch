"""CPU checks for FSDP geometry, mixed dtypes and immutable shard recovery."""
import importlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from inspect_shards import reshard
from kvtorch.kvspace import connect, load_counter
from kvtorch.config import write_config
from kvtorch.kvtorch import write_tensor
from kvtorch.kvtorch import _value

ROOT = Path(__file__).resolve().parents[1]
shards = importlib.import_module("tutorial.13-fsdp-offload.training.__main__")
plan, ShardAdamW = shards.plan, shards.ShardAdamW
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
                old = shards.indices(32, 117, 4, 2, 2)
                new = shards.indices(32, 117, world, updated["batch"], 2)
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

    def test_checkpoint_owner(self):
        checkpoint = importlib.import_module("tutorial.13-fsdp-offload.checkpoint.__main__")
        config = dict(CONFIG, workers_per_pod=1, steps=1, decoder=dict(width=8, heads=2, layers=1, length=3))
        job = dict(job="trial", pods=1, pod=0, session="session", restore=dict(step=0))
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary) / "run"
            archive = Path(temporary) / "archive"
            with connect(run, create=True) as kvspace:
                write_config(kvspace, "/configuration/", config)
                write_config(kvspace, "/job/", job)
                for key in ("/control/ready", "/control/requested", "/control/saved", shards.rank_root(0, 0) + "published"):
                    write_tensor(kvspace, key, torch.tensor(int(key != "/control/saved"), dtype=torch.uint64))
            shapes = shards.schema(config)
            tensors = {(kind, name): torch.ones(shape, dtype=shards.field_dtype(config, kind, name))
                       for name, shape in shapes.items() for kind in shards.KINDS}
            path = shards.directory(run / "pending", "session-1", 0)
            shards.write_shard(path, shards.record(job, config, "session-1", 1, 0), shapes, tensors)
            self.assertFalse(archive.exists())
            with connect(path) as kvspace:
                shards._value(kvspace, "/training/published").zero_()
            with self.assertRaises(ValueError):
                checkpoint.checkpoint(run, archive)
            self.assertFalse((archive / "session-1").exists())
            with connect(run) as kvspace:
                self.assertEqual(load_counter(kvspace, "/control/saved"), 0)
            with connect(path) as kvspace:
                shards._value(kvspace, "/training/published").fill_(1)
            checkpoint.checkpoint(run, archive)
            self.assertFalse(path.exists())
            self.assertTrue((archive / "session-1/index").exists())
            with connect(run) as kvspace:
                self.assertEqual(load_counter(kvspace, "/control/saved"), 1)

    @patch.object(shards, "local_view", side_effect=lambda tensor, *args: tensor.detach())
    def test_small_updates(self, _):
        model = torch.nn.Linear(2, 1, bias=False, dtype=torch.bfloat16)
        model.weight.detach().fill_(1)
        optimizer = ShardAdamW(model, 0, 1, 0, 0.0001)
        weight = torch.nn.Parameter(model.weight.float().detach())
        reference = torch.optim.AdamW([weight], lr=0.0001, foreach=False)
        for step in range(64):
            model.weight.grad = torch.ones_like(model.weight)
            weight.grad = model.weight.grad.float()
            optimizer.update()
            reference.step()
            if step == 31:
                fields = optimizer.fields
                optimizer = ShardAdamW(model, 0, 1, step + 1, 0.0001)
                for key, value in fields.items():
                    optimizer.fields[key].copy_(value)
                optimizer.refresh()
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

    @patch.object(shards, "local_view", side_effect=lambda tensor, *args: tensor.detach())
    def test_local_update(self, _):
        torch.manual_seed(91)
        for dtype in (torch.float32, torch.bfloat16):
            model = torch.nn.Linear(16, 8, bias=False, dtype=dtype)
            weight = torch.nn.Parameter(model.weight.detach().float().clone())
            baseline = torch.optim.AdamW([weight], lr=0.001, foreach=False)
            opt = ShardAdamW(model, 0, 2, 0, 0.001)
            for step in (1, 2):
                model.weight.grad = torch.randn_like(model.weight)
                weight.grad = model.weight.grad.float()
                baseline.step()
                opt.update()
                fields = opt.snapshot(step)
                torch.testing.assert_close(model.weight, weight.to(dtype), rtol=0, atol=0)
                for key in ("exp_avg", "exp_avg_sq"):
                    torch.testing.assert_close(fields["optimizer/" + key, "weight"],
                                               baseline.state[weight][key], rtol=0, atol=0)
                torch.testing.assert_close(fields["parameter", "weight"], weight, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
