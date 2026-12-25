"""CPU checks for FSDP geometry, mixed dtypes and immutable shard recovery."""
import importlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from kvtorch.kvspace import connect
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
        self.assertEqual(info["snapshot_bytes"], 1208147148800)
        cfg["fsdp"]["block_dtype"] = "float32"
        self.assertEqual(plan(cfg, 16)["snapshot_bytes"], info["parameters"] * 16)
        with self.assertRaises(ValueError):
            shards.bounds(5, 3, 4)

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
                with torch.no_grad():
                    weight.copy_(model.weight)


if __name__ == "__main__":
    unittest.main(verbosity=2)
