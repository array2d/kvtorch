"""CPU checks for the independent benchmark deployments and the published observations."""

import json
import runpy
from pathlib import Path

import torch
from compare_benchmark import compare, records

ROOT = Path(__file__).resolve().parents[1]
a = ROOT / "tutorial/14-integrated"
b = ROOT / "tutorial/15-split"
for path in ("config.json", "training/engine.py"):
    assert (a / path).read_bytes() == (b / path).read_bytes(), path
cfg = json.loads((a / "config.json").read_text())
engine = runpy.run_path(str(a / "training/engine.py"))
d, t, n = cfg["width"], cfg["length"], cfg["layers"]
with torch.device("meta"):
    decoder = engine["Decoder"](cfg)
linear = sum(m.weight.numel() for m in decoder.modules() if isinstance(m, torch.nn.Linear))
assert engine["flops_per_token"](cfg) == 6 * linear + 6 * n * d * (t + 1)

# Exercise wraparound and next-token alignment on the source file's bytes.
tokens = torch.frombuffer(bytearray(Path(__file__).read_bytes()), dtype=torch.uint8)
small = dict(cfg, batch=2, length=32, steps=8, accumulation=3)
first, second = [
    runpy.run_path(str(p))["windows"] for p in (a / "training/corpus.py", b / "dataloader/__main__.py")
]
ids = []
for rank in range(4):
    offsets, data = first(tokens, small, rank, 4)
    torch.testing.assert_close((offsets, data), second(tokens, small, rank, 4))
    ids.append(offsets)
    assert torch.equal(data, tokens[offsets[..., None] * 32 + torch.arange(33)])
assert all(len(set(row)) == 8 for row in torch.cat(ids, dim=1).tolist())
try:
    first(tokens, small, 0, len(tokens))
except ValueError:
    pass
else:
    raise AssertionError("oversubscribed corpus")
print("PASS compiled benchmark parity, causal FLOPs and input windows")

rows = list(records(ROOT / "benchmarks/a800.bench"))
try:
    compare(rows)
except ValueError as exc:
    assert "loss spread" in str(exc)
else:
    raise AssertionError("strict comparison should reject the recorded loss differences")
summary = compare(rows, loss_atol=1e-4)
assert 0 < summary["max_loss_spread"] < 1e-4
assert summary["distinct_state_digests"] == 4
assert all(summary[k]["launch_s"] > summary[k]["loop_s"] for k in ("integrated", "split"))
assert rows[0]["config"] == cfg
assert rows[0]["flops_per_token"] == engine["flops_per_token"](cfg)
assert rows[0]["parameters"] == sum(p.numel() for p in decoder.parameters())
for key, value in (("targets", [1, cfg["steps"]]), ("graphs_max", 0), ("mfu", 1), ("losses", [])):
    try:
        compare([*rows[:-1], {**rows[-1], key: value}], loss_atol=1e-4)
    except ValueError:
        pass
    else:
        raise AssertionError(f"accepted mismatched {key}")
print("PASS benchmark observations and mismatch rejection")

exact = list(records(ROOT / "benchmarks/a800-b128.bench"))
assert exact[0]["config"] == dict(cfg, batch=128)
assert compare(exact)["distinct_state_digests"] == 1
print("PASS batch 128 exact loss and training digest comparison")
