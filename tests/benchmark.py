"""CPU checks for the independent benchmark deployments and the published observations."""

import json
import runpy
import tempfile
from contextlib import ExitStack
from pathlib import Path

import torch
from compare_benchmark import compare, records
from kvtorch.kvtorch import (
    bind_replica, live_training_fields, replica_fields, replica_layout, replica_views, reserve_live_tensors, write_tensor,
)
from kvtorch.kvspace import connect
from kvtorch.keys import field_path

ROOT = Path(__file__).resolve().parents[1]
a = ROOT / "tutorial/14-integrated"
b = ROOT / "tutorial/15-split"
assert (a / "config.json").read_bytes() == (b / "config.json").read_bytes()


def model_source(example):
    source = (example / "training/engine.py").read_text()
    return source[source.index("class Block"):source.index("def run_training")]


assert model_source(a) == model_source(b)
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

def check_replica():
    checkpoint = runpy.run_path(str(b / "checkpoint"))
    for folder in ("16-video-python", "17-video-cpp"):
        assert (ROOT / "tutorial" / folder / "checkpoint/__main__.py").read_bytes() == (b / "checkpoint/__main__.py").read_bytes()
    with tempfile.TemporaryDirectory() as temporary, ExitStack() as stack:
        root = Path(temporary)
        torch.distributed.init_process_group("gloo", rank=0, world_size=1, init_method=(root / "mesh").as_uri())
        stack.callback(torch.distributed.destroy_process_group)
        model = torch.nn.Sequential(torch.nn.Conv2d(2, 4, 3), torch.nn.ReLU(), torch.nn.Conv2d(4, 1, 1))
        model.to(memory_format=torch.channels_last)
        with connect(root / "model", create=True) as kvspace:
            for name, parameter in model.named_parameters():
                write_tensor(kvspace, "/layout/" + field_path(name),
                             torch.tensor([parameter.shape, parameter.stride()]))
        layout = replica_layout(root)
        specification = {"/live/" + field_path(name): (shape, torch.float32)
                         for name, (shape, _) in replica_fields(layout).items()}
        with connect(root / "replica-cpu", create=True) as kvspace:
            reserve_live_tensors(kvspace, specification, None)
        fields = replica_views(root, layout, "cpu", True)
        optimizer = bind_replica(model, fields, 0.001, True)
        network = torch.nn.parallel.DistributedDataParallel(torch.compile(model, backend="eager", fullgraph=True))
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        inputs = torch.randn(4, 2, 8, 8)
        for step in (1, 2):
            optimizer.zero_grad(set_to_none=False)
            network(inputs).square().mean().backward()
            optimizer.step()
            for name, parameter in model.named_parameters():
                assert parameter.data_ptr() == fields["parameter." + name].data_ptr()
                assert parameter.grad.data_ptr() == fields["gradient." + name].data_ptr()
            metadata = dict(job="test", pod=0, pods=1, step=step, snapshot=f"trial-{step}",
                            config=dict(lr=0.001, accumulation=3))
            digest = dict(sha256="trial")
            checkpoint["save"](root, metadata, digest, replica_views(root, layout, "cpu", False))
            state = checkpoint["verified_state"](root, metadata, digest)
            expected = live_training_fields(model, optimizer, scaler, step=step, consumed=step*3, accumulated=0)
            torch.testing.assert_close(state, expected, rtol=0, atol=0)
            assert checkpoint["state_digest"](state) == checkpoint["state_digest"](expected)
            if step == 1:
                saved = {name: tensor.clone() for name, tensor in state.items()}
                previous = state
        torch.testing.assert_close(previous, saved, rtol=0, atol=0)
        restored = {name: state[name].clone() for name in fields}
        optimizer = bind_replica(model, restored, 0.001, False)
        actual = live_training_fields(model, optimizer, scaler, step=2, consumed=6, accumulated=0)
        torch.testing.assert_close(actual, state, rtol=0, atol=0)
        print("PASS mapped AdamW fields, channels-last layout and independent archive restore")


check_replica()
