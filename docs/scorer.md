<a id="replace-the-dpo-reference-scorer"></a>

# 7. Replacing a reference scorer

Direct preference optimization (DPO) compares a policy with a fixed reference on chosen and rejected responses. Can a cached table replace live inference without changing the first policy update? We hold the input order, initial policy and reference weights fixed. A mismatch in either score vector, the loss or any updated field rejects the substitution.

## Scoring contract

The [reference worker](../tutorial/5-dpo/reference/__main__.py) computes log probabilities for the chosen and rejected labels. The [trainer](../tutorial/5-dpo/training/__main__.py) reads two vectors in input order. A lookup service can replace the worker when it honors the same contract.

**Table 11.** Scoring operations in execution order.

| Operation | Contract |
|---|---|
| Resume | Start at `/reference/written + 1`. Wait for `/dataloader/written` to reach that batch. |
| Match samples | Read `image`, `chosen_label` and `rejected_label`. Use the fixed weights in `/frozen/` or cached scores for that exact reference. |
| Publish batch n | Write two batch-length float32 vectors in sample order and one int64 scalar, then advance `/reference/written`. |

```python
from kvtorch.kvtorch import write_ring

def publish_scores(directory, n, chosen_logp, rejected_logp, policy_step):
    write_ring(directory, "reference", n, {
        "chosen_log_probability": chosen_logp,
        "rejected_log_probability": rejected_logp,
        "policy_step": policy_step,
    })
```

Write all three fields. `policy_step` is the latest published training step when the scorer reads the input. It can differ from the batch number. The current DPO trainer consumes the two vectors. Cache correctness also depends on the dataset, IDs, label semantics, preprocessing and frozen weights.

## What the comparison tests

Two separate CPU processes score the same 32 Semeion digit pairs. The first computes scores for all classes with the frozen model and caches them by sample ID. The second reads the table without loading a model. Both runs use the tutorial input ring, `inputs` and `dpo_loss` and perform one AdamW update. A fixed seed initializes a nonzero reference head so classes can get different scores. Each policy starts with that head scaled by 0.8.

### Result

The live and cached runs agreed on both vectors for 32 pairs, the scalar loss and all 20 updated model fields. This comparison tests the effect of replacing the scorer on a consumer, including its optimizer update.

```text
PASS 32 pairs 20 state fields
```

Zero-tolerance assertions compare both sets of log probabilities, loss and all updated model fields. This experiment covers one CPU update. GPU execution, distributed communication and cache invalidation require separate tests.

## Reproduce

Complete the [CPU quickstart](start.md#cpu-quickstart) and run this from the repository root in the same shell. Only the comparison harness loads multiple role entry points.

```sh
python3 -m pip install torchvision==0.22.1
python3 tutorial/5-dpo/dataloader --download
python3 - <<'PYTHON'
from pathlib import Path
from tempfile import TemporaryDirectory
import runpy, subprocess, sys, torch
from torchvision.models.vision_transformer import VisionTransformer

torch.set_num_threads(1)
holder = runpy.run_path("tutorial/5-dpo/holder")
training = runpy.run_path("tutorial/5-dpo/training")
cfg = dict(holder["CONFIGURATION"], processes=1, epochs=1, batches_per_epoch=1,
           accumulation=1, mixed_precision=False, shared_device=False, compiled=False)
arch = holder["MODEL"]
initial = holder["initial_state"](cfg)
initial["parameter.heads.head.weight"].normal_(std=0.1)

scorer = """
import sys, torch
from kvtorch.config import read_config, write_config
from kvtorch.kvspace import connect
from kvtorch.kvtorch import read_frozen_parameters, read_ring, read_state, scalars, write_ring

torch.set_num_threads(1)
run, mode, cache = sys.argv[1:]
with connect(run) as space:
    batch = read_ring(space, "dataloader", 1, ("sample", "image", "chosen_label", "rejected_label"))
    step = read_state(space, "training", ["step"])["step"].clone()
    if mode == "live":
        from torchvision.models.vision_transformer import VisionTransformer
        ref = VisionTransformer(**scalars(space, "/model/"))
        weights = read_frozen_parameters(space)
        ref.load_state_dict({k.removeprefix("parameter."): v for k, v in weights.items()})
if mode == "live":
    with torch.no_grad():
        scores = ref.eval()(batch["image"]).log_softmax(1)
    with connect(cache, create=True) as db:
        write_config(db, "/lookup/", {int(key): score for key, score in zip(batch["sample"], scores)})
else:
    with connect(cache) as db:
        table = read_config(db, "/lookup/")
        scores = torch.stack([table[int(key)] for key in batch["sample"]])
rows = torch.arange(len(scores))
write_ring(run, "reference", 1, dict(
    chosen_log_probability=scores[rows, batch["chosen_label"]],
    rejected_log_probability=scores[rows, batch["rejected_label"]],
    policy_step=step))
"""

def first_step(root, mode):
    run = root / mode
    holder["initialize"](run, cfg, arch, initial)
    subprocess.run([sys.executable, "tutorial/5-dpo/dataloader", run], check=True)
    subprocess.run([sys.executable, "-c", scorer, run, mode, root / "cache"], check=True)
    data = training["inputs"](run, 1, slice(None), "cpu")
    model = VisionTransformer(**arch)
    model.load_state_dict({k.removeprefix("parameter."): v for k, v in initial.items()
                           if k.startswith("parameter.")})
    with torch.no_grad():
        model.heads.head.weight.mul_(0.8)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], foreach=False)
    scores = model(data["image"]).log_softmax(1)
    rows = torch.arange(len(scores))
    a, b = data["chosen_reference"], data["rejected_reference"]
    loss = training["dpo_loss"](scores[rows, data["chosen_label"]],
                                scores[rows, data["rejected_label"]], a, b, cfg["preference_beta"])
    loss.backward()
    optimizer.step()
    return a, b, loss.detach(), model.state_dict()

with TemporaryDirectory() as tmp:
    live = first_step(Path(tmp), "live")
    cached = first_step(Path(tmp), "cached")
    torch.testing.assert_close(live, cached, rtol=0, atol=0)
    print("PASS", len(live[0]), "pairs", len(live[3]), "state fields")
PYTHON
```

---

[6. Evaluation of process separation](benchmark.md) · [8. Sharded model state](fsdp.md)
