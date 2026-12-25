# DPO 评分器替换实验

[返回首页](../README.md) · [运行环境](start.md) · [DPO 教程](../tutorial/5-dpo/)

## 替换一个评分器

[DPO 教程](../tutorial/5-dpo/) 的[参考评分器](../tutorial/5-dpo/reference/__main__.py)为每个样本的优选与落选标签计算对数概率。[训练组](../tutorial/5-dpo/training/__main__.py)只读取与该批样本顺序一致的两组分数。评分器可以独立更换，前提是保持下面的约定。

| 评分器的工作 | 和其他角色的约定 |
|---|---|
| 确定从哪一批开始 | 从 `/reference/written + 1` 继续，等 `/dataloader/written` 到达同一批号 |
| 对齐样本 | 从输入环读取 `image`、`chosen_label`、`rejected_label`，使用 `/frozen/` 的固定参考权重 |
| 交付第 n 批分数 | 按样本原顺序写入两个长度为批大小的 float32 向量和一个 int64 标量，再发布 `/reference/written` |

```python
from kvtorch.kvtorch import write_ring

def publish_scores(directory, n, chosen_logp, rejected_logp, policy_step):
    write_ring(directory, "reference", n, {
        "chosen_log_probability": chosen_logp,
        "rejected_log_probability": rejected_logp,
        "policy_step": policy_step,
    })
```

三个字段都要写。`policy_step` 来自评分器读取第 n 批输入时最近一次训练提交的 `step`，可以与批号不同。当前 DPO 训练组只取两个分数向量。查表时还必须保证数据集、样本 ID、标签含义、预处理和冻结权重一致。

### 实测一次替换

下面的 CPU 对照实验启动两个独立的评分进程。第一次按固定参考权重计算各类别分数，并按样本 ID 缓存。第二次直接查表，评分进程无需加载模型。两次都使用教程的输入环、`inputs` 和 `dpo_loss`，执行相同的一步 CPU AdamW 更新。为避免初始化时各类得分相同，实验固定随机种子，初始化非零的参考分类头，将两次策略的初始分类头都缩放到它的 0.8 倍。

```text
PASS 32 pairs 20 state fields
```

断言以零容差检查优选和落选分数、损失及更新后的全部模型状态。此实验验证了评分器替换与首步计算，未覆盖 GPU、分布式通信或线上缓存失效。

## 复现命令

先完成 [CPU 试跑](start.md#在-cpu-上验证恢复)，在同一终端从仓库根目录运行。下方对照程序只为实验加载各角色入口，各角色自身无需导入其他角色。

```sh
python3 -m pip install torchvision==0.22.1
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
    table = torch.empty_like(scores)
    table[batch["sample"]] = scores
    with connect(cache, create=True) as db:
        write_config(db, "/lookup/", {"scores": table})
else:
    with connect(cache) as db:
        scores = read_config(db, "/lookup/")["scores"][batch["sample"]]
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
