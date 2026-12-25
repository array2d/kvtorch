# GRPO：组内相对优势的策略优化

本教程角色为 `dataloader`、`reinforcement_learning`、`training`、`checkpoint`，另有 `holder` 初始化并常驻持有显存。各角色分别从 [KVTree](../../README.md#kvtree) 读取配置。

与 [1-ddp-vit](../1-ddp-vit/README.md) 的区别只在采样与损失：

- 采样进程对每个输入抽取 `group_size` 个动作，保存动作、逐样本奖励、行为策略对数概率。
- 训练组在组内对奖励做标准化得到优势，再对策略比值做裁剪（`clamp(0.8, 1.2)`）并取最小值，得到 GRPO 损失。

![依赖关系](dependencies.svg)

## 启动

在仓库根目录完成[构建](../../README.md#构建与验证)。

```sh
export KVSPACE_LIBRARY="$PWD/../kvspace/build"
export PYTHONPATH="$PWD:$PWD/../kvspace/bindings/py:$PWD/../deepx-heap-cuda/bindings/py"
export LD_LIBRARY_PATH="$PWD/../deepx-heap-cuda/build:${LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
run=$(mktemp -d)/training
python3 -m tutorial.2-grpo.holder "$run" --processes 2 &
owner=$!
```

看到 `device storage ready` 后启动业务角色。

```sh
python3 -m tutorial.2-grpo.dataloader "$run" &
python3 -m tutorial.2-grpo.reinforcement_learning "$run" &
python3 -m tutorial.2-grpo.checkpoint "$run" --interval 8 &
python3 -m torch.distributed.run --standalone --nproc-per-node=2 -m tutorial.2-grpo.training "$run"
```

结束后 `kill "$owner"` 释放显存。恢复与重建流程与 [1-ddp-vit](../1-ddp-vit/README.md) 相同。
