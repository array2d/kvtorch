# Agent RL：多步动作与折扣奖励

本教程角色为 `dataloader`、`reinforcement_learning`、`training`、`checkpoint`，另有 `holder` 初始化并常驻持有显存。各角色分别从 [KVTree](../../README.md#kvtree) 读取配置。

与 [2-grpo](../2-grpo/README.md) 的区别：

- 采样为每个输入、每个分组产生 `steps` 步动作，形状为 `(batch, group, steps)`。
- 奖励按步折扣，训练组在 GRPO 裁剪目标上按步展开。

![依赖关系](dependencies.svg)

## 启动

在仓库根目录完成[构建](../../README.md#构建与验证)。

```sh
export KVSPACE_LIBRARY="$PWD/../kvspace/build"
export PYTHONPATH="$PWD:$PWD/../kvspace/bindings/py:$PWD/../deepx-heap-cuda/bindings/py"
export LD_LIBRARY_PATH="$PWD/../deepx-heap-cuda/build:${LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
run=$(mktemp -d)/training
python3 -m tutorial.7-agent-rl.holder "$run" --processes 2 &
owner=$!
```

看到 `device storage ready` 后启动业务角色。

```sh
python3 -m tutorial.7-agent-rl.dataloader "$run" &
python3 -m tutorial.7-agent-rl.reinforcement_learning "$run" &
python3 -m tutorial.7-agent-rl.checkpoint "$run" --interval 8 &
python3 -m torch.distributed.run --standalone --nproc-per-node=2 -m tutorial.7-agent-rl.training "$run"
```

结束后 `kill "$owner"` 释放显存。恢复与重建流程与 [1-ddp-vit](../1-ddp-vit/README.md) 相同。
