# Agent 工具调用 RL：观测与动作

本教程角色为 `dataloader`、`reinforcement_learning`、`training`、`checkpoint`，另有 `holder` 初始化并常驻持有显存。各角色分别从 [KVTree](../../README.md#kvtree) 读取配置。

与 [7-agent-rl](../7-agent-rl/README.md) 的区别：

- 每步动作附带工具观测 `observation`，形状 `(batch, group, steps, tool_count)`。
- 采样进程把工具返回的 one-hot 观测写入 `/reinforcement_learning` 环，训练组消费动作、奖励与观测。

![依赖关系](dependencies.svg)

## 启动

在仓库根目录完成[构建](../../README.md#构建与验证)。

```sh
export KVSPACE_LIBRARY="$PWD/../kvspace/build"
export PYTHONPATH="$PWD:$PWD/../kvspace/bindings/py:$PWD/../deepx-heap-cuda/bindings/py"
export LD_LIBRARY_PATH="$PWD/../deepx-heap-cuda/build:${LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
run=$(mktemp -d)/training
python3 -m tutorial.9-agent-tool-rl.holder "$run" --processes 2 &
owner=$!
```

看到 `device storage ready` 后启动业务角色。

```sh
python3 -m tutorial.9-agent-tool-rl.dataloader "$run" &
python3 -m tutorial.9-agent-tool-rl.reinforcement_learning "$run" &
python3 -m tutorial.9-agent-tool-rl.checkpoint "$run" --interval 8 &
python3 -m torch.distributed.run --standalone --nproc-per-node=2 -m tutorial.9-agent-tool-rl.training "$run"
```

结束后 `kill "$owner"` 释放显存。恢复与重建流程与 [1-ddp-vit](../1-ddp-vit/README.md) 相同。
