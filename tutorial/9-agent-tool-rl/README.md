# Agent 工具调用 RL：观测与动作

本教程角色为 `dataloader`、`reinforcement_learning`、`training`、`checkpoint`，另有 `holder` 初始化并常驻持有显存。各角色分别从同一运行目录的 KVTree 读取配置。

- 每步动作附带工具观测 `observation`，形状 `(batch, group, steps, tool_count)`。
- 采样进程按动作编号构造模拟的 one-hot 观测，写入 `/reinforcement_learning` 环。训练组当前只使用动作、奖励和行为策略对数概率，观测尚未参与下一步决策或损失。

图中箭头表示运行时通过 KVSpace 传递的数据或等待的发布计数。各角色源码相互独立。

![数据流](dependencies.svg)

## 启动

先构建 KVSpace 和 deepx-heap-cuda。命令从 kvtorch 根目录执行。各角色可分别部署，启动时把对应目录换成独立仓库的绝对路径即可。

```sh
roles="$PWD/tutorial/9-agent-tool-rl"
export KVSPACE_LIBRARY="$PWD/../kvspace/build"
export PYTHONPATH="$PWD:$PWD/../kvspace/bindings/py:$PWD/../deepx-heap-cuda/bindings/py"
export LD_LIBRARY_PATH="$PWD/../deepx-heap-cuda/build:${LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
run=$(mktemp -d)/training
python3 "$roles/holder" "$run" --processes 2 &
owner=$!
```

看到 `device storage ready` 后启动业务角色。

```sh
python3 "$roles/dataloader" "$run" &
python3 "$roles/reinforcement_learning" "$run" &
python3 "$roles/checkpoint" "$run" --interval 8 &
python3 -m torch.distributed.run --standalone --nproc-per-node=2 "$roles/training" "$run"
```

末批归档完成后，执行 `kill "$owner"` 释放显存。显存仍在时，直接重启退出的角色，训练组需要整组重启。显存丢失时，停止旧任务，在新目录从已完成归档重建。看到显存就绪后，重新执行上面的业务角色命令。

```sh
old="$run"
run=$(mktemp -d)/training
python3 "$roles/holder" "$run" --resume-from "$old/checkpoint" &
owner=$!
```
