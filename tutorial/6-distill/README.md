# 知识蒸馏：teacher 只读权重

本教程角色为 `dataloader`、`teacher`、`training`、`checkpoint`，另有 `holder` 初始化并常驻持有显存。各角色分别从同一运行目录的 KVTree 读取配置。

- `holder` 把初始权重写到运行空间和检查点的 `/frozen/parameter.*`，仅初始化时写一次。恢复时从检查点读取这份固定权重，旧归档缺少该目录时无法直接恢复。
- `teacher` 进程加载这份冻结权重，对每批输入产出 logits，写入 `/teacher` 环。
- 训练组用 temperature 缩放的 KL 散度对齐 teacher 与 student 的分布。此例默认让两者从相同权重启动，在相同前向条件下初始 KL 为零。实际蒸馏应提供独立训练的教师权重。

图中箭头表示运行时通过 KVSpace 传递的数据或等待的发布计数。各角色源码相互独立。

![数据流](dependencies.svg)

## 启动

先构建 KVSpace 和 deepx-heap-cuda。命令从 kvtorch 根目录执行。各角色可分别部署，启动时把对应目录换成独立仓库的绝对路径即可。

```sh
roles="$PWD/tutorial/6-distill"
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
python3 "$roles/teacher" "$run" &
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
