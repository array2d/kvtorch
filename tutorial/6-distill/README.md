# 知识蒸馏：teacher 只读权重

本教程角色为 `dataloader`、`teacher`、`training`、`checkpoint`，另有 `holder` 初始化并常驻持有显存。各角色分别从 [KVTree](../../README.md#kvtree) 读取配置。

与 [3-finetune](../3-finetune/README.md) 的区别：

- `holder` 把初始权重另存为 `/frozen/parameter.*` 主机张量。
- `teacher` 进程加载这份冻结权重，对每批输入产出 logits，写入 `/teacher` 环。
- 训练组用 temperature 缩放的 KL 散度对齐 teacher 与 student 的分布。

![依赖关系](dependencies.svg)

## 启动

在仓库根目录完成[构建](../../README.md#构建与验证)。

```sh
export KVSPACE_LIBRARY="$PWD/../kvspace/build"
export PYTHONPATH="$PWD:$PWD/../kvspace/bindings/py:$PWD/../deepx-heap-cuda/bindings/py"
export LD_LIBRARY_PATH="$PWD/../deepx-heap-cuda/build:${LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
run=$(mktemp -d)/training
python3 -m tutorial.6-distill.holder "$run" --processes 2 &
owner=$!
```

看到 `device storage ready` 后启动业务角色。

```sh
python3 -m tutorial.6-distill.dataloader "$run" &
python3 -m tutorial.6-distill.teacher "$run" &
python3 -m tutorial.6-distill.checkpoint "$run" --interval 8 &
python3 -m torch.distributed.run --standalone --nproc-per-node=2 -m tutorial.6-distill.training "$run"
```

结束后 `kill "$owner"` 释放显存。恢复与重建流程与 [1-ddp-vit](../1-ddp-vit/README.md) 相同。
