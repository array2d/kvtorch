# QLoRA：冻结基座 + 低秩适配器

本教程角色为 `dataloader`、`training`、`checkpoint`，另有 `holder` 初始化并常驻持有显存。各角色分别从 [KVTree](../../README.md#kvtree) 读取配置。

与 [3-finetune](../3-finetune/README.md) 的区别只在参数化：

- 分类头被替换为 `LowRankAdapter`（`down` 与 `up` 两个低秩线性层）。
- 基座参数 `requires_grad=False` 冻结，只有适配器的 `down` 与 `up` 参与更新。
- 优化器仍持有全部参数以复用 `RegisteredAdamW` 的显存槽绑定；冻结参数梯度为零、不更新。

![依赖关系](dependencies.svg)

## 启动

在仓库根目录完成[构建](../../README.md#构建与验证)。

```sh
export KVSPACE_LIBRARY="$PWD/../kvspace/build"
export PYTHONPATH="$PWD:$PWD/../kvspace/bindings/py:$PWD/../deepx-heap-cuda/bindings/py"
export LD_LIBRARY_PATH="$PWD/../deepx-heap-cuda/build:${LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
run=$(mktemp -d)/training
python3 -m tutorial.4-qlora.holder "$run" --processes 2 &
owner=$!
```

看到 `device storage ready` 后启动业务角色。

```sh
python3 -m tutorial.4-qlora.dataloader "$run" &
python3 -m tutorial.4-qlora.checkpoint "$run" --interval 8 &
python3 -m torch.distributed.run --standalone --nproc-per-node=2 -m tutorial.4-qlora.training "$run"
```

结束后 `kill "$owner"` 释放显存。恢复与重建流程与 [1-ddp-vit](../1-ddp-vit/README.md) 相同。
