# 数据合成：生成式数据角色

本教程没有 dataloader 角色，由 `synthesizer` 生成批次数据。各角色分别从 [KVTree](../../README.md#kvtree) 读取配置，`holder` 负责初始化并常驻持有显存。

与 [3-finetune](../3-finetune/README.md) 的区别：

- 没有外部 dataloader，改由 `synthesizer` 进程按批生成带噪声的图像与标签。
- `synthesizer` 独占 `/synthesizer` 环，训练组消费同一份数据。

![依赖关系](dependencies.svg)

## 启动

在仓库根目录完成[构建](../../README.md#构建与验证)。

```sh
export KVSPACE_LIBRARY="$PWD/../kvspace/build"
export PYTHONPATH="$PWD:$PWD/../kvspace/bindings/py:$PWD/../deepx-heap-cuda/bindings/py"
export LD_LIBRARY_PATH="$PWD/../deepx-heap-cuda/build:${LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
run=$(mktemp -d)/training
python3 -m tutorial.8-synthetic-data.holder "$run" --processes 2 &
owner=$!
```

看到 `device storage ready` 后启动业务角色。

```sh
python3 -m tutorial.8-synthetic-data.checkpoint "$run" --interval 8 &
python3 -m torch.distributed.run --standalone --nproc-per-node=2 -m tutorial.8-synthetic-data.training "$run"
```

结束后 `kill "$owner"` 释放显存。恢复与重建流程与 [1-ddp-vit](../1-ddp-vit/README.md) 相同。
