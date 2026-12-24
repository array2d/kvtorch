# 四类独立进程训练视觉 Transformer

初始化后，四个角色分别从 KVSpace 读取配置。每个角色目录都能作为独立 Python 模块运行，依赖已安装的 kvtorch、KVSpace、PyTorch 和 torchvision。角色之间没有源码导入。初始化、采样和训练使用 torchvision 的 `VisionTransformer`，模型构造参数见 [KVTree](../../README.md#kvtree)。

## 启动

在仓库根目录完成 [构建](../../README.md#构建与验证) 后执行。下例用两个训练进程共享一张显卡。共享设备使用 Gloo。两张显卡时去掉初始化命令中的 `--shared-device`，各进程按本地编号绑定显卡，使用 NVIDIA 集合通信库（NCCL）。需要编译或混合精度时，在初始化命令添加 `--compiled` 或 `--mixed-precision`。

```sh
export KVSPACE_LIBRARY="$PWD/../kvspace/build"
export PYTHONPATH="$PWD:$PWD/../kvspace/bindings/py"
export OMP_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
run=$(mktemp -d)/training
python3 -m tutorial.1-ddp-vit.initializer "$run" --processes 2 --shared-device
python3 -m tutorial.1-ddp-vit.dataloader "$run" &
python3 -m tutorial.1-ddp-vit.reinforcement_learning "$run" &
python3 -m tutorial.1-ddp-vit.checkpoint "$run" &
python3 -m torch.distributed.run --standalone --nproc-per-node=2 -m tutorial.1-ddp-vit.training "$run"
wait
```

## 启用注册显存

使用已完成 `make device` 的环境。给上面的初始化命令添加 `--device-mapping`。在启动四个业务角色前，先在独立终端运行显存持有进程。各终端使用相同的运行目录及环境变量。

```sh
export LD_LIBRARY_PATH="$PWD/../deepx-heap-cuda/build:${LD_LIBRARY_PATH}"
python3 -m kvtorch.device_tensor_mapping "$run"
```

看到 `device storage ready` 后，再启动其他角色。训练主进程、采样进程和持有进程的第 0 张可见显卡必须相同。业务角色可以独立退出，持有进程继续保留注册显存。训练结束并完成归档后可终止持有进程。

## 恢复

保留运行目录，跳过初始化，重新执行退出角色的命令。任一训练成员退出都会中断集合通信，重启时使用原来的进程数重新启动整个训练组。

- 数据加载从 `/dataloader/written` 之后继续，按周期种子恢复打乱顺序。
- 强化学习从 `/reinforcement_learning/written` 之后继续。它依据已经提交的模型和对应输入采样。
- 训练组从 `/training/published` 选择当前槽，读取权重、AdamW、梯度累积和消费进度。
- 检查点从归档当前槽的 `consumed` 之后继续，复制最新完整状态。

显存持有进程死亡后，重新执行其启动命令。已经打开的映射继续有效。若进程在持有者离线期间新开映射，打开会失败，待持有者就绪后重启失败角色。新持有者按最后提交的主机状态重建注册显存，训练主进程在批次边界检查并重新绑定。

每个角色有独立写锁。两个环形缓冲区都以训练提交为槽位释放依据。跨容器运行时，所有角色需要看到同一台机器上的同一运行目录及锁文件。

### 只从归档重建

给初始化进程一个尚未创建的目录和现有归档。进程数和执行方式取自归档。下面的启动命令适用于原来有两个训练进程的任务。注册显存模式下，在新目录初始化后、启动业务角色前，先对 `"$restored"` 启动显存持有进程。

```sh
restored=$(mktemp -d)/training
python3 -m tutorial.1-ddp-vit.initializer "$restored" --resume-from "$run/checkpoint"
python3 -m tutorial.1-ddp-vit.dataloader "$restored" &
python3 -m tutorial.1-ddp-vit.reinforcement_learning "$restored" &
python3 -m tutorial.1-ddp-vit.checkpoint "$restored" &
python3 -m torch.distributed.run --standalone --nproc-per-node=2 -m tutorial.1-ddp-vit.training "$restored"
wait
```

新空间保留归档已提交的累积梯度，丢弃尚未消费的预取数据。两个生产者从 `consumed + 1` 重新生成输入。已经完成全部批次的归档不会重复训练。
