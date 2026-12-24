# 四类独立进程训练视觉 Transformer

初始化后，四个角色分别从 KVSpace 读取配置。每个角色目录都能作为独立 Python 模块运行，依赖已安装的 kvtorch、KVSpace、PyTorch 和 torchvision。角色之间没有源码导入。初始化、采样和训练使用 torchvision 的 `VisionTransformer`，模型构造参数见 [KVTree](../../README.md#kvtree)。

## 启动

在仓库根目录完成 [构建](../../README.md#构建与验证) 后执行。下例用两个训练进程共享一张显卡。两张显卡时将最后一个参数 `gloo` 换成 `nccl`，并让两个训练进程都能看到这两张卡。

```sh
export KVSPACE_LIBRARY="$PWD/../kvspace/build"
export PYTHONPATH="$PWD:$PWD/../kvspace/bindings/py"
export OMP_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
run=$(mktemp -d)/training
python3 -m tutorial.1-ddp-vit.initializer "$run" 2
python3 -m tutorial.1-ddp-vit.dataloader "$run" &
python3 -m tutorial.1-ddp-vit.reinforcement_learning "$run" &
python3 -m tutorial.1-ddp-vit.checkpoint "$run" &
python3 -m torch.distributed.run --standalone --nproc-per-node=2 -m tutorial.1-ddp-vit.training "$run" gloo
wait
```

## 恢复

保留运行目录，跳过初始化，重新执行退出角色的命令。任一训练成员退出都会中断集合通信，重启时使用原来的进程数重新启动整个训练组。

- 数据加载从 `/dataloader/written` 之后继续，按周期种子恢复打乱顺序。
- 强化学习从 `/reinforcement_learning/written` 之后继续。它依据已经提交的模型和对应输入采样。
- 训练组从 `/training/published` 选择当前槽，读取权重、AdamW、梯度累积和消费进度。
- 检查点从归档当前槽的 `consumed` 之后继续，复制最新完整状态。

每个角色有独立写锁。两个环形缓冲区都以训练提交为槽位释放依据。跨容器运行时，所有角色需要看到同一台机器上的同一运行目录及锁文件。
