# kvtorch

kvtorch 将 PyTorch 张量和训练进度存入 [KVSpace](https://github.com/array2d/kvspace)。数据加载、强化学习采样、训练组和检查点各自拥有写入路径，可以独立启停。四个角色通过 KVTree 交接数据，训练组内部用 PyTorch 的分布式数据并行机制同步梯度。

## KVTree

运行目录下的 `space` 是共享训练空间。下图列出 [视觉 Transformer 教程](tutorial/1-ddp-vit/) 的完整路径。`{name}` 是 PyTorch 参数全名，例如 `heads.head.weight`，点号属于键名。`{slot}` 是从 0 开始的槽号。每次改动路径或含义都要同步更新本节，`make test` 会逐项比对两棵实际创建的树。

```text
/
├── configuration/
│   ├── accumulation
│   ├── batches_per_epoch
│   ├── epochs
│   ├── learning_rate
│   ├── local_batch
│   ├── processes
│   ├── ring_capacity
│   └── seed
├── control/
│   └── paused
├── model/
│   ├── hidden_dim
│   ├── image_size
│   ├── mlp_dim
│   ├── num_classes
│   ├── num_heads
│   ├── num_layers
│   └── patch_size
├── dataloader/
│   ├── written
│   └── slot/
│       └── {slot}/
│           ├── image
│           ├── sample
│           └── target
├── reinforcement_learning/
│   ├── written
│   └── slot/
│       └── {slot}/
│           ├── action
│           ├── behavior_log_probability
│           ├── policy_step
│           └── reward
└── training/
    ├── published
    └── slot/
        └── {slot}/
            ├── accumulated
            ├── consumed
            ├── epoch
            ├── gradient.{name}
            ├── gradient_present.{name}
            ├── learning_rate.0
            ├── loss
            ├── optimizer.{name}.exp_avg
            ├── optimizer.{name}.exp_avg_sq
            ├── optimizer.{name}.step
            ├── parameter.{name}
            ├── reward
            └── step
```

### 写入权与恢复

- **初始化**一次写入 `/model` 和 `/configuration`。XValue 的 `body` 存原始张量字节，`attr.langtype` 记录形状与元素类型。学习率及 AdamW 参数组的 `learning_rate.0` 使用 `float64`，维度、周期和种子使用 `int64`。各进程按存储类型读取标量。
- **数据加载**独占 `/dataloader`。第 n 个微批次写入 `n % ring_capacity` 号槽，写完才发布 `written`。默认容量为 4。生产者最多比训练组领先 4 批。
- **强化学习采样**独占 `/reinforcement_learning`。第 n 批使用第 n 批图像与训练组第 n−1 批提交的权重，保存动作、逐样本奖励、行为策略对数概率及更新步数。采样随机流由种子和批次编号确定。
- **训练组**在各 rank 上使用不同的样本分区。同步梯度后，只有 rank 0 写入 `/training`。训练状态始终只有两个槽。读者在连接锁内读取 `published % 2` 号槽，写者完整填好另一槽后再原子更新 `published`。这次发布同时确认两条输入队列的消费位置。
- **检查点**在独立的 `checkpoint/space` 中保留 `/configuration/`、`/model/` 和 `/training/` 三个分支。它读取最新完整快照，可以跳过中间批次。归档空间的 `published` 统计本地提交次数，当前槽的 `consumed` 标明实际训练批次。训练组重启使用运行空间，检查点进程可以离线再追赶。

例如，第 5 批已发布时，读者只读槽 1。此时 AdamW 已更新两次，`accumulated` 为 1。第 6 批写入槽 0 期间被强杀，重启仍从槽 1 恢复权重、两个矩、学习率与已累积的梯度。若第 6 批已经发布，重启加载槽 0 并从第 7 批开始。`gradient_present` 记录提交时梯度是否存在，`accumulated` 为零时历史梯度不参与下轮累积。

### 映射与等待

主机张量直接借用 KVSpace 值体，视图只在 `connect` 范围内有效。初始化之后不再扩容、删除或搬移任何槽位。跨空间归档直接从源视图写入目标。当前训练示例仍需在显存与主机之间传输张量。

`watch_reach` 先检查对齐的 `uint64` 计数器。需要等待时，它单独映射计数器所在的共享页，释放连接锁后用 Linux futex 等待。写者以 `store_counter` 发布并唤醒所有等待者。生产者重启时重新通知，覆盖进程在发布与唤醒之间退出的情况。`/control/paused` 为 1 时训练暂停，控制进程用同一接口写 0 恢复。

## 构建与验证

在 Linux x86-64 或 AArch64 上准备 C 编译器、CMake、libatomic、Python 3.10 及配套的 PyTorch 和 torchvision。验证环境为 Linux x86-64、PyTorch 2.7.1、torchvision 0.22.1。运行目录所在文件系统需支持稀疏文件和共享映射。

```sh
git clone --branch v0.3.41 --depth 1 https://github.com/array2d/kvspace.git ../kvspace
bash ../kvspace/ci/deps.sh
make build
```

两张显卡各运行一个训练进程，使用 NVIDIA 集合通信库（NCCL）。

```sh
CUDA_VISIBLE_DEVICES=0,1 make test BACKEND=nccl PROCESSES=2
```

一张显卡共享给两个训练进程，使用 Gloo。

```sh
CUDA_VISIBLE_DEVICES=0 make test BACKEND=gloo PROCESSES=2
```

测试核对两棵 KVTree、学习率原始属性、参数更新和完整批次梯度。先连续训练，再在第 6 批写入途中和第 8 批发布后分别强杀 rank 0，重启整个训练组，比对两个槽和最终检查点。在单张 RTX 2060 上通过了两进程 Gloo 验证。多卡 NCCL、跨机器共享和断电恢复尚未验证。

[设计讨论与初期实验](https://github.com/array2d/kvtorch/issues/1)
