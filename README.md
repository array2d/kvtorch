# kvtorch

用 KVSpace 保存 PyTorch 的训练状态。当前示例训练一个根据上下文选择动作的线性策略。数据加载、强化学习采样、训练、检查点可以各自启动，进程之间只用 KVSpace 交接批次和训练状态。训练组内部用 PyTorch DistributedDataParallel 同步梯度。

## KVTree

运行目录里有两个独立的 KVSpace。训练进程从 `$run/space` 恢复，初始化进程把配置写入两个空间，检查点进程再将已提交的训练记录复制到 `$run/checkpoint/space`。下面是运行时的完整目录树。每次修改键名、层级或含义，都要同步更新本节。

```text
/
├── configuration/
│   ├── features
│   ├── actions
│   ├── processes
│   ├── local_batch
│   ├── accumulation
│   ├── batches_per_epoch
│   ├── epochs
│   ├── learning_rate
│   └── seed
├── loader/
│   ├── published
│   └── {number}/
│       ├── sample
│       ├── context
│       └── target
├── actor/
│   ├── published
│   └── {number}/
│       ├── action
│       ├── reward
│       ├── behavior_log_probability
│       └── policy_step
└── training/
    ├── published
    └── {number}/
        ├── weight
        ├── gradient
        ├── first_moment
        ├── second_moment
        ├── step
        ├── accumulated
        ├── epoch
        ├── consumed
        ├── reward
        └── loss
```

`{number}` 是微批次编号。初始化时预分配从 0 到 `epochs × batches_per_epoch` 的记录。`/training/0` 保存初始权重和优化器初值。实际数据从第 1 批开始，每个分支的 `published` 给出该分支最近一次完整提交的编号。

- **模型与运行配置**　`/configuration` 保存输入维度、动作数、训练进程数、每个进程的样本数、梯度累积批数、训练周期、学习率和随机种子。
- **数据加载**　`/loader/{number}` 保存样本编号、输入和目标。一个微批次含 `processes × local_batch` 个样本，每个 rank 读取不同的连续区间。
- **强化学习采样**　`/actor/{number}` 保存动作、逐样本奖励、行为策略对数概率和策略更新步数。采样使用本批输入与上一批提交的权重。
- **训练**　`/training/{number}` 把权重、梯度、AdamW 一阶矩和二阶矩与消费进度一起提交。`step` 统计参数更新次数，`accumulated` 统计本轮已累积的微批次，`epoch` 统计完成的周期，`consumed` 统计已消费的微批次。`reward` 和 `loss` 是各 rank 的平均值。

**检查点树**只包含上图的 `/configuration/` 和 `/training/` 两个分支，字段布局相同。检查点有独立的 `/training/published`，进程重启后从下一条尚未复制的记录继续。

**恢复示例**　各 rank 比对完状态后，rank 0 写入全部字段，最后原子更新 `/training/published`。当它等于 5 且每两批更新一次参数时，`/training/5/step` 为 2，`/training/5/accumulated` 为 1。重启时加载第 5 批的权重、优化器状态和已累积的梯度，从第 6 批继续。累积进度为零时，保存的梯度仅用于核对。

详见 [设计与恢复规则（#1）](https://github.com/array2d/kvtorch/issues/1)。

## 单机多卡验证

需要 Linux x86-64、支持稀疏文件的本地文件系统、Python 3.10、带 CUDA 的 PyTorch 2.7.1、libatomic、CMake 和 C 编译器。每个训练进程独占一张可见显卡。先在 kvtorch 根目录准备相邻的 KVSpace 源码及其分配器头文件。

```sh
git clone --branch v0.3.41 --depth 1 https://github.com/array2d/kvspace.git ../kvspace
bash ../kvspace/ci/deps.sh
make build
CUDA_VISIBLE_DEVICES=0,1 make test PROCESSES=2 BACKEND=nccl
```

测试先跑连续训练，再在第 5 个微批次发布后强杀 rank 0。此时已经完成两次 AdamW 更新，下一次更新已累积一半梯度。测试重新启动整个训练组，逐字节比较每个微批次的训练记录与异步检查点，并在主机上用完整批次独立计算梯度，核对分布式梯度平均值。成功时打印两行 `PASS`。测试使用临时目录，结束时自动清理。

只有一张显卡时，让两个进程共享同一张卡，使用 Gloo 通信后端。

```sh
CUDA_VISIBLE_DEVICES=0 make test PROCESSES=2 BACKEND=gloo
```

## 分开启动

下面的命令保留运行目录。每次新实验使用不同的目录。停止后重启对应角色时，使用原目录并跳过初始化。训练组成员退出后，停止其余成员并用相同进程数重启整个训练组。

```sh
export KVSPACE_LIBRARY="$PWD/../kvspace/build"
export PYTHONPATH="$PWD:$PWD/../kvspace/bindings/py"
export OMP_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
run=$(mktemp -d)/training
python3 -m kvtorch.training initialize "$run" --processes 2
python3 -m kvtorch.training loader "$run" &
python3 -m kvtorch.training actor "$run" &
python3 -m kvtorch.training checkpoint "$run" &
torchrun --standalone --nproc-per-node=2 -m kvtorch.training training "$run" --backend nccl
wait
```

## 一个 Pod 内启动两个 runcinc 子容器

父 Pod 申请一张显卡，按 [runcinc 的 NVIDIA 运行条件](https://github.com/array2d/runcinc#nvidia-显卡) 准备挂载权限、设备清单和驱动。两个子容器共享父 Pod 的网络，各有独立的进程命名空间和可写层。单卡时两个进程都使用 `cuda:0`，通过回环网络同步梯度。

下面的命令替换上面的 `torchrun` 行。假设父容器中 `/nested/base` 为已安装 PyTorch 和 libatomic 的 Python 根文件系统，`/work` 包含本仓源码、KVSpace 的 `bindings/py` 和 `build`，`run` 为已初始化的绝对路径。两个子容器必须挂载同一运行目录。

```sh
for rank in 0 1; do
  runcinc --shim runin --name="rank$rank" --namespace=pid,uts \
    --rootfs=/nested/base --writable-layer="/nested/rank$rank" \
    --device=nvidia.com/gpu=0 --volume=/work:/work:ro --volume="$run:/training" \
    --environment=PYTHONPATH=/work:/work/bindings/py --environment=KVSPACE_LIBRARY=/work/build \
    --environment=MASTER_ADDR=127.0.0.1 --environment=MASTER_PORT=29500 --environment=GLOO_SOCKET_IFNAME=lo \
    --environment=RANK="$rank" --environment=WORLD_SIZE=2 --environment=LOCAL_RANK=0 \
    --environment=OMP_NUM_THREADS=1 --environment=CUBLAS_WORKSPACE_CONFIG=:4096:8 \
    --- /usr/local/bin/python3 -m kvtorch.training training /training --backend gloo &
done
```

在一张 RTX 2060 上，两个 Pod 各运行一个 rank 和一个 Pod 内两个 runcinc 子容器均完成了 32 个微批次、16 次 AdamW 更新。两个部署的 96 个数据字段、128 个采样字段和 320 个训练字段逐字节一致。子容器内 rank 0 在第 5 批提交后被强杀，rank 1 因通信中断退出。重新启动两个子容器后，从第 6 批继续，全部字段与连续训练一致。多卡 NCCL 路径仍待实机验证。

## 运行范围

原型预分配全部批次，保留每一步用于核对。文件锁覆盖每次 KVSpace 连接和访问，避免依赖不同进程命名空间之间的进程号可见性。主机张量直接映射值体，离开连接前复制需要保留的数据。显卡状态每步回传主机。当前范围为同一台机器上的进程重启，尚未验证机器断电、多机共享或大模型吞吐。
