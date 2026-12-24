# kvtorch

用 KVSpace 保存 PyTorch 的训练状态。当前示例训练一个根据上下文选择动作的线性策略。数据加载、强化学习采样、训练、检查点可以各自启动，进程之间只用 KVSpace 交接批次和训练状态。训练组内部用 PyTorch DistributedDataParallel 同步梯度。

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

## 状态与提交

- `/configuration` 保存样本分区、模型维度、学习率、训练周期和随机种子。
- `/loader/{number}` 保存按周期打乱的样本编号、输入和目标。每个 rank 读取其中不同的连续区间。
- `/actor/{number}` 保存动作、奖励、行为策略的对数概率和策略更新步数。采样随机流由种子和批次编号确定。
- `/training/{number}` 保存权重、梯度、AdamW 的一阶矩和二阶矩、更新步数、梯度累积进度、周期和已消费批次。累积进度为零时，记录的梯度仅供检查。
- `/training/published` 指向最近完整提交的微批次。各 rank 先比对状态，rank 0 写完所有字段后才原子发布批次编号。检查点进程将已提交记录复制到运行目录下的独立 KVSpace `checkpoint/space`。

原型预分配全部批次，保留每一步用于核对。文件锁覆盖每次 KVSpace 连接和访问，避免依赖不同进程命名空间之间的进程号可见性。主机张量直接映射值体，离开连接前复制需要保留的数据。显卡状态每步回传主机。当前范围为同一台机器上的进程重启，尚未验证机器断电、多机共享或大模型吞吐。
