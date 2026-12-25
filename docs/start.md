# kvtorch 构建与验证

[返回首页](../README.md) · [CPU 试跑](#在-cpu-上验证恢复) · [CUDA 测试](#构建与验证)

## 在 CPU 上验证恢复

[CPU 示例](../tutorial/10-host/) 让一个独立读者在训练进程退出后查看张量。它使用主机双槽，不需要显卡。前九个 GPU 教程使用单机固定进程数的 DDP，注册优化器目前支持稠密、单参数组 AdamW。

从 kvtorch 仓库根目录执行。准备 Python 3.10–3.13 环境、Git、CMake、Make、C 编译器和支持稀疏文件的本地文件系统。Linux 还需 libatomic。以下步骤假设两个依赖目录尚不存在。CPU 示例仅导入 deepx-heap-cuda 的 Python 绑定。

```sh
git clone https://github.com/array2d/kvspace.git ../kvspace
git -C ../kvspace checkout --detach 47b3c62076cbce435fd8b22ce22896798e05ac4c
git clone https://github.com/array2d/deepx-heap-cuda.git ../deepx-heap-cuda
git -C ../deepx-heap-cuda checkout --detach 5e50bfb39038f79c76993be9fd1d129467499bfb
bash ../kvspace/ci/deps.sh
python3 -m pip install torch==2.7.1
make build test-host
```

在同一终端启动几个相互独立的进程。

```sh
export KVSPACE_LIBRARY="$PWD/../kvspace/build"
export PYTHONPATH="$PWD:$PWD/../kvspace/bindings/py:$PWD/../deepx-heap-cuda/bindings/py"
run=$(mktemp -d)/training
python3 tutorial/10-host/training "$run" init --steps 8
python3 tutorial/10-host/training "$run" train --until 3
python3 tutorial/10-host/reader "$run" optimizer.0.weight.exp_avg
python3 tutorial/10-host/training "$run" train
python3 tutorial/10-host/reader "$run" step
```

第一次读取显示 `published 3` 和第 0 层权重的 AdamW 一阶矩。第二次显示 `published 8` 和 `step tensor(8)`。读者没有导入模型。`make test-host` 还会在第 4 步发布前改坏待发布权重并强制退出，检查第 3 步是否仍可读，再逐字段对照续训与连续训练的结果。

## 跨 Pod 控制

运行 `make test-multinode` 在回环网络模拟两个 Pod，验证配置分发、全员归档和中断恢复。双机 16 卡 NCCL 训练见[部署说明](../tutorial/11-multinode/)。

## 构建与验证

在 macOS 或 Linux 上尝试主机张量管理，见 [CPU 教程](../tutorial/10-host/)。`make test-host` 测试主机训练，`make test-frozen test-roles` 需安装 torchvision，验证冻结模型恢复和角色隔离。下文为 CUDA 教程的环境要求。

使用 Linux 本机文件系统，需支持稀疏文件、共享映射、文件锁及 inotify。准备 CUDA 开发工具和驱动库、C 编译器、CMake、libatomic、Python 3.10、支持 CUDA 的 PyTorch 和 torchvision。单卡测试使用 PyTorch 2.7.1、torchvision 0.22.1 和 RTX 2060。请先按 [CPU 试跑](#在-cpu-上验证恢复) 准备两个同级依赖仓库和分配器头文件。

```sh
make build device
```

`make test` 从两个仓库的 `bindings/py` 加载 Python 绑定。单独验证显存映射和撤销时，在 deepx-heap-cuda 仓库运行以下命令。

```sh
LD_LIBRARY_PATH="$PWD/build:$LD_LIBRARY_PATH" PYTHONPATH=bindings/py python3 bindings/py/tests/test_mapping.py
```

两张显卡各运行一个训练进程，使用 NVIDIA 集合通信库（NCCL）。

```sh
CUDA_VISIBLE_DEVICES=0,1 make test BACKEND=nccl PROCESSES=2
```

单张显卡共享给两个训练进程，使用 Gloo。编译和混合精度可分别开启。

```sh
CUDA_VISIBLE_DEVICES=0 make test BACKEND=gloo PROCESSES=2
CUDA_VISIBLE_DEVICES=0 make test BACKEND=gloo PROCESSES=2 COMPILED=1 MIXED_PRECISION=1
```

测试核对两棵 KVTree、只读映射、整批梯度和进程间权重一致性。故障注入覆盖优化器更新中途、进度发布前后和归档复制中途。测试还从第 5 批归档重建后，在检查点进程离线的情况下训练至第 32 批，再启动检查点进程完成最终归档，逐字段对照参考训练。

### 适用边界

前九个 GPU 教程限定单机、固定进程数、等长分区、完整模型副本和每批同步梯度。关闭同步的累积（`no_sync()`）、参数或优化器分片、独立进程组、进程私有状态和不可重放的外部环境都需要额外的状态所有权规则。当前协议不支持这些模式。手动 CUDA Graph 捕获不得跨越映射、恢复和发布。

同配置恢复要求相同的计算环境。更换编译模式、设备或精度可能改变舍入结果和后续采样。单卡测试不覆盖多卡 NCCL、跨机器通知或断电持久性。

[设计讨论与初期实验](https://github.com/array2d/kvtorch/issues/1)
