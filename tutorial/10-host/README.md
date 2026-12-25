# 用 KVSpace 管理一次完整的 CPU 训练更新

这个例子训练一个带 BatchNorm 和 Dropout 的小网络，用输入各维之和作为回归目标。它有两个可单独部署的仓库。`training` 负责初始化、产生样本、计算损失、更新并提交。`reader` 只读一次提交，查看配置或指定张量，不需要导入模型。两者只共享 KVSpace 的运行目录。

## 从第 3 步恢复

准备 Python 3.10–3.13、PyTorch 2.7.1、CMake 和 C 编译器。使用 macOS 或 Linux 本地文件系统，Linux 还需要 libatomic。假定 `kvtorch`、`kvspace` 和 `deepx-heap-cuda` 三个源码目录同级。这里用到后两者的 Python 绑定，CPU 运行无需编译 CUDA 库。若 KVSpace 缺少分配器头文件，先在 kvtorch 根目录执行 `bash ../kvspace/ci/deps.sh`。

```sh
make build test-host
export KVSPACE_LIBRARY="$PWD/../kvspace/build"
export PYTHONPATH="$PWD:$PWD/../kvspace/bindings/py:$PWD/../deepx-heap-cuda/bindings/py"
trainer="$PWD/tutorial/10-host/training"
reader="$PWD/tutorial/10-host/reader"
run=$(mktemp -d)/training

python3 "$trainer" "$run" init --steps 8 --trace
python3 "$trainer" "$run" train --until 3
python3 "$reader" "$run" saved.0
python3 "$trainer" "$run" train
python3 "$reader" "$run" optimizer.0.weight.exp_avg
python3 "$reader" "$run"
```

每条命令都是新进程。两个路径变量可分别指向独立仓库。第二次 `train` 只读取已提交的配置与状态，从第 4 步继续。最后一条命令列出字段、形状与类型。省略 `--trace` 仍能读取反向传播保存的张量。`init` 要求新的目录，已有运行目录直接执行 `train`。

## 一次提交包括什么

- `/configuration/` 存放批大小、总步数、种子、AdamW 的学习率、两个衰减系数、epsilon、权重衰减和追踪开关。`/model/` 存放输入维度、隐层大小和 Dropout 概率。模型代码和具体损失函数由训练仓库定义。
- `/training/published` 指定最近完成的步数。当前可读路径为 `/training/slot/@uint8:{published % 2}/`。第 0 步是初始状态，样本、损失和激活为占位值。
- `x`、`target`、`prediction`、`loss`、`saved.*`、`gradient.*` 对应本次前向和反向。`parameter.*`、`buffer.*`、`optimizer.*`、`rng` 对应这一步完成后的模型、优化器及用于下一步的随机数状态。查看预测时应注意，提交中的权重已经更新过。
- 开启追踪会追加 `op.{序号}.{算子名}`，保存 PyTorch eager 调度层可见的非空张量输出快照，跳过仅分配未初始化存储的操作。它不改变原算子的返回值，也无法看到内核内部的临时工作区。

## 键和值的类型

训练仓库和读者都使用严格路径。选择第 0 层的一阶矩时，读者把逻辑名 `optimizer.0.weight.exp_avg` 解析成 `optimizer/@uint32:0/weight/exp_avg`，只映射该字段和损失。以第 3 步为例，完整键为 `/training/slot/@uint8:1/optimizer/@uint32:0/weight/exp_avg`，值的 `attr.langtype` 为 `[16,4]float32`，值体为 256 个字节。

优化器配置是嵌套记录。`/configuration/optimizer/name` 存 UTF-8 文本，`/configuration/optimizer/betas/` 下用连续的 uint32 下标存两个 float64 标量。层、保存序号和算子序号也按 uint32 索引。可以单独列举或读取一个子树。

## 如何管理存储

初始化先试跑一步，按保存顺序、形状和类型预留两套固定字段。每次训练把上一槽中的参数、缓冲区和 AdamW 状态复制到下一槽，用 `load_state_dict(assign=True)` 和直接绑定的梯度及优化器张量原地计算。写者成功完成全部工作后才更新发布计数。失败的写入留在未发布槽，重启后从上一次提交覆盖它。

`kvtorch.activations.saved_tensors` 使用 `torch.autograd.graph.saved_tensors_hooks`。前向把每个需要保存的值复制到 `saved.N`，反向按名称取回。张量可包含转置视图，保存的是值，存储别名和原始步幅不保留。计算图必须在同一个写槽作用域内用完。读者切片仍会占用原槽，长期保留时先调用 `clone()`。

这个协议适合固定形状、固定执行路径的非空稠密张量。改变计算路径、设备或 PyTorch 版本可能改变保存顺序和算子序列，应重新初始化。该例只验证 CPU 单写者和进程中断恢复，双槽不会保存完整历史，也没有提供断电持久性。

## 本机结果

在 Apple Silicon、Python 3.12、PyTorch 2.7.1、单线程 CPU 上，默认模型预热 10 步，随后交替测量两种配置各 5 轮，每轮 30 步。下表为每轮平均耗时的中位数。字节数只计算单个训练槽中各字段的张量值，未计入另一个槽、键、属性和分配开销。

| 模式 | 单槽字段数 | 单槽张量字节 | 每步耗时 |
|---|---:|---:|---:|
| 默认 | 61 | 10,138 | 16.12 ms |
| 开启追踪 | 167 | 24,214 | 22.16 ms |

两种模式都存了 13 个反向所需张量，共 2,624 字节。追踪额外保存 106 个算子输出，增加 14,076 字节。建议在需要逐算子核对时开启。该小模型的耗时不能外推到大模型或 CUDA。

`make test-host` 对照原生 PyTorch 的每一步，检查绑定地址、反向读槽、布局不一致、旧视图阻止复用和崩溃恢复。测试刻意在第 4 步更新之后、发布之前改坏目标权重并退出。读者仍看到第 3 步，新进程续训到第 8 步后，全部 167 个字段与连续训练一致。
