# 跨 Pod 同步配置与 checkpoint 指令

一次下发配置，所有 Pod 在同一个优化器步保存。假设第 2 步已提交，第 4 步只有 Pod 0 报告成功。协调者仍把第 2 步作为恢复点。重启后，Pod 0 也要回到第 2 步。

```text
                  coordinator + TCPStore
                 配置、目标步、回执、提交确认
                   ↙                   ↘
     Pod 0       control               control       Pod 1
                   ↕                      ↕
             本地 KVSpace            本地 KVSpace
              ↙        ↘              ↙        ↘
         checkpoint   training ── DDP ── training   checkpoint
```

每个 Pod 有一个本地控制进程。`control` 把配置写入 `/configuration/`，把 checkpoint 目标步写入 `/control/requested`。同 Pod 的其他进程只需打开本地 KVSpace。控制通道只接受小型 JSON 记录，每条最多 16 KiB，拒绝 Tensor 和二进制载荷。模型、梯度和样本都不进入控制通道。

[training](training/) 独立管理 PyTorch DDP。它按种子、步数和全局 rank 生成本地样本，使用 NCCL 或 Gloo 同步梯度与损失指标。每步更新一次 AdamW。每个 Pod 只有本地 rank 0 发布完整副本，其他训练进程无需连接控制服务。配置在一次运行中保持不变。

## 先在一台机器验证

按 [CPU 构建步骤](../../docs/start.md#在-cpu-上验证恢复) 准备依赖。在 kvtorch 仓库根目录运行。

```sh
make build test-multinode
```

测试用 CPU/Gloo、回环网络、两个独立的本地目录、每个目录两个训练进程和一个协调者，分别执行连续训练、故障注入和恢复。第 2 步全局提交后，测试终止 Pod 1 的归档进程，再请求第 4 步。两个训练进程均到达第 4 步，归档进度为 `[4,2]`，全局进度仍为 2。重建控制服务和各 Pod 的运行目录，重放至第 6 步，逐字段核对模型、梯度与优化器状态。

## 部署到两个 Pod

每个 Pod 需要本地共享的运行目录和可保留的归档目录。同一 Pod 内分容器运行时，要共享同一个本地挂载和文件锁。各 Pod 的路径互相独立。协调者的 `latest.json` 和各 Pod 的 `archive/` 必须在重启后仍可用。不要将它们只放在会随 Pod 删除的临时卷中。

以下示例假设协调者与 Pod 0 同机。将 `10.0.0.10` 换成可达的内网地址。协调者使用 TCP 29510，训练组使用 Pod 0 的 29511。训练进程还需按所选后端配置双向网络连接。限可信网络，TCPStore 没有在本例中配置鉴权和加密。

各终端先从仓库根目录设置环境。实际端口和目录可按部署修改。

```sh
export KVSPACE_LIBRARY="$PWD/../kvspace/build"
export PYTHONPATH="$PWD:$PWD/../kvspace/bindings/py:$PWD/../deepx-heap-cuda/bindings/py"
export OMP_NUM_THREADS=1
t=tutorial/11-multinode
host=10.0.0.10
```

**协调者**只启动一份。使用 [config-nccl.json](config-nccl.json) 时，两个 Pod 各需 8 张可见 GPU，PyTorch 需支持 NCCL。按环境选择网卡和可见设备。要切换为每 Pod 一个 CPU 训练进程，将配置文件换成 [config.json](config.json)。

```sh
python3 "$t/coordinator" ./job-control --host "$host" --job trial --pods 2 \
  --config "$t/config-nccl.json" --targets 2 4 6
```

**Pod 0 和 Pod 1** 各执行一次，将第二台的 `pod` 改为 `1`。

```sh
pod=0
python3 "$t/launch.py" "./pod-$pod" --pod "$pod" --host "$host" --job trial \
  --ddp "$host:29511"
```

`workers_per_pod` 决定启动几个训练进程。全局 rank 为 `pod × workers_per_pod + local_rank`，本地 rank 绑定同编号可见 GPU。`batch` 为每个 rank 的样本数。两台机器各启动 8 个 rank 时，`4096 × 8 × 2 = 65536`。每台另有一个 control 和一个 checkpoint 进程。GPU 参数和优化器在训练进程中更新，本地发布会把张量复制到主机 KVSpace。

用 `--manual` 替换协调者的 `--targets 2 4 6` 可以交互下发指令。看到提示后输入下一个目标步，例如依次输入 2、4、6。每次输入都要求所有 Pod 训练到指定步并完成归档。示例为同步协议，训练在两个指令之间等待。TCPStore 等待上限为 120 秒，本地启动器默认总时限为 180 秒。

恢复时先停止旧进程，保留原有目录，给协调者命令加 `--resume`，各 Pod 重跑启动命令。协调者读取唯一的 `latest.json`，分发同一个恢复版本。各 Pod 校验本地归档的任务、配置、Pod 编号和步数。缺少对应归档时停止，避免混用各自最新版本。

## 双机 16 卡恢复验证

两台机器各 8 张 A800，PyTorch 2.7.0、CUDA 12.6 构建、NCCL 2.26.2，日志显示使用 IB。网络为 4096 维输入、三层宽度 4096 的 GELU 隐藏层和一个标量输出，共 50,348,033 个参数。运行 6 步，在第 2、4、6 步请求检查点。

1. 连续训练一组，保留两边的三份归档作为基线。
2. 在新目录中分开启动各角色，手动请求第 2 步。全局确认后，终止 Pod 1 的 checkpoint 进程，再请求第 4 步。两边训练都到达 4，归档进度分别为 4 和 2，全局清单保持在 2。使用默认启动器时，一个子进程退出会触发整组清理，因此该故障实验需要单独管理各角色。
3. 保留全局清单与本地归档，重启后全部 16 个 rank 从第 2 步恢复。第 2、4、6 步每份归档的 52 个训练状态字段与对应基线逐字节相同，两台机器的字段校验值也相同。

首次恢复时，第 6 步最大绝对差约为 `7.15e-7`。DDP 可能在首轮反向传播后重新分组梯度。现在恢复时对这个无状态 MLP 做一次零输入前向和反向，清空梯度后才重放真实批次。预热不更新参数、优化器或进度。上述逐字节结果限于本次环境和模型。含 BatchNorm、Dropout 或其他副作用的模型还需保护缓冲区和随机数状态。

本实验验证进程退出后的恢复。临时盘可以放构建和运行数据。若 Pod 重建可能丢失临时盘，需另行持久化各 Pod 的归档与协调者的清单。

## 发布与故障边界

| 阶段 | 谁写入什么 |
|---|---|
| 配置 | [coordinator](coordinator/) 在任务名下写 `config`，包含本次启动 ID、固定成员数和恢复版本。每个 [control](control/) 把层级配置展开到本地 KVSpace。例如 `/configuration/optimizer/betas/@uint32:0` 保存 float64。 |
| 请求 | 协调者按启动 ID 和递增序号写入 `request`，指定目标步与归档名。各 Pod 在目标步暂停更新。 |
| 本地完成 | [checkpoint](checkpoint/) 只读目标步的完整发布，写入本地独立 KVSpace 并关闭，更新 `/control/saved`。控制进程随后提交带 Pod 编号的回执。 |
| 全局提交 | 收齐每个成员相同版本的回执后，协调者原子替换 `latest.json`，再写 `committed`。各 Pod 更新 `/control/committed` 并回执，协调者才下发下一条指令。 |

相同回执可重复提交，冲突回执会报错。协调者若在替换清单后、广播前退出，恢复仍按新清单执行。未提交的归档使用独立名称，恢复时跳过。原子替换覆盖进程退出场景，未保证掉电持久性。当前没有协调者自动切换、弹性成员变更、跨节点归档复制或旧版本自动清理。

四个角色目录均可独立部署，不导入兄弟仓库。`launch.py` 只负责启动与退出管理，可通过 `--control`、`--training`、`--checkpoint` 指向单独部署的目录。训练与归档属于原有四组分工，控制协调属于 State。

[控制库选择与边界](../../docs/control.md)
