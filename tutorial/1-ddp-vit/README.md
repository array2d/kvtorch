# 四类独立进程训练视觉 Transformer

本教程角色为 `dataloader`、`reinforcement_learning`、`training`、`checkpoint`，另有 `holder` 初始化并常驻持有显存。各角色分别从同一运行目录的 KVTree 读取配置。

图中箭头表示运行时通过 KVSpace 传递的数据或等待的发布计数。各角色源码相互独立。

![数据流](dependencies.svg)

## 启动

先构建 KVSpace 和 deepx-heap-cuda。命令从 kvtorch 根目录执行。各角色可分别部署，启动时把对应目录换成独立仓库的绝对路径即可。下例用 Gloo 让两个训练进程共享一张显卡。两张显卡时去掉初始化参数 `--shared-device`，各成员按本地编号绑定设备，使用 NVIDIA 集合通信库（NCCL）。编译和混合精度可在初始化时分别添加 `--compiled` 和 `--mixed-precision`。

```sh
roles="$PWD/tutorial/1-ddp-vit"
export KVSPACE_LIBRARY="$PWD/../kvspace/build"
export PYTHONPATH="$PWD:$PWD/../kvspace/bindings/py:$PWD/../deepx-heap-cuda/bindings/py"
export LD_LIBRARY_PATH="$PWD/../deepx-heap-cuda/build:${LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
run=$(mktemp -d)/training
python3 "$roles/holder" "$run" --processes 2 --shared-device &
owner=$!
```

holder 进程先初始化 KVTree，再常驻持有 `/device` 显存。看到 `device storage ready` 后启动业务角色。各进程需要相同的运行目录、环境变量和第 0 张可见显卡。跨容器运行还须共享锁文件，使用相同用户和网络命名空间。

```sh
python3 "$roles/dataloader" "$run" &
loader=$!
python3 "$roles/reinforcement_learning" "$run" &
sampler=$!
python3 "$roles/checkpoint" "$run" --interval 8 &
archive=$!
python3 -m torch.distributed.run --standalone --nproc-per-node=2 "$roles/training" "$run"
wait "$loader" "$sampler" "$archive"
```

检查点进程可以晚启动或单独重启。它使用自己的 CUDA 流，将同一次发布的只读映射复制到归档空间，传输完成后再更新归档计数。默认间隔为 8 个微批次。设为 1 时，每次有新提交就选择最新一批。复制慢时可以跳过中间批次。看到最后一条 `checkpoint=... consumed=32` 后才可安全释放本例的显存。

```sh
kill "$owner"
wait "$owner"
```

## 恢复

保留运行目录，显存仍可用时跳过初始化，重新执行退出角色的命令。

- 数据加载从 `/dataloader/written` 之后继续，按周期种子恢复打乱顺序。
- 强化学习从 `/reinforcement_learning/written` 之后继续，读取对应输入和已提交权重。
- 任一训练成员退出时整组重启。训练组依据 `/training/published` 恢复主机进度、显存中的模型和累积梯度。
- 检查点从归档当前槽的 `consumed` 起计算下一次归档时机。中途退出时未发布的归档槽会由下一次完整复制覆盖。

显存持有进程退出后，已经打开的映射仍可读取，新打开旧句柄会失败。若最近归档的 `consumed` 等于运行空间的 `/training/published`，可在原目录重新启动持有进程，训练主进程会在批次边界重新绑定。

### 从较早的归档重建

若物理显存丢失且归档落后，原目录会拒绝使用过期权重。停止原任务，在新目录按最后完成的归档重建。进程数和执行方式取自归档，两个输入环从 `consumed + 1` 重新生产。

```sh
old="$run"
restored=$(mktemp -d)/training
run="$restored"
python3 "$roles/holder" "$run" --resume-from "$old/checkpoint" &
owner=$!
```

待显存就绪后，按启动部分重新运行四个业务角色。已经完成全部批次的归档不会重复训练。
