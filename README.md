# kvtorch

kvtorch 把 PyTorch 的训练状态存入 [KVSpace](https://github.com/array2d/kvspace)。数据加载、强化学习采样、训练组、检查点各自启动，只通过 KVTree 交接数据。每个角色可以独立退出和重启。训练组内部使用 PyTorch 分布式数据并行（DistributedDataParallel，简称 DDP），其中一个成员退出时整组重启。

## 张量生命周期的至高规则

**发布决定哪一份数据可读，最后一个读者决定哪一块存储可以复用。** 进程退出、连接关闭、前向计算结束，都不能单独证明一块存储已经可以回收。

1. **路径确定含义。** 初始化一次确定每个持久字段的路径、形状和元素类型。XValue 的 `body` 直接存二进制数据，`attr.langtype` 描述类型。训练期间禁止对槽位扩容、删除或重新分配。
2. **一个角色独占一条写入路径。** 生产者持有写锁，只写当前不可读的槽位。所有字段、设备传输都完成后，才原子递增发布计数。进程在计数更新前死亡时，读者沿用上一次发布。
3. **一次读取绑定一次发布。** 在连接锁内确定槽位并取得共享锁。张量、切片和反向传播保存的引用共同持有映射，可以跨出 `connect`。计算、设备传输和归档复制在连接锁外执行。
4. **读取不能改写发布值。** 主机每次读取使用独立的写时复制映射。原地修改只改变本次读取的私有页，其他读者的自动微分输入保持不变。同一次读取内的切片遵循 PyTorch 的别名规则。显存读者通过 CUDA 驱动获得只读映射。
5. **回收必须同时满足逻辑消费和物理释放。** 旧槽退出可读范围，且最后一个映射引用消失后，写者才可复用。跨进程由文件锁等待，进程死亡由内核释放。同进程仍持有目标槽或嵌套连接同一空间时直接报错。长期保留数据请先 `clone()`。
6. **可读区间由所有者定义。** 状态只读 `published % 2`。输入环只读 `training/published < n <= written`，容量只取自配置。训练发布一次，同时确认两个输入环的消费位置。
7. **一次发布包含恢复下一批所需的全部状态。** 参数、模型缓冲区、梯度及其存在性、优化器状态、损失缩放、训练进度一起提交。`live_training_fields` 借用训练进程的当前值，提交返回前禁止更新或清空它们。恢复先清空旧梯度，只有未完成的累积窗口才恢复梯度。
8. **训练组共同进入下一批。** 每个微批次都同步梯度，只有编号为 0 的成员发布。总批数必须是累积窗口长度的整数倍。暂停由编号为 0 的成员在批次边界统一裁决，其他成员只等 `admitted`。已放行的批次在重启后仍可完成。
9. **模型身份独立于执行方式。** 在原始模型上恢复，再按配置调用原地 `model.compile()`，最后包装 DDP。参数名取自原始模型。共享内存访问、等待、集合通信调度、优化器更新和提交都留在编译区域外。
10. **重放条件随训练固定。** 进程数、分区、设备模式、编译和精度配置随归档恢复。数据按周期、采样按批号、训练按批号和进程编号派生随机种子。混合精度溢出时推进消费位置并调整损失缩放，更新步数只统计 AdamW 实际执行的更新。
11. **通知只负责唤醒。** 读者订阅 Linux inotify 后复查对齐的 `uint64` 计数器。写者在打开 `publication` 文件期间原子发布。正常关闭或进程被强杀都触发关闭事件，读者醒来后重新判断计数。
12. **显存按注册范围管理。** KVSpace 的显存持有进程为注册张量分配物理显存，PyTorch 只持有映射视图。未注册的参数副本、激活、临时张量、通信缓冲区继续由 PyTorch 管理。
13. **写入下一槽，发布一次。** 权重和 AdamW 两个矩按实际更新步数换槽，梯度按微批次换槽。优化器从当前槽读取，直接把计算结果写入下一槽。主机状态完整写入后才推进 `/training/published`，所有读者据此选择显存槽。
14. **参数身份保持不变。** 完成反向传播后切换参数存储并递增张量版本。保留原参数对象和梯度累加器，维持 DDP 的同步钩子。
15. **逻辑状态独立于设备句柄。** 业务进程退出时只释放自己的映射。显存持有进程重启时，从主机已提交状态恢复并成组替换句柄。训练在下一个批次边界重新绑定，老读者可以用完已经取得的映射。

## KVTree

运行目录下的 `space` 是共享训练空间。下图列出 [视觉 Transformer 教程](tutorial/1-ddp-vit/) 的完整路径。`{name}` 是 PyTorch 参数全名，例如 `heads.head.weight`，点号属于键名。`{slot}` 是从 0 开始的槽号。仅启用 `--device-mapping` 时创建 `/device/` 分支。每次改动路径或含义都要同步更新本节，`make test` 会逐项比对两棵实际创建的树。

```text
/
├── configuration/
│   ├── accumulation
│   ├── batches_per_epoch
│   ├── compiled
│   ├── device_mapping
│   ├── epochs
│   ├── learning_rate
│   ├── local_batch
│   ├── mixed_precision
│   ├── processes
│   ├── ring_capacity
│   ├── seed
│   └── shared_device
├── control/
│   ├── admitted
│   └── paused
├── device/
│   ├── gradient/
│   │   └── slot/
│   │       └── {slot}/
│   │           └── gradient.{name}
│   ├── model/
│   │   └── slot/
│   │       └── {slot}/
│   │           ├── optimizer.{name}.exp_avg
│   │           ├── optimizer.{name}.exp_avg_sq
│   │           └── parameter.{name}
│   └── ready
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
            ├── scaler.{field}
            └── step
```

### 写入权与恢复

- **初始化**固定 `/model` 和 `/configuration`。学习率及 AdamW 的 `learning_rate.0` 为 `float64`，维度、周期、种子为 `int64`，编译、显存注册、混合精度和共享设备开关为 `bool`。
- **数据加载**独占 `/dataloader`，第 n 批写入 `n % ring_capacity`。默认容量为 4，最多领先训练 4 批。
- **强化学习采样**独占 `/reinforcement_learning`。第 n 批使用对应输入和第 n−1 批提交的权重，保存动作、逐样本奖励、行为策略对数概率和策略更新步数。
- **训练组**独占 `/training` 和 `/control/admitted`。控制方用 `store_counter` 将 `/control/paused` 写为 1 暂停，写为 0 恢复。混合精度启用时，`scaler.{field}` 包含 `_growth_tracker`、`backoff_factor`、`growth_factor`、`growth_interval`、`scale`。有缓冲区或采用最大二阶矩的模型会另有 `buffer.{name}` 或 `optimizer.{name}.max_exp_avg_sq`，本教程默认模型没有这些字段。
- **检查点**独占 `checkpoint/space`，只保留 `/configuration/`、`/model/`、`/training/` 三个分支。它可以跳过中间批次。归档的 `published` 是本地提交次数，当前槽的 `consumed` 才是训练批号。

例如，第 5 批提交后，槽 1 保存了两次更新和下一次更新的第一份梯度。第 6 批写槽 0 时进程死亡，重启从槽 1 接着累积。第 6 批已经发布时，重启加载槽 0，从第 7 批开始。只剩检查点时，用归档的 `consumed` 重建运行空间，两个输入环都从下一批重新生产。详见[启动和恢复命令](tutorial/1-ddp-vit/README.md)。

### 注册显存

`--device-mapping` 将训练组第 0 个成员的参数、梯度、AdamW 一阶矩和二阶矩注册到 KVSpace。其他成员各自保留普通 PyTorch 副本，每次反向传播同步梯度。采样进程直接读取第 0 个成员的已提交权重。显存持有进程、训练主进程和采样进程须使用同一物理显卡、用户及网络命名空间。

运行目录中的 `/device/` 由 `python3 -m kvtorch.device_tensor_mapping` 独占管理。它使用 [deepx-heap-cuda](https://github.com/array2d/deepx-heap-cuda) 分配四块显存，权重与优化器两个槽、梯度两个槽。每个槽内按 256 字节对齐排列各张量。每个注册路径的 XValue 都使用 `storage=3`，值体为带偏移和长度的 96 字节句柄，属性 1 为 `[96]uint8`，属性 3 记录形状和元素类型。`ready` 表示整组句柄已写完，实际可用性由打开句柄的结果确定。

例如第 5 批已提交、实际更新两次，主机当前槽是 1，显存中权重和两个矩在槽 0，梯度在槽 1。第 6 批直接向梯度槽 0 和模型槽 1 计算。若更新中途被强杀，当前槽仍保留第 5 批的状态。若梯度溢出跳过更新，模型仍选槽 0。

读取单个注册张量可用下列接口。

```python
from kvtorch.device_tensor_mapping import open_tensor

weight = open_tensor(directory, "parameter.heads.head.weight")
gradient = open_tensor(directory, "gradient.heads.head.weight")
```

每次打开独立选择当前提交。需要同一批的多个张量时，在同一个 `connect` 内调用 `read_device_state(space, "model")` 和 `read_device_state(space, "gradient")`。读者禁止原地写入，写入只读映射会触发 CUDA 访问错误。用完后释放所有引用，长时间持有切片会阻塞该槽的下一次复用。

**零复制范围是注册张量的显存发布和读取。** 训练计算直接落到注册显存，读取方直接映射相同的物理页。每批仍回写主机恢复状态，持有进程启动时从主机恢复当前槽。输入传输、采样结果回传和分布式通信仍有数据移动。当前注册优化器限定本教程的稠密、单参数组 AdamW，所有参数每批都参与计算。

## 构建与验证

使用 Linux 本机文件系统，需支持稀疏文件、共享映射、文件锁及 inotify。准备 C 编译器、CMake、libatomic、Python 3.10、支持 CUDA 的 PyTorch 和 torchvision。117 使用 PyTorch 2.7.1、torchvision 0.22.1 和单张 RTX 2060。

```sh
git clone --branch v0.3.41 --depth 1 https://github.com/array2d/kvspace.git ../kvspace
bash ../kvspace/ci/deps.sh
make build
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

可选的注册显存测试还需要 CUDA 开发工具及驱动库。

```sh
git clone https://github.com/array2d/deepx-heap-cuda.git ../deepx-heap-cuda
make device
CUDA_VISIBLE_DEVICES=0 make test BACKEND=gloo PROCESSES=2 DEVICE_MAPPING=1
CUDA_VISIBLE_DEVICES=0 make test BACKEND=gloo PROCESSES=2 DEVICE_MAPPING=1 COMPILED=1 MIXED_PRECISION=1
```

测试校验运行和归档两棵树、别名隔离、槽位复用、发布时死亡、组内暂停、优化器恢复、梯度溢出及整批梯度。第 6 批写入中途和第 8 批发布后分别强杀训练主进程。第 5 批还会终止其余三个角色，单独从归档重建新目录。两条恢复路径都与同配置参考训练逐字节比对主机双槽，逐张量比对最终归档。注册模式还在 AdamW 更新第一个参数后强杀主进程，核对显存与主机的已提交值，并在参考训练第 5 批后单独重启显存持有进程，逐批核对各成员权重。

### 适用边界

教程限定单机、固定进程数、等长分区、完整模型副本和每批同步梯度。关闭同步的累积（`no_sync()`）、参数或优化器分片、独立进程组、进程私有状态和不可重放的外部环境都需要额外的状态所有权规则。当前协议不支持这些模式。手动 CUDA Graph 捕获不得跨越映射、恢复和发布。

同配置恢复要求相同的计算环境。更换编译模式、设备或精度可能改变舍入结果和后续采样。117 的单卡测试不覆盖多卡 NCCL、跨机器通知或断电持久性。

[设计讨论与初期实验](https://github.com/array2d/kvtorch/issues/1)
