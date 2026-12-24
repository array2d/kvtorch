# kvtorch

把 PyTorch 的训练状态放进 KVSpace，并按单一职能把训练系统拆成相互独立、可独立重启的程序。

`kvtorch` 本身尽可能小，只解决四件事：TENSOR 映射、状态绑定、显存共享、完整发布与恢复。
训练循环、数据加载、强化学习、检查点策略全部留给各自独立的仓库。

## 设计原则

**数据拥有独立于程序的生命周期，程序按单一职能对数据进行计算和变换。**

传统训练框架以训练进程为中心；kvtorch 把训练系统组织成一组围绕 KVSpace 协作的独立程序：

```text
                  KVSpace
                     │
       ┌─────────┬───┴─────┬──────────────┐
       │         │         │              │
  dataloader  training  reinforcement  checkpoint
       │        │        learning          │
    独立repo   独立repo    独立repo       独立repo
    独立进程   独立进程    独立进程        独立进程
```

五条高级规则：

1. 一个逻辑对象只有一个写入所有者，其他进程只读取和引用。
2. 跨进程共享的关键状态全部进入 KVSpace；进程私有内存只保存可重新构建的工作状态。
3. 各 repo 之间没有源码依赖，只通过 KVTree 路径、数据类型、读写规则和发布顺序建立契约。
4. 每个进程独立启动、退出、恢复；分布式训练组整体作为一个恢复单元。
5. 进程数量由资源需求决定，四类职能可以分别拥有任意数量进程，也允许某类缺席。

## 0-copy 原则

KVSpace 是 malloc 库，读写必须 **0-copy**：数据只有一份，XValue 的 body 就是张量的字节，
映射出来的张量视图直接指向共享内存。

- 写：`allocate_tensor(space, path, shape, dtype)` 用 `kvspaceRealloc` 拿到 body 偏移，只写值头和
  langtype，返回直接映射到共享内存的张量视图；写入内容时用 `view.copy_(value)`，不经过中间字节缓冲。
- 读：`borrowed_tensor(space, path)` 返回借用视图，不拷贝。只在明确需要跨空间复制时
  （例如 checkpoint 归档）才复制到目标。
- 禁止：`space.set(b"\x00" * nbytes, ...)` 这类先构造整块字节的写法，以及读取路径上的无谓 `.clone()`。

## 长生命周期原则

KVSpace 只保存生命周期较长的状态：**权重、梯度、优化器参数**，以及少量进度标量。
激活值、每个微批次的输入图像、动作、奖励不按历史保存。逐批数据进入固定容量的
ring buffer，生产者写槽位 `number % capacity`，消费者读同一槽位，容量满时生产者等待消费者释放。

## watch 机制

等待某个 key 的 body 达到目标状态：达到就立即返回，否则保持等待，不做固定间隔轮询。

- `watch_reach(directory, path, target)`：watch 一个 `uint64` 标量 body（如 `/training/published`、
  `/dataloader/written`、`/dataloader/consumed`），体值 `>= target` 时立即返回该值。
- 实现：先在 `connect` 的锁内解析地址并原子读一次；未达标则释放锁后对 body 地址做
  `FUTEX_WAIT`（带 100 ms 超时兜底），写者 `store_counter` 提交后用 `FUTEX_WAKE` 唤醒。
- 约束：body 必须是 8 字节对齐的 `uint64` 标量；等待期间不持有 `access` 锁，写者才能推进。
- 典型用法：`watch_reach(directory, "/training/published", number)` 等训练发布，
  `watch_reach(directory, "/dataloader/consumed", number - capacity)` 等 ring buffer 腾出槽位。

## 模块

| 模块 | 职责 |
|---|---|
| `shared_space.py` | 连接 KVSpace、单写者文件锁 |
| `host_tensor_mapping.py` | 主机张量 0-copy 映射、0-copy 分配、langtype 编码 |
| `device_tensor_mapping.py` | 显存句柄共享（storage=3，经 deepx-heap-cuda） |
| `published_record.py` | 固定路径的单份长生命周期状态、原子 `published` 发布 |
| `shared_ring_buffer.py` | 固定容量 ring buffer，逐批短生命周期数据的轮转读写 |
| `shared_watch.py` | watch body 达到目标状态（futex 等待、写者唤醒） |
| `training_state_binding.py` | 参数、梯度、优化器状态到固定路径的绑定 |

## 教程

- `tutorial/1-ddp-vit/`　四类进程独立 repo 的 DDP ViT 最小教程
