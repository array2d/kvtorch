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

## 模块

| 模块 | 职责 |
|---|---|
| `shared_space.py` | 连接 KVSpace、单写者文件锁 |
| `host_tensor_mapping.py` | 主机张量零拷贝映射、langtype 编码 |
| `device_tensor_mapping.py` | 显存句柄共享（storage=3，经 deepx-heap-cuda） |
| `published_record.py` | 预分配记录、原子 `published` 发布、已发布快照 |
| `training_state_binding.py` | 参数、梯度、优化器状态到路径的绑定 |

## 教程

- `tutorial/1-ddp-vit/`　四类进程独立 repo 的 DDP ViT 最小教程
