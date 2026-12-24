# 1-ddp-vit：四类进程独立 repo

这一教程演示 kvtorch 的第一设计原则：训练系统是一组围绕 KVSpace 协作的独立程序，
按单一职能划分，彼此没有源码依赖。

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

| 职能 | 写入权 | 读取 |
|---|---|---|
| dataloader | `/dataloader/**` | `/configuration/**` |
| training | `/training/**` | `/dataloader/**`、`/reinforcement_learning/**`、`/configuration/**` |
| reinforcement_learning | `/reinforcement_learning/**` | `/dataloader/**`、`/training/**` |
| checkpoint | `/checkpoint/**` | `/training/**`、`/configuration/**` |

## 五条高级规则

1. 一个逻辑对象只有一个写入所有者，其他进程只读取和引用。
2. 跨进程共享的关键状态全部进入 KVSpace；进程私有内存只保存可重新构建的工作状态。
3. 各 repo 之间没有源码依赖，只通过 KVTree 路径、数据类型、读写规则和发布顺序建立契约。
4. 每个进程独立启动、退出、恢复；分布式训练组整体作为一个恢复单元。
5. 进程数量由资源需求决定，四类职能可以分别拥有任意数量进程，也允许某类缺席。

程序可以消亡，状态可以继续存在。

## 目录

- `initializer/`　写入 `/configuration` 与各角色初始记录，一次性运行
- `dataloader/`　生产 `/dataloader/{number}`
- `training/`　DDP 训练，消费 `/dataloader` 与 `/reinforcement_learning`，提交 `/training/{number}`
- `reinforcement_learning/`　采样 `/reinforcement_learning/{number}`
- `checkpoint/`　把已提交训练记录复制到 `checkpoint/space`

每个角色目录可以单独复制出去成为独立仓库，只依赖 `kvtorch` 与 KVSpace 路径契约。

## 运行

```sh
export KVSPACE_LIBRARY=$PWD/../../../kvspace/build
export PYTHONPATH=$PWD:$PWD/../../../kvspace/bindings/py
run=/tmp/kvtest_run
python3 -m tutorial.1-ddp-vit.initializer "$run" 2
python3 -m tutorial.1-ddp-vit.dataloader "$run" &
python3 -m tutorial.1-ddp-vit.reinforcement_learning "$run" &
python3 -m tutorial.1-ddp-vit.checkpoint "$run" &
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 -m tutorial.1-ddp-vit.training "$run" nccl
wait
```

模型类别为 ViT：`vision_transformer/model.py` 实现 patch 卷积、位置参数、TransformerEncoder 和分类头。
新增 `/control/paused` 控制键：training 进程在每个微批次开始前读取它，非零时暂停等待，
供检查点等其它事务协调冲突；初始值为 0。

## watch 等待

角色之间的进度等待统一用 `watch_reach(directory, path, target)`：body 为 `uint64` 标量，
达到 `target` 立即退出 watch 进入下一步，否则 futex 等待。训练等 `/training/published`、
`/dataloader/written`，dataloader 与 reinforcement_learning 等 `/dataloader/consumed` 腾出槽位。
