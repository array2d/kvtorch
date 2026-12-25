# 多机训练只同步哪些键

**KVSpace 管本地数据，跨机控制只同步需要全局一致的决策。** 例如一次训练任务下发优化器参数，或要求所有 Pod 在第 400 步保存。训练进程自己决定如何通过 DDP、FSDP 或其他方式同步张量。[第 11 个教程](../tutorial/11-multinode/)覆盖 CPU/Gloo 和双机 16 卡 NCCL DDP。

| 内容 | 写入方 | 生效范围 |
|---|---|---|
| 任务配置、成员列表或数量、恢复版本 | 协调者 | 所有 Pod，启动时落入各自的 KVSpace |
| 检查点序号、目标步、归档名 | 协调者 | 全员到达同一训练边界 |
| 归档完成回执 | 每个 Pod 的控制进程 | 协调者按成员逐一核对 |
| 全局提交版本 | 协调者 | 所有 Pod 下一次恢复的依据 |
| 输入、模型、梯度、优化器张量和显存句柄 | 对应的本地组件 | 留在本地 KVSpace。训练需要的集合通信由训练框架负责 |

同一条通知到达不同 Pod 的时间不同。只发一个布尔开关可能让各 Pod 保存不同的步数，也无法分辨两次连续请求。每次指令应包含任务、启动 ID、序号和目标步。进度分为训练已发布、本地已归档、全局已提交三个值。只有最后一个值能决定整组恢复位置。

## 同步库选型

| 可选方案 | 适用边界 |
|---|---|
| [PyTorch TCPStore](https://docs.pytorch.org/docs/2.7/distributed.html#torch.distributed.TCPStore) | 本次实现。现有 PyTorch 已提供独立的键值服务、等待和条件写入。控制进程无需加入训练进程组。单个服务退出后内存记录丢失，因此恢复依据单独保存。 |
| [etcd](https://etcd.io/docs/v3.6/learning/api/) | 需要多副本控制服务时优先评估。事务可按版本比较并写入，Watch 可通知变更，租约可表示存活。断线或历史被压缩后需要重新读取权威状态。 |
| [Kubernetes ConfigMap](https://kubernetes.io/docs/concepts/configuration/configmap/) | 适合启动参数。挂载文件的更新有传播延迟，单靠文件更新无法确认各 Pod 已保存。 |
| [Redis Pub/Sub](https://redis.io/docs/latest/develop/pubsub/) | 可用于唤醒订阅方。消息最多投递一次，断线期间可能丢失，仍需可重新读取的指令和回执。 |

控制记录由 [kvtorch/control.py](../kvtorch/control.py) 编解码。当前接口只允许字符串键、有限数值、布尔、字符串和非空列表或字典。远端不解析本地内存偏移。训练配置若需要动态变更，应在指令中另带配置版本和生效步，并把该版本写入检查点。原型只分发启动配置和 checkpoint 指令。

[返回首页](../README.md)
