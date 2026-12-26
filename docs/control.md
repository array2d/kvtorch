<a id="what-crosses-the-network"></a>

# 4. Distributed commit protocol

KVSpace allocates and addresses local shared memory. A request to save step 400 needs a shared decision and a receipt from every pod. It needs no remote access to tensor storage. Training processes manage gradient and metric collectives with PyTorch DDP or [FSDP2](fsdp.md).

## Message ownership

**Table 6.** Control records in protocol order, followed by the data that stays local or travels through training collectives.

| Record | Writer | Readers and scope |
|---|---|---|
| Job configuration, membership and restore version | Coordinator | Every pod materializes a local copy |
| Sequence, target step and snapshot name | Coordinator | All pods archive the same optimizer boundary |
| Saved receipt | Pod controller | Coordinator validates each member |
| Committed snapshot | Coordinator | All pods recover from the same manifest |
| Samples, model, gradients, optimizer and GPU handles | Local components | Local KVSpace and training replicas |

A boolean flag can arrive at different steps and cannot distinguish two consecutive requests. Each command has a job, session, sequence and target. Track training publication, local archive completion and global commitment separately. Only the global commit selects a cluster restart point.

## Pausing at one optimizer step

In tutorials 1–9, 11–13 and 15–17 the coordinator chooses the next optimizer step in advance. The local controller installs `/control/requested` and clears the boolean `/control/checkpointing` under one lock. At the boundary, publication sets the boolean to true. Training reads this single flag before each next step and enters a watch only when paused. For tutorials 1–9, the published microbatch number must reach the target times the accumulation count. The split worker in tutorials 11–13 and 15–17 checks the exact optimizer step for every local rank. The controller releases training only after the global commit and the next command.

For example, pod A may reach step 100 while pod B is finishing that update. A cannot start step 101 until both pods have acknowledged step 100. Network latency changes the duration of the pause. A request to stop at an arbitrary instant would require choosing a future common boundary first.

## Commit condition

For a fixed set of pods `P`, let `R(s)` be the set whose controllers have acknowledged the requested snapshot `s` for this job and session. A checkpoint is eligible when `R(s) = P`. A repeated receipt for one pod adds no member. Two requests for the same step can name different snapshots, so counting receipts by step alone would accept an invalid combination.

The [coordinator](../tutorial/5-dpo/coordinator/__main__.py) replaces the manifest after collecting those receipts. That replacement decides which snapshot a restarted coordinator announces. If a notification is lost, the surviving manifest still records the decision. If an archive disappears after acknowledgment, the protocol cannot reconstruct its tensors.

## Choosing a coordination service

**Table 7.** Coordination services by name. The prototype uses PyTorch TCPStore.

| Service | Fit |
|---|---|
| [etcd](https://etcd.io/docs/v3.6/learning/api/) | Consider for replicated control. Transactions support revision checks, watches signal changes and leases track liveness. Reread authoritative state after disconnection or history compaction. |
| [Kubernetes ConfigMap](https://kubernetes.io/docs/concepts/configuration/configmap/) | Useful for startup configuration. Mounted updates propagate asynchronously and provide no archive receipts. |
| [PyTorch TCPStore](https://docs.pytorch.org/docs/2.7/distributed.html#torch.distributed.TCPStore) | Used here. PyTorch provides a standalone store with waits and conditional writes. Controllers stay outside the training group. A separate manifest survives loss of the in-memory service. |
| [Redis Pub/Sub](https://redis.io/docs/latest/develop/pubsub/) | Useful for wakeups. At-most-once delivery can lose messages during disconnection. Keep commands and receipts available for rereading. |

[The DPO controller](../tutorial/5-dpo/control/__main__.py) accepts string keys, finite numbers, booleans, strings and nonempty lists or maps. Each record is limited to 16 KiB. The service has no way to dereference local offsets. This prototype distributes startup settings and checkpoint requests. Dynamic reconfiguration would need a version and effective step recorded in the archive.

---

[3. Tensor lifetime and publication](state.md) · [5. Implementation and recovery](multinode.md)
