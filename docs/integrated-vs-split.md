<a id="integrated-or-split-training"></a>

# 10. Discussion and conclusion

The experiments separate three claims. A reader can reuse a local allocation while its owner retains it. A producer can change independently when its replacement preserves sample and model identity. A group of trainers can recover together if all archives named by the manifest survive. The evidence for each claim depends on which process owns the allocation and which failure the experiment injects.

**Start with [integrated training](../tutorial/14-integrated/) when one team changes the model, inputs and loss together. Choose [split training](../tutorial/15-split/) when another team needs to ship a loader, inspect exactly what a rank consumed or own checkpoint acceptance independently.** Both run across pods. GPU count alone is a poor reason to switch.

Consider a loss spike after a data release. In the integrated version, reproduce the trainer's window selection from its config and the original book. In the split version, open the loader's published table and inspect the actual token bytes for the affected rank before rerunning any GPU work. That difference matters more to an on-call engineer than the small throughput gap measured here.

## What moves out of the trainer?

![Input selection and snapshot acceptance move from trainers into two separate roles.](figures/integrated-vs-split.svg)

**Figure 6.** Process ownership in tutorials 14 and 15. In 14 local rank zero writes the snapshot. In 15 the checkpoint worker writes it from mapped storage. A coordinator makes the global decision in both layouts.

Both variants use a launcher, a local controller and one coordinator for the job. The trainers own NCCL, gradient synchronization and the optimizer. The historical performance measurements used trainer-side copying in both layouts. KVSpace lets local processes address the same typed data by key. A split trainer reads mapped CPU bytes directly for its host-to-device transfer. The control channel carries configuration, targets and receipts. See the [key trees for 14](../tutorial/14-integrated/#kvspace-keys) and [15](../tutorial/15-split/#kvspace-keys).

## Choose by workflow

**Table 16.** Operational differences by decision, in alphabetical order.

| Decision | Integrated | Split |
| --- | --- | --- |
| Access and retention | Fewer intermediate artifacts persist. Retain the original dataset and config for replay. | Mapped input tables expose actual training examples to authorized local readers. Restrict mount access and expire tables with their attempt. |
| Debugging | Follow one call stack from corpus to loss. Capture intermediate inputs explicitly if you need them after exit. | Inspect persisted rank tables and pending snapshots after the producing process exits. Correlate several logs by job, session, pod, rank and target. |
| Deployment and rollback | A single trainer revision owns data preparation and snapshot acceptance. Roll them back together. | Use `--dataloader` or `--checkpoint` to select an independent checkout. Pin compatible revisions on every pod and restart the job to change them. |
| Development | Change tokenization, model and loss together in one trainer checkout. Useful when shapes change daily. | Give input and state teams separate releases. Agree on key types, shapes, ordering and publication before rollout. |
| Monitoring | Track the training loop and the last published rank sample, loss and step. Add trainer instrumentation for finer detail. | Also measure time to input readiness, bytes staged and delay from local publication to acceptance. A successful loader exit is expected. |
| Operations and recovery | Local rank zero owns both snapshot creation and acceptance. Check its logs and available disk first. | Inspect the pending directory, rank receipts and checkpoint logs independently. The launcher still stops its children on a role failure. Independent deployment does not provide automatic failover. |
| Performance tuning | Use this as a baseline for compile behavior, NCCL and optimizer changes. | Compare setup, steady state and checkpoint time separately. A faster loader can improve job duration without changing training MFU. |
| Running one experiment | Fewer processes and readiness conditions suit a one-off optimizer ablation or a short smoke test. | Hold the engine fixed while comparing two data pipelines. Record the loader revision alongside the training revision. |
| Scaling a sweep | Duplicate per-rank preparation is cheap for a small book. Keep a fresh directory for every trial. | A loader prepares all local ranks once per job. Budget CPU, local storage and startup time per concurrent trial. Cross-job input reuse needs a separate immutable dataset identity and lifetime policy. |
| Scaling GPUs and pods | Every rank reads the book. Watch redundant decoding and simultaneous filesystem reads as ranks increase. | One reader per pod reduces repeated source reads. One serial producer can become the slowest part of startup. KVSpace stays local as pods increase. |
| Scaling model size | DDP needs a full model and optimizer replica on each GPU. | The same limit applies. For a model that exceeds one GPU, evaluate [FSDP2](fsdp.md) separately from process boundaries. |
| Unit and integration tests | Run window selection and model code in one debugger. Keep a small reference implementation for comparisons. | Test a loader against a reader without launching a GPU trainer. Add a compatibility test for each producer and consumer pair. |

## Budget for experiment scale

For `R` local ranks, `S` steps, `A` accumulation, `B` sequences per rank and `T` bytes per sequence, the split loader stores `R × S × A × B × (T + 1 + 8)` bytes per pod before metadata. Each window has `T + 1` uint8 tokens and one int64 ID. At the default settings this is 16,790,400 bytes per pod. Both versions stage all local windows on GPU across the ranks. Increasing steps also increases resident input memory.

At the measured model size a single checkpoint contains 21,819,457,678 training bytes **per pod**. Ten concurrent two-pod trials retaining three checkpoints each need about 1.31 TB across their local volumes before filesystem overhead. Replication buys local recovery at a storage cost. If inputs become unbounded, design a bounded buffer with reader acknowledgments before reusing slots. Neither example implements streaming.

## Diagnose a stalled run

These are suggested observations for an external monitor. The examples publish counters and logs. They do not install a metrics exporter.

**Table 17.** Diagnostics in the order of job startup, publication and commit.

| Observation | First check |
| --- | --- |
| No `configured` marker | Check the controller's connection to the coordinator, job name and pod membership. |
| Configured, no `/control/ready` | In 15 check the `input-ready` marker and loader exit status. In both check trainer startup, CUDA and NCCL rendezvous. |
| `requested` exceeds `saved` | Training may still be working toward the target. Compare elapsed time with a normal interval. Check individual `/pod/@uint32:{pod}/rank/@uint32:{rank}/published` values, then free disk and the pending snapshot. |
| Every local rank published, `saved` still behind | Check rank zero in 14 or the checkpoint role in 15 for snapshot identity, cursor and rename failures. |
| `saved` exceeds `committed` | Inspect the other pods' receipts and the coordinator. Recover only from the latest globally committed snapshot. |
| Loss differs after a release | Compare sample IDs, staged bytes where available, configuration, backend and repeated runs of the same variant before attributing drift to the change. |

Rank publication and local loss update only at checkpoint targets. The default job publishes once at the end. These counters cannot serve as per-step heartbeats. For live monitoring, add low-frequency trainer metrics outside the compiled graph and measure their overhead. Avoid reading a mutable rank record while it is being updated. Use a closed archive for consistent state inspection.

## Move one boundary at a time

1. Run 14 with a fixed config and retain its `BENCH` line, corpus digest and accepted state digest.
2. Define the rank table contract in 15. In a migration, validate window IDs and byte contents before moving checkpoint acceptance. The shipped examples change both boundaries together.
3. Keep the compiled module and loss inside the trainer. For a future reference scorer or rollout service, publish immutable outputs with sample identity and model version. The [DPO tutorial](../tutorial/5-dpo/) illustrates a separate scorer.
4. Compare matching runs with the [benchmark procedure](benchmark.md). Test a failed save and a restart from a committed target before deploying the new boundary.

## Related work

PyTorch multiprocessing shares tensor storage between processes [1]. A queue communicates a tensor to a receiver. In our design a reader can start after the writer and select a field by its path and publication. This requires an explicit lifetime rule for the allocation.

Ray schedules tasks over object references and supports a distributed object store [2]. [Tutorial 18](../tutorial/18-distributed-compute/) isolates one aspect of that design. Two nodes each use a local KVSpace. One input and one intermediate cross the network, for 4 MiB of tensor traffic. After a worker died midway through its output, a fresh process recomputed the entire tensor. All 262,144 elements matched. The graph fixes placement before execution and assumes both node processes survive.

PyTorch Distributed Checkpoint supports parallel saving and loading of sharded state [3]. The [sharded experiment](fsdp.md) assumes fixed membership and tests the agreement between rank-local records and a global manifest. It leaves resharding across different world sizes open. The [scoring experiment](scorer.md) uses the fixed reference in direct preference optimization [4] to isolate component replacement.

## Limitations

The two training layouts both use KVSpace, preload inputs and wait for checkpoint acceptance. Two timed jobs per layout cannot resolve small throughput differences reliably. The video comparison changes decoding concurrency along with storage. Its short schedule does not require slot reuse. The 100-billion-parameter experiment covers a single update and save. None of these experiments measures time to convergence.

The recovery tests assume that the named storage survives. A surviving GPU allocation still needs its owner. A distributed manifest still needs every archive it names. A lost node, an external action performed twice and an indefinitely stalled reader require additional protocols.

## Conclusion

A training component can be replaced independently when its consumers can identify the correct data, determine when the writer has finished and retain the allocation through the last read. Across pods the restart decision additionally requires matching receipts. The clearest demonstration is the interrupted checkpoint. A valid local step 4 was deliberately discarded, and replay from the common step 2 recovered all 40 fields at step 6.

## References

1. PyTorch contributors. [Multiprocessing best practices](https://docs.pytorch.org/docs/stable/notes/multiprocessing.html). PyTorch documentation.
2. Philipp Moritz et al. 2018. [Ray: A Distributed Framework for Emerging AI Applications](https://www.usenix.org/conference/osdi18/presentation/moritz). USENIX Symposium on Operating Systems Design and Implementation.
3. PyTorch contributors. [Distributed Checkpoint](https://docs.pytorch.org/docs/stable/distributed.checkpoint.html). PyTorch documentation.
4. Rafael Rafailov et al. 2023. [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290). Advances in Neural Information Processing Systems.

---

[9. Video decoding into shared memory](video.md) · [A. Artifact and reproduction guide](start.md)
