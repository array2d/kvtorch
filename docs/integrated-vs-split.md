# Integrated or split training?

Both layouts use kvtorch. If you are evaluating it against your existing PyTorch trainer, start with [When to use kvtorch](adoption.md).

**Start with [integrated training](../tutorial/14-integrated/) when one team changes the model, inputs and loss together. Choose [split training](../tutorial/15-split/) when another team needs to ship a loader, inspect exactly what a rank consumed or own checkpoint acceptance independently.** Both run across pods. GPU count alone is a poor reason to switch.

Consider a loss spike after a data release. In the integrated version, reproduce the trainer's window selection from its config and the original book. In the split version, open the loader's published table and inspect the actual token bytes for the affected rank before rerunning any GPU work. That difference matters more to an on-call engineer than the small throughput gap measured here.

## What moves out of the trainer?

```text
Integrated, per pod
  trainer × 8    verify book → select windows → GPU → compiled decoder and loss
  local rank 0   copy replica → check local receipts → accept snapshot → global commit

Split, per pod
  loader         verify book → write rank tables → exit
  trainer × 8    map own table → GPU → compiled decoder and loss
  local rank 0   copy replica → publish pending snapshot
  checkpoint     check local receipts and cursor → accept snapshot → global commit
```

Both variants use a launcher, a local controller and one coordinator for the job. The trainers own NCCL, gradient synchronization, the optimizer and the device-to-host copy. KVSpace lets local processes address the same typed data by key. A split trainer reads mapped CPU bytes directly for its host-to-device transfer. The control channel carries configuration, targets and receipts. See the [key trees for 14](../tutorial/14-integrated/#kvspace-keys) and [15](../tutorial/15-split/#kvspace-keys).

## Choose by workflow

| Decision | Integrated | Split |
| --- | --- | --- |
| Development | Change tokenization, model and loss together in one trainer checkout. Useful when shapes change daily. | Give input and state teams separate releases. Agree on key types, shapes, ordering and publication before rollout. |
| Unit and integration tests | Run window selection and model code in one debugger. Keep a small reference implementation for comparisons. | Test a loader against a reader without launching a GPU trainer. Add a compatibility test for each producer and consumer pair. |
| Debugging | Follow one call stack from corpus to loss. Capture intermediate inputs explicitly if you need them after exit. | Inspect persisted rank tables and pending snapshots after the producing process exits. Correlate several logs by job, session, pod, rank and target. |
| Running one experiment | Fewer processes and readiness conditions suit a one-off optimizer ablation or a short smoke test. | Hold the engine fixed while comparing two data pipelines. Record the loader revision alongside the training revision. |
| Scaling a sweep | Duplicate per-rank preparation is cheap for a small book. Keep a fresh directory for every trial. | A loader prepares all local ranks once per job. Budget CPU, local storage and startup time per concurrent trial. Cross-job input reuse needs a separate immutable dataset identity and lifetime policy. |
| Scaling GPUs and pods | Every rank reads the book. Watch redundant decoding and simultaneous filesystem reads as ranks increase. | One reader per pod reduces repeated source reads. One serial producer can become the slowest part of startup. KVSpace stays local as pods increase. |
| Scaling model size | DDP needs a full model and optimizer replica on each GPU. | The same limit applies. For a model that exceeds one GPU, evaluate [FSDP2](fsdp.md) separately from process boundaries. |
| Deployment and rollback | A single trainer revision owns data preparation and snapshot acceptance. Roll them back together. | Use `--dataloader` or `--checkpoint` to select an independent checkout. Pin compatible revisions on every pod and restart the job to change them. |
| Operations and recovery | Local rank zero owns both snapshot creation and acceptance. Check its logs and available disk first. | Inspect the pending directory, rank receipts and checkpoint logs independently. The launcher still stops its children on a role failure. Independent deployment does not provide automatic failover. |
| Monitoring | Track the training loop and the last published rank sample, loss and step. Add trainer instrumentation for finer detail. | Also measure time to input readiness, bytes staged and delay from local publication to acceptance. A successful loader exit is expected. |
| Access and retention | Fewer intermediate artifacts persist. Retain the original dataset and config for replay. | Mapped input tables expose actual training examples to authorized local readers. Restrict mount access and expire tables with their attempt. |
| Performance tuning | Use this as a baseline for compile behavior, NCCL and optimizer changes. | Compare setup, steady state and checkpoint time separately. A faster loader can improve job duration without changing training MFU. |

## Budget for experiment scale

For `R` local ranks, `S` steps, `A` accumulation, `B` sequences per rank and `T` bytes per sequence, the split loader stores `R × S × A × B × (T + 1 + 8)` bytes per pod before metadata. Each window has `T + 1` uint8 tokens and one int64 ID. At the default settings this is 16,790,400 bytes per pod. Both versions stage all local windows on GPU across the ranks. Increasing steps also increases resident input memory.

At the measured model size a single checkpoint contains 21,819,457,678 training bytes **per pod**. Ten concurrent two-pod trials retaining three checkpoints each need about 1.31 TB across their local volumes before filesystem overhead. Replication buys local recovery at a storage cost. If inputs become unbounded, design a bounded buffer with reader acknowledgments before reusing slots. Neither example implements streaming.

## Diagnose a stalled run

These are suggested observations for an external monitor. The examples publish counters and logs. They do not install a metrics exporter.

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

On 16 A800 GPUs, the integrated and split trainers reached **76.45% and 76.36% median steady-state MFU**. The default runs varied numerically. A separate pair at batch 128 matched all 136 state fields exactly. These observations cover preloaded inputs and synchronous saves. They give no estimate of the cost of remote generation or a separate process on every training step.
