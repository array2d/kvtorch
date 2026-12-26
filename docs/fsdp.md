<a id="training-beyond-one-gpu-with-fsdp2"></a>

# 8. Sharded model state

We ask whether each rank can archive only its own rows and still recover a coherent optimizer update. We use two experiments with different success criteria. A 100-billion-parameter decoder tests capacity and checkpoint completeness. Three smaller configurations test exact replay.

## Partitioning the model

A 100-billion-parameter decoder needs roughly 200 GB for 16-bit bfloat16 (BF16) weights alone. Replicating that model on every GPU cannot fit on an 80 GiB card. **FSDP2 splits each parameter along dimension zero.** Each rank keeps its own rows, gradients and optimizer state. It gathers the weights of a block while that block runs, releases them and reduces gradients back to the owners.

**Table 12.** Sharding configurations in tutorial order.

| Tutorial | What changes | What to examine |
|---|---|---|
| [11 · Full sharding](../tutorial/11-fsdp/) | FP32 shards on GPU with BF16 computation | Count parameter rows owned by each rank |
| [12 · Recompute](../tutorial/12-fsdp-recompute/) | BF16 block storage and non-reentrant activation checkpointing | Compare recomputation on and off at equal sequence length |
| [13 · CPU offload](../tutorial/13-fsdp-offload/) | Move shards and optimizer work to host memory | Budget host RAM, transfers and archive space |

These examples use PyTorch 2.7 FSDP2 and NCCL on a fixed one-dimensional mesh. The [decoder](../tutorial/11-fsdp/training/__main__.py) starts on the meta device. After `fully_shard`, each rank binds mapped weights and gradients to its distributed tensors. A separate holder process runs `checkpoint --hold` to allocate the live storage and initialize it from the selected checkpoint or seed. The archive worker can restart while the holder remains alive. CPU offload uses shared host mappings with automatic pinning disabled. GPU shards use exported CUDA allocations. The binding uses the PyTorch 2.7 private DTensor specification to keep CPU shards on the host when the device mesh uses CUDA.

## One checkpoint across ranks

A DDP pod can save a complete replica from its leader. In FSDP every rank owns a distinct part of the model. Losing one rank's file leaves the job without a complete checkpoint.

1. The coordinator selects a common target before releasing any rank. Each rank calls `next_step` before reading its next input. The boolean `/control/checkpointing` selects the fast path when false and a local watch when true. The model update and global loss reduction finish before the rank publishes its step. Publishing the target closes the gate under the same local lock.
2. A typed key such as `/parameter/blocks/@uint32:0/qkv/weight/@uint32:3` identifies block 0 and shard 3. The matching `/layout/.../@uint32:3/shape` stores the global shape as an int64 vector. `start` gives the first global row. XValue metadata records the local shape and dtype. For uneven splits the last chunk may be shorter. Ranks with no rows omit that tensor and still publish their step.
3. The checkpoint worker waits for every local rank at the exact target. It reads the frozen views, writes the float32 master weights, gradients and both moments, and publishes a complete directory under `archive/{snapshot}`. A pod acknowledges after validating the index and shard headers. The coordinator commits only when every pod acknowledges the same snapshot. Training stays paused until the next target arrives. This single live copy makes archive time visible in training latency.
4. The [global manifest](multinode.md#resume-and-failure-boundaries) selects the restart point. The holder restores each shard before training starts. The archived gradients remain available for inspection until the first gradient reset. The seed and step reproduce the next input window. A killed archive worker can reopen a complete local snapshot and acknowledge it again. Loss of live storage or a training rank requires restarting the distributed job from the last global commit.

### Changing the number of pods

For a direct restart, preserve the data, job, configuration and rank mapping. Start a fresh job when switching from the old bfloat16 weight archive to float32 master weights.

For offline conversion, make the committed manifest at `$root/control/latest.json` and every `$root/pod-N/archive` visible on one machine. Use a fresh destination. Keep the same workers per pod and choose a new rank count of at least two that divides the original global batch.

```sh
python3 tests/inspect_shards.py "$root" --reshard "$newroot" --pods 1
```

The converter copies intersecting rows into one destination rank at a time and publishes the new manifest last. Resume the same job with `--resume --config "$newroot/config.json"`, the new pod count, `$newroot/control` and each corresponding `$newroot/pod-N`. The global sample order is preserved. Floating-point reduction order can change. Converting at the original pod count also creates a separate copy. Place it on independent storage before a failure. A missing source rank stops conversion. There is no automatic replication.

## The 100B run

Table 13 and Figure 4 describe the earlier bfloat16 archive at commit `01075a4`. Current sizing appears below.

We ran [100b.json](../tutorial/13-fsdp-offload/100b.json) on two pods with eight 80 GiB A800 GPUs each, PyTorch 2.7.0 and CUDA 12.6. The 80-block causal decoder has width 10,240, 80 heads and a 256-byte vocabulary. Each rank trained on one 512-byte window from *Frankenstein*. The group completed one forward pass, backward pass, AdamW update and globally committed checkpoint.

**Table 13.** Capacity and checkpoint measurements for a single update, ordered by metric.

| Measurement | Result |
|---|---:|
| Global next-byte cross-entropy before the update | 6.27009773 |
| Parameters | 100,675,430,400 |
| Parameters per rank | 6,292,214,400 |
| Peak PyTorch CUDA allocation per rank | 12.64 GiB |
| Persistent tensor payload per rank on CPU, including gradients | 70.32 GiB |
| Snapshot tensor bytes across 16 ranks | 1,208,147,148,800 |
| Snapshot tensor bytes per pod | 604,073,574,400 |

![Two pods each archive eight rank-local shard sets and send receipts to the coordinator.](figures/fsdp.svg)

**Figure 4.** Checkpoint payload in decimal gigabytes. The manifest identifies the accepted checkpoint. The two pod archives together hold 1,208,147,148,800 bytes of tensors.

The peak is `torch.cuda.max_memory_allocated()`. It excludes CUDA context, communication library allocations outside PyTorch and reserved but unused memory. We streamed all 30,976 archived tensor fields through a finite-value check and computed a digest per rank. This run demonstrates one update and a complete save. It does not establish convergence, sustained throughput or full-scale replay.

### What fits

Estimate memory on a CPU with the [build environment](start.md#cpu-quickstart). The planner constructs shapes without allocating model weights.

```sh
python3 tutorial/13-fsdp-offload/training --plan tutorial/13-fsdp-offload/100b.json --pods 2
```

- FP32 parameters, gradients and two FP32 AdamW moments cost 16 bytes per element, or **93.76 GiB per rank** here. BF16 computation alone leaves these persistent allocations unchanged.
- With bfloat16 blocks, working weights and gradients each cost two bytes. Float32 master weights and both moments cost twelve more. The live payload remains **93.76 GiB per rank**. The archive omits the derived working weights and stores **1,409,477,017,600 bytes** across 16 ranks.
- Allow over 705 GB of disk space per eight-rank pod per snapshot, plus headroom for staging and metadata. With CPU offload, budget host memory for eight live shards, working tensors, file cache and runtime overhead. These figures come from the planner. Host mappings also require space for the live files on the local mount. The revised model has not been run at this scale.
- Adding GPUs can reduce persistent state per GPU. If a single gathered block still exceeds device capacity, use smaller wrapping units or tensor parallelism. Long contexts may also require smaller microbatches or context parallelism. Those parallel modes require different ownership rules.

## Verify a run

`make test-shards` checks a 13 × 3 tensor split across four ranks, rejection of invalid layouts and incomplete publications, memory sizing and mixed-precision updates against PyTorch AdamW. For a completed job use the exact attempt directory printed by each pod's launcher.

```sh
python3 tests/inspect_shards.py "$run" --full --workers 8
```

Omit `--full` for a header check. The full pass also streams tensor values in chunks and hashes them. Compare the same global rank in two runs. Different ranks hold different rows. The single-host registered GPU protocol and its zero-copy guarantees are described separately in [training state](state.md).

### Replay results for the three default configurations

Each tutorial ran for two updates on the same 16 GPUs. We repeated the second update from a separate run directory containing only the first committed snapshot and the matching manifest. We compared the final tensor digests for each global rank. The comparison covers 160 tensor fields per rank, including both optimizer moments.

**Table 14.** Replay in tutorial order (11–13). A match compares each rank only with the same rank in the uninterrupted run.

| Profile | Step 1 loss | Step 2 loss | Matching rank digests |
|---|---:|---:|---:|
| Full sharding | 5.98191071 | 5.31415176 | 16/16 |
| BF16 blocks and recomputation | 5.93676376 | 5.08002281 | 16/16 |
| CPU offload | 5.96544123 | 4.82165241 | 16/16 |

In an earlier 512-byte replay the loss matched while some gradients differed. The three default profiles now enable deterministic PyTorch algorithms. Exact replay still depends on the software, hardware and topology. The separate 100B profile leaves deterministic mode off.

---

[7. Replacing a reference scorer](scorer.md) · [9. Video decoding into shared memory](video.md)
