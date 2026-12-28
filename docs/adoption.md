<a id="when-to-use-kvtorch"></a>

# Sharing PyTorch Training State Across Processes with kvtorch

## Abstract

Can a process inspect or replace part of a training job without loading the trainer or observing an incomplete update? We study this question in kvtorch, where local processes address tensors by typed paths in KVSpace. Writers publish complete updates, readers retain the storage they use, and a coordinator selects a common restart point from local checkpoint receipts. In a failure test simulating two pods on one host, one pod saved step 4 while the other retained step 2. Both restarted from step 2 and matched all 40 fields of the uninterrupted run at step 6. In the earlier benchmark at `56adf7e`, a decoder on 16 NVIDIA A800 graphics processors with preloaded inputs sustained 465,908 tokens per second with integrated input preparation and 465,323 with separate input and checkpoint processes. The four runs produced different training state digests. The measurements support separating these roles for this workload while leaving the cost of streaming and the reproducibility of other workloads open.

**Keywords** · dependency isolation · shared memory · tensor lifetime · checkpoint recovery · distributed training

## 1. Introduction

Suppose a reader wants the first AdamW moment of one layer at update 3. Its name identifies a tensor, but the trainer may already be preparing update 4. Even if the reader finds the right bytes, a later update can reuse the allocation before the reader finishes. Across machines, two individually complete checkpoints can describe different updates. These are three separate questions of **identity**, **lifetime** and **agreement**.

We study a design in which the application defines these three rules. KVSpace allocates and locates local objects. PyTorch computes gradients and updates model state. kvtorch associates named tensors with a publication and controls when storage can be reused. A separate protocol accepts a distributed checkpoint.

### When two roles require incompatible dependencies

**A dependency conflict can justify splitting a job at any model size.** A teacher may need a binary operator built for an older Python interpreter. Rebuilding it for the student's PyTorch release can delay every upgrade. With one virtual environment per process, the teacher can keep that operator while the student adopts a newer compiler. The same choice applies to a rollout engine and a policy trainer in reinforcement learning.

Process isolation lets each role load its own libraries. KVSpace gives those processes a common place to exchange typed tensors. If small messages suffice, a queue or a remote procedure call may be simpler. Consider KVSpace when local readers also need to reuse large batches or borrow published weights. Test the upgrade by changing only the trainer environment, replaying fixed inputs and comparing the teacher outputs or rollout records before checking the next optimizer update. [Section 2](roles.md#one-job-multiple-python-environments) describes the compatibility requirements.

### When Python work leaves the GPU waiting

Profile the work between GPU launches. If Python loops for sample selection, environment simulation or reward calculation delay the next update, test parallel producers on spare CPU cores. Start with PyTorch DataLoader workers for ordinary input processing. Try KVSpace when several independently deployed roles need to reuse the same large tensors or control when a reader releases them.

[Separate interpreters](roles.md#parallel-python-execution) can execute independent Python work concurrently even when they use identical packages. Measure the effect on completed updates per second, including the wait for producers and the cost of publishing each batch.

### Research questions

1. **What makes a view safe?** [Section 2](roles.md) and [3](state.md) specify the unit of publication and the point at which a writer can reclaim storage.
2. **Which update survives a failure?** [Section 4](control.md) and [5](multinode.md) distinguish a completed local save from an accepted checkpoint across pods.
3. **What changes when a role moves?** [Section 6](benchmark.md) measures process separation. The case studies examine [scorer substitution](scorer.md), [sharded state](fsdp.md) and [video input](video.md). [Section 10](integrated-vs-split.md) compares the evidence and its limits.

<a id="when-it-helps"></a>

## When to use KVSpace by model size

**Start with the smallest object that another process needs to read, reuse or recover.** A video decoder feeding a 300-million-parameter model may justify a shared GPU allocation. A 70-billion-parameter fine-tune with one training process and a small adapter may need only a conventional checkpoint. Parameter count estimates the cost of sharing the wrong object. The lifetime of the object determines the benefit.

KVSpace gives a local allocation a typed address. kvtorch adds PyTorch views, rules for publication and reuse, and a protocol for agreeing on a saved step. The training framework still runs the model and moves tensors between machines. For each row below, compare with the tool that already solves the expensive part of the job. Some of these tools can remain in the same training system.

**Table 1.** First adoption decision, ordered by increasing total parameter count. B means one billion and T means one trillion. Each lower bound is inclusive. The alternatives are engineering baselines, with no head-to-head performance ranking implied.

| Parameters | Strong alternative and its advantage | First use of KVSpace worth testing |
| --- | --- | --- |
| Below 1B | [PyTorch DataLoader](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/utils/data/dataloader.py) handles worker prefetch. [TensorDict](https://github.com/pytorch/tensordict) maps named CPU tensors from files. | Keep a simple trainer intact. Share a batch ring or a published diagnostic tensor when a separate consumer needs it. |
| 1B to under 13B | [NVIDIA DALI](https://github.com/NVIDIA/DALI) accelerates input processing. [Ray](https://docs.ray.io/en/latest/core/objects/serialization.html) shares immutable objects across tasks and supports zero-copy local NumPy reads. | Try a local GPU ring between a decoder and a trainer, or a table of scores shared across runs. |
| 13B to under 100B | [TorchTitan](https://github.com/pytorch/torchtitan) composes PyTorch parallelism. [PyTorch Distributed Checkpoint](https://github.com/pytorch/pytorch/tree/v2.16.0/torch/distributed/checkpoint) provides sharded saves and asynchronous staging options. | Keep the parallel plan. Expose selected local shards or the exact sample cursor when another process must inspect them independently. |
| 100B to under 1T | [Megatron Core](https://github.com/NVIDIA/Megatron-LM) supports model and expert parallelism. [ByteCheckpoint](https://github.com/ByteDance-Seed/ByteCheckpoint) offers asynchronous writes and load-time resharding. | Pilot read-only inspection and a checkpoint worker on one pod. Expand only after measuring the slowest pod and replaying a partial save. |
| 1T and above | [torchft](https://github.com/meta-pytorch/torchft) handles faults across replicated training groups. For topology changes, compare [ByteCheckpoint](https://github.com/ByteDance-Seed/ByteCheckpoint) with snapshots kept on independent durable storage. | Retain the existing recovery system. Limit the first trial to reconstructible local data, such as input windows or diagnostics. |

### Below 1B · Is another process necessary?

Measure how much time the trainer spends waiting for data and writing snapshots. If those waits occupy 1% of wall time, removing them entirely saves at most 1% on that run. A separate process still has a cost for publishing, waking readers and retaining storage.

One useful exception is a debugging tool that must read one AdamW moment without loading the model. Try the [CPU reader](start.md#cpu-quickstart). Require it to read a complete update while the trainer continues, then measure how long it delays reuse of the slot. Choose the simpler file-backed reader when inspection only happens after training.

### 1B to under 13B · Does a batch survive a producer restart?

Consider a 7B driving model with six cameras. Decode speed favors testing DALI first. When a decoder, a trainer and a replay tool have independent release cycles, they also need an agreement about which frames belong to the same action. A proposed shared record would contain the sequence ID, camera timestamps, action interval, valid-camera mask and publication step. Publish the batch only after the required views are ready. Reuse its slot only after the last GPU read completes.

Kill the producer during a partially decoded batch. Verify that no reader accepts mixed timestamps or consumes the same action twice. Compare valid synchronized batches per second, tail input wait and total GPU memory across processes. The [video tutorial](video.md) verifies a narrower case. Its historical eleven-batch trial fit in sixteen slots. A separate synthetic run reused slots 1,984 times across 2,000 batches. Neither trial establishes six-camera synchronization.

For preference training, it may be cheaper to keep scores than another model replica. The [reference scorer experiment](scorer.md) matched 32 pairs and all 20 training fields after one update. Reuse scores only while the inputs, scoring rules and reference weights still match.

### 13B to under 100B · Which parameters actually change?

A frozen 70B base at two bytes per weight occupies about 140 GB before sharding. If only 100 million adapter parameters use 16 bytes each for training state, their live state adds about 1.6 GB. A reproducible base revision plus an adapter checkpoint can be enough. [Hugging Face PEFT](https://github.com/huggingface/peft) is a strong starting point for that workload.

Full fine-tuning changes the calculation. A reader may need one layer's optimizer moments on a particular rank while the rest of the model stays sharded. Compare the time and peak memory to obtain that layer from an existing distributed checkpoint with the cost of holding its live view. For [split input](../tutorial/15-split/#kvspace-keys), retain sample IDs and token windows through the investigation of a loss spike. The ability to replay the precise input may be worth more than sharing any weights.

### 100B to under 1T · Can the job afford a global pause?

Use Megatron Core or TorchTitan to choose how computation is partitioned. Test kvtorch separately for control of local state. For a mixture of experts, count every resident expert when budgeting memory and every saved expert when budgeting the archive. A model with 300B total parameters and 30B active per token can still require storage for all 300B. The current [shard examples](fsdp.md) implement one-dimensional row partitions. They have no general recovery protocol for expert routing or tensor and pipeline partitions.

For one live copy, the coordinator chooses a target before training proceeds. A local controller installs `/control/requested` and releases the boolean `/control/checkpointing`. At the target, publishing the step freezes writes. The checkpoint process reads the frozen state. A fast pod waits for the slowest receipt and the next command. See the [commit condition](control.md#commit-condition). This design gives ownership of copying to another process while keeping the pause visible to the trainer.

For example, assume two pods each write 705 GB at a sustained **10 GB/s per pod** in parallel. The write alone takes at least 70.5 seconds. If one pod slows to 5 GB/s, the lower bound becomes 141 seconds. With 1,800 seconds of useful training between saves, those pauses consume at least 3.8% and 7.3% of wall time respectively. These are estimates. Include staging, validation, contention and commit latency in the real comparison. When this exceeds the pause budget, evaluate an asynchronous checkpoint system with enough spare memory for a stable staged copy.

### 1T and above · What survives loss of a machine?

Start by removing an entire pod together with its local volume. Can another machine locate every shard of the last global commit? A manifest records which snapshot was accepted. Recovery still needs the bytes. Keep an independently recoverable copy outside each failure domain. A replicated training group may also use torchft to maintain progress while a replica recovers.

At this scale, require recovery with a missing node, a slow writer and a changed worker count before giving local state any critical role. Measure time to the first correct update, lost training time, sample duplication and missing expert shards. For a storage baseline, measure ByteCheckpoint loading the same durable snapshot into a smaller supported topology. The [offline converter](fsdp.md#changing-the-number-of-pods) preserves the global batch under specific topology constraints. The repository has no trillion-parameter recovery trial or automatic cross-host replication.

## Estimate the bytes at stake

**Table 2.** Illustrative payloads in decimal GB, ordered by increasing parameter count. These are totals for one logical copy before replication. The training columns assume every parameter is trainable.

| Parameters | Two-byte weights | Live AdamW state at 16 bytes | Archive at 14 bytes |
| --- | ---: | ---: | ---: |
| 0.3B | 0.6 | 4.8 | 4.2 |
| 7B | 14 | 112 | 98 |
| 70B | 140 | 1,120 | 980 |
| 100B | 200 | 1,600 | 1,400 |
| 300B | 600 | 4,800 | 4,200 |
| 1T | 2,000 | 16,000 | 14,000 |

In the mixed-precision blocks of tutorials 12 and 13, the working weight and gradient each use two bytes. The float32 master weight and two AdamW moments add twelve. The archive keeps the gradient and omits the derived working weight. Full-precision layers cost 16 bytes in the archive. Other checkpoint formats may omit gradients. Count only registered tensors when estimating the KVSpace allocation. Add activations, gathered layers, communication buffers, allocator overhead, input slots and any staging copies separately.

Divide sharded bytes by the number of ranks that actually share that shard group. Replicated data remains a full copy per replica. For the [100B configuration](../tutorial/13-fsdp-offload/100b.json), the planner estimates 93.76 GiB of live state per rank across 16 ranks and 704.74 GB of archive payload per eight-rank pod. The earlier 16-GPU run completed one update with host offload and a different weight format. See [the historical results](fsdp.md#the-100b-run) before sizing a new run.

## When to skip it or defer adoption

Keep the current system when it already meets the reader's lifetime and recovery requirements. A larger model alone creates no new reader. Local KVSpace keys provide no cross-host tensor transport. Jobs requiring continuous writes during checkpointing, transparent elastic membership or recovery after local storage loss need additional mechanisms. If repeated runs must be byte-identical, establish that property on the baseline before changing storage.

## Decide with one experiment

Keep the current trainer as a baseline. Change one boundary, hold the input order and model revision fixed, and record the expected benefit before you run.

- **For development speed**, replace one producer without editing the trainer. Count the releases and compatibility changes required.
- **For recovery**, inject a failure and measure time to the first correct resumed update. Verify optimizer state, gradients and input position as well as loss.
- **For checkpoint overhead**, measure `checkpoint_s / loop_s` over representative runs. If saves account for 1% of the loop, eliminating the entire wait could save at most 1% of that loop's time. A separate process can still block training.
- **For reproducibility**, compare repeated runs of the baseline against each other first. Then compare variants, including state digests. Keep exact checks enabled when exact replay matters.

In the historical [16-GPU measurements](benchmark.md), median steady-state model FLOP utilization was 76.45% integrated and 76.36% split. At batch 176, the largest loss spread was 0.000020981 and the four runs produced four different state digests. One pair at batch 128 matched all 136 training fields. That pair establishes a successful comparison for those two runs. It cannot guarantee future runs will match.

Both layouts used KVSpace. To measure the cost of adopting it, compare the native trainer, an input-only integration and a mapped-state integration on the same hardware. Keep the same save frequency and durability requirement. Include the time spent paused in useful tokens or valid samples per wall-clock second.

Once you have a reason to adopt kvtorch, [compare integrated and split workflows](integrated-vs-split.md) for development, debugging, experiment scale, deployment and monitoring.

---

[2. Execution model](roles.md)
