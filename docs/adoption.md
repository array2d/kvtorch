<a id="when-to-use-kvtorch"></a>

# Sharing PyTorch Training State Across Processes with kvtorch

## Abstract

Can a process inspect or replace part of a training job without loading the trainer or observing an incomplete update? We study this question in kvtorch, where local processes address tensors by typed paths in KVSpace. Writers publish complete updates, readers retain the storage they use, and a coordinator selects a common restart point from local checkpoint receipts. In a failure test simulating two pods on one host, one pod saved step 4 while the other retained step 2. Both restarted from step 2 and matched all 40 fields of the uninterrupted run at step 6. On 16 NVIDIA A800 graphics processors, a decoder with preloaded inputs sustained 465,908 tokens per second with integrated input preparation and 465,323 with separate input and checkpoint processes. The four runs produced different training state digests. The measurements support separating these roles for this workload while leaving the cost of streaming and the reproducibility of other workloads open.

**Keywords** · shared memory · tensor lifetime · checkpoint recovery · distributed training

## 1. Introduction

Suppose a reader wants the first AdamW moment of one layer at update 3. Its name identifies a tensor, but the trainer may already be preparing update 4. Even if the reader finds the right bytes, a later update can reuse the allocation before the reader finishes. Across machines, two individually complete checkpoints can describe different updates. These are three separate questions of **identity**, **lifetime** and **agreement**.

We study a design in which the application defines these three rules. KVSpace allocates and locates local objects. PyTorch computes gradients and updates model state. kvtorch associates named tensors with a publication and controls when storage can be reused. A separate protocol accepts a distributed checkpoint.

### Research questions

1. **What makes a view safe?** [Section 2](roles.md) and [3](state.md) specify the unit of publication and the point at which a writer can reclaim storage.
2. **Which update survives a failure?** [Section 4](control.md) and [5](multinode.md) distinguish a completed local save from an accepted checkpoint across pods.
3. **What changes when a role moves?** [Section 6](benchmark.md) measures process separation. The case studies examine [scorer substitution](scorer.md), [sharded state](fsdp.md) and [video input](video.md). [Section 10](integrated-vs-split.md) compares the evidence and its limits.

## When it helps

**Table 1.** Candidate uses, ordered by scenario. Each row pairs a change with an observable outcome.

| What happens in your work | What to try first | How to judge the result |
| --- | --- | --- |
| A monitoring tool needs one optimizer tensor without loading the model. | Start with the [CPU reader](start.md#cpu-quickstart) and a published snapshot. | The reader can open a named AdamW moment independently. Measure how long live readers hold views because they can delay slot reuse. |
| A research team wants to swap a live reference scorer for cached scores across experiments. | Publish scores in the trainer's expected sample order. Invalidate the cache when inputs or reference weights change. | In the [DPO comparison](scorer.md), both scorers produced identical scores for 32 pairs and all 20 model state fields matched after one update. |
| Debugging a loss spike requires knowing exactly which bytes reached a rank. | Keep the split loader's [per-rank window table](../tutorial/15-split/#kvspace-keys) until inspection finishes. | An engineer can compare the stored IDs and bytes with the corpus after the loader exits, without rerunning GPU training. |
| Several pods must restart from the same update after a partial save. | Use the [coordinator](multinode.md#resume-and-failure-boundaries) with local archives. The trainer can still own checkpoint acceptance. | Interrupt one pod before it acknowledges a target. All pods must restore the previous global commit, even if another pod saved a newer local copy. |
| Trainer restarts discard expensive work between archives. | Evaluate the [holder recovery protocol](../tutorial/1-ddp-vit/#recovery) on one host. | Stop the trainers mid-accumulation and compare the resumed update with an uninterrupted run. A surviving holder can preserve published GPU state. Lost GPU memory requires archive replay. |
| Video decoding competes with your training loop. | Start with CPU DataLoader workers if you have spare cores. Try the [C++ GPU ring](video.md) for independent deployment or a GPU-only decode path. | The ring reduced cumulative input wait to 0.3 ms over seven timed steps. The short run never reused a slot. Test sustained production over many ring cycles. |

A producer can ship independently once both sides agree on key and value types, shapes, sample identity, weight version, publication and retention. Give each data key [one writer](state.md#one-writer-per-data-key). A tensor's shape alone cannot tell a consumer which model version produced it.

## When to skip it or defer adoption

**Table 2.** Conditions that limit adoption, ordered by scenario.

| Your situation | Recommended choice |
| --- | --- |
| A first prototype, short fine-tune or small DDP job has a single owner and ordinary restart needs. | Stay with PyTorch modules and checkpoints. Revisit when a second consumer or a different state lifetime creates real work. |
| A model exceeds one GPU's memory. | Address memory placement with [FSDP2 or offload](fsdp.md). Decide separately whether other processes need access to the shards. |
| Every repeated run must produce identical training bytes. | Require repeated exact comparisons on your own workload before adoption. The default 16-GPU configuration failed this gate even within a single layout. |
| Workers on different hosts must dereference the same tensor through a global key. | KVSpace provides local shared memory. Keep tensor communication in the training framework. The coordinator exchanges small control records and supplies no distributed shared memory. |
| You want to run more hyperparameter trials or add GPUs, but the components still change together. | Use your existing launcher and experiment scheduler. More trials or ranks alone do not justify another storage contract. |
| Your job requires live code replacement, elastic membership, streaming backpressure or asynchronous saves. | Validate those requirements in a dedicated prototype. Tutorials 14 and 15 use fixed membership, preload inputs and wait for a synchronous commit. Tutorial 17 demonstrates bounded ring backpressure on a finite local video dataset. Replacing a role between runs does not establish safe hot swapping. |
| Your only goal is higher throughput and loading or saving is already cheap. | Profile your native training loop first. The published comparison uses KVSpace on both sides and cannot estimate its overhead against native PyTorch. |

## Decide with one experiment

Keep the current trainer as a baseline. Change one boundary, hold the input order and model revision fixed, and record the expected benefit before you run.

- **For development speed**, replace one producer without editing the trainer. Count the releases and compatibility changes required.
- **For recovery**, inject a failure and measure time to the first correct resumed update. Verify optimizer state, gradients and input position as well as loss.
- **For checkpoint overhead**, measure `checkpoint_s / loop_s` over representative runs. If saves account for 1% of the loop, eliminating the entire wait could save at most 1% of that loop's time. A separate process can still block training.
- **For reproducibility**, compare repeated runs of the baseline against each other first. Then compare variants, including state digests. Keep exact checks enabled when exact replay matters.

In the [16-GPU measurements](benchmark.md), median steady-state model FLOP utilization was 76.45% integrated and 76.36% split. At batch 176, the largest loss spread was 0.000020981 and the four runs produced four different state digests. One pair at batch 128 matched all 136 training fields. That pair establishes a successful comparison for those two runs. It cannot guarantee future runs will match.

Once you have a reason to adopt kvtorch, [compare integrated and split workflows](integrated-vs-split.md) for development, debugging, experiment scale, deployment and monitoring.

---

[2. Execution model](roles.md)
