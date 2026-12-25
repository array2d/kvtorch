# When to use kvtorch

Use kvtorch when another component needs to read, produce or retain a specific version of training state independently of the trainer. If a Python function and a regular PyTorch checkpoint already meet that need, keep them.

**Ask two questions separately.** Does anything need to find state by key without importing the trainer? If so, try one KVSpace boundary. Does a component need its own release schedule, process lifetime or failure handling? If so, consider splitting that component out. Both the [integrated](../tutorial/14-integrated/) and [split](../tutorial/15-split/) examples use kvtorch.

## When it helps

| What happens in your work | What to try first | How to judge the result |
| --- | --- | --- |
| A research team wants to swap a live reference scorer for cached scores across experiments. | Publish scores in the trainer's expected sample order. Invalidate the cache when inputs or reference weights change. | In the [DPO comparison](scorer.md), both scorers produced identical scores for 32 pairs and all 20 model state fields matched after one update. |
| Debugging a loss spike requires knowing exactly which bytes reached a rank. | Keep the split loader's [per-rank window table](../tutorial/15-split/#kvspace-keys) until inspection finishes. | An engineer can compare the stored IDs and bytes with the corpus after the loader exits, without rerunning GPU training. |
| Video decoding competes with your training loop. | Start with CPU DataLoader workers if you have spare cores. Try the [C++ GPU ring](video.md) for independent deployment or a GPU-only decode path. | On 16 A800s at 1080p and 2160p with NVDEC on both sides, the C++ ring matched or beat 16 NVDEC DataLoader workers per GPU and cut trainer input wait from 50–80 ms to under 1 ms. Repeat with your resolution and CPU budget. |
| A monitoring tool needs one optimizer tensor without loading the model. | Start with the [CPU reader](start.md#cpu-quickstart) and a published snapshot. | The reader can open a named AdamW moment independently. Measure how long live readers hold views because they can delay slot reuse. |
| Trainer restarts discard expensive work between archives. | Evaluate the [holder recovery protocol](../tutorial/1-ddp-vit/#recovery) on one host. | Stop the trainers mid-accumulation and compare the resumed update with an uninterrupted run. A surviving holder can preserve published GPU state. Lost GPU memory requires archive replay. |
| Several pods must restart from the same update after a partial save. | Use the [coordinator](multinode.md#resume-and-failure-boundaries) with local archives. The trainer can still own checkpoint acceptance. | Interrupt one pod before it acknowledges a target. All pods must restore the previous global commit, even if another pod saved a newer local copy. |

A producer can ship independently once both sides agree on key and value types, shapes, sample identity, weight version, publication and retention. Give each data key [one writer](state.md#one-writer-per-data-key). A tensor's shape alone cannot tell a consumer which model version produced it.

## When to skip it or defer adoption

| Your situation | Recommended choice |
| --- | --- |
| A first prototype, short fine-tune or small DDP job has a single owner and ordinary restart needs. | Stay with PyTorch modules and checkpoints. Revisit when a second consumer or a different state lifetime creates real work. |
| You want to run more hyperparameter trials or add GPUs, but the components still change together. | Use your existing launcher and experiment scheduler. More trials or ranks alone do not justify another storage contract. |
| A model exceeds one GPU's memory. | Address memory placement with [FSDP2 or offload](fsdp.md). Decide separately whether other processes need access to the shards. |
| Your only goal is higher throughput and loading or saving is already cheap. | Profile your native training loop first. The published comparison uses KVSpace on both sides and cannot estimate its overhead against native PyTorch. |
| Workers on different hosts must dereference the same tensor through a global key. | KVSpace provides local shared memory. Keep tensor communication in the training framework. The coordinator exchanges small control records and supplies no distributed shared memory. |
| Your job requires live code replacement, elastic membership, streaming backpressure or asynchronous saves. | Validate those requirements in a dedicated prototype. Tutorials 14 and 15 use fixed membership, preload inputs and wait for a synchronous commit. Tutorial 17 demonstrates bounded ring backpressure on a finite local video dataset. Replacing a role between runs does not establish safe hot swapping. |
| Every repeated run must produce identical training bytes. | Require repeated exact comparisons on your own workload before adoption. The default 16-GPU configuration failed this gate even within a single layout. |

## Decide with one experiment

Keep the current trainer as a baseline. Change one boundary, hold the input order and model revision fixed, and record the expected benefit before you run.

- **For development speed**, replace one producer without editing the trainer. Count the releases and compatibility changes required.
- **For recovery**, inject a failure and measure time to the first correct resumed update. Verify optimizer state, gradients and input position as well as loss.
- **For checkpoint overhead**, measure `checkpoint_s / loop_s` over representative runs. If saves account for 1% of the loop, eliminating the entire wait could save at most 1% of that loop's time. A separate process can still block training.
- **For reproducibility**, compare repeated runs of the baseline against each other first. Then compare variants, including state digests. Keep exact checks enabled when exact replay matters.

In the [16-GPU measurements](benchmark.md), median steady-state MFU was 76.45% integrated and 76.36% split. At batch 176, the largest loss spread was 0.000020981 and the four runs produced four different state digests. One pair at batch 128 matched all 136 training fields. That pair establishes a successful comparison for those two runs. It cannot guarantee future runs will match.

Once you have a reason to adopt kvtorch, [compare integrated and split workflows](integrated-vs-split.md) for development, debugging, experiment scale, deployment and monitoring.
