<a id="does-splitting-the-trainer-change-throughput"></a>

# 6. Evaluation of process separation

[Integrated training](../tutorial/14-integrated/) and [split training](../tutorial/15-split/) run the same compiled next-byte decoder. The experiment moves work across process boundaries while holding the optimizer, input order and GPU code fixed.

We ask whether moving input preparation and checkpoint acceptance changes throughput inside the timed training loop. The comparison uses KVSpace on both sides. It cannot measure the incremental cost of adopting KVSpace in a native PyTorch job.

The measurements and Table 9 describe the implementation at `56adf7e`. Current tutorial 15 maps parameters, persistent gradients and AdamW state into registered GPU storage. The checkpoint worker copies the frozen replica. Each update synchronizes before publication. The two launchers now measure different storage and synchronization paths. Rerun both before comparing performance.

## Experimental design

**Table 9.** Responsibilities in execution order. Both layouts keep the optimizer in the trainer.

| Work | Integrated | Split |
| --- | --- | --- |
| Verify and window the corpus | Every trainer | One loader per pod writes per-rank arrays in KVSpace |
| Read tokens | Local CPU tensor to GPU | Mapped KVSpace tensor to GPU |
| Forward, loss, backward, NCCL and optimizer | DDP trainers | DDP trainers |
| Copy a replica to a pending snapshot | Local rank zero | Local rank zero |
| Wait for ranks, validate metadata and cursor, rename and acknowledge | Local rank zero | Independent checkpoint process |
| Commit across pods | Coordinator and local controllers | Coordinator and local controllers |

The split loader exits before training starts. Both variants stage all tokens on each GPU before timing and block for a final checkpoint. We report model FLOP utilization (MFU), the estimated share of peak floating-point throughput used for model operations during the common training loop. Use launch time to see the cost of starting roles, preparing data and committing state. This experiment leaves streaming input, asynchronous writes and a baseline without KVSpace for separate measurements.

See [Integrated or split training?](integrated-vs-split.md) for development, debugging, experiment scale, deployment and monitoring decisions.

## Tuning the workload

Both trainers use `torch.compile` with Inductor, `fullgraph=True` and fixed shapes for the decoder and loss. Inductor generates the backward code through AOTAutograd. DDP, the fused AdamW update and KVSpace operations stay outside the compiled module. All ranks recorded one graph. The model uses BF16 autocast, causal scaled dot product attention, FP32 parameters and optimizer state, bucket views and a BF16 reduction hook. DDP skips synchronization on the first four microbatches.

Exploration covered widths from 3,072 to 8,192, 64- and 128-wide heads, contexts of 256 and 512 and one to five microbatches per update. A 4,096-wide four-block pair at context 256, batch 144 and accumulation three reached 73.83% and 73.80%. The 8,192-wide two-block split trial reached 76.37% with 57.66 GiB allocated. We chose the 6,144-wide configuration for a matched comparison. Changing model geometry and global batch changes the training problem. These trials do not isolate the effect of any single optimization or establish an upper bound.

## What the clocks include

- `train_s` is the maximum accumulated training time across ranks. After warmup the trainers synchronize CUDA and rendezvous before timing. They synchronize again after the last update in each interval. This includes token conversion, forward, backward, loss recording, gradient synchronization and AdamW.
- `checkpoint_s` covers copying, publishing, validation and waiting for global commit. It measures application acknowledgment on local storage. Power-loss durability and reload speed require separate tests.
- `loop_s` starts before waiting for the first target. It includes compile warmup, all updates, control waits and saves. Rank maxima can come from different processes.
- `launch_s` runs from launcher entry until its children exit. Take the slower of the two pods. It includes interpreter startup for the roles and local staging. Dataset download and offline snapshot inspection are separate.
- `peak_allocated_gib` is the highest PyTorch allocated memory on any rank from the start of the loop, including the resident model and inputs. Allocator reserves and external NCCL allocations can raise device usage further.

## MFU calculation

For width `d`, block count `L` and context `T`, count a multiply-add as two floating-point operations (FLOPs). The projections and MLP use `12Ld²` weights and the byte head uses `256d`. For attention count QK and AV over the causal triangle. Backpropagation costs twice the forward matrix products in this estimate.

```text
model FLOPs/token = 6 × (12Ld² + 256d) + 6Ld(T + 1)
tokens/update     = world × batch × T × accumulation
tokens/s          = tokens/update × measured updates / train_s
MFU               = tokens/s × model FLOPs/token / (world × peak_tflops × 10¹²)
```

Use the dense BF16 peak per GPU, 312 TFLOP/s here. The estimate omits embedding lookups, normalization, activation functions, softmax, optimizer math and communication from the numerator. Their execution time counts. Change `peak_tflops` for different hardware.

## Results

Two pods each ran eight NVIDIA A800-SXM4-80GB GPUs with PyTorch 2.7.0+cu126 and NCCL 2.26.2. The 1,363,716,096-parameter decoder has three blocks, width 6,144 and 48 heads of dimension 128. Each GPU processed 176 sequences of 256 bytes per microbatch. Five microbatches gave 3,604,480 tokens per update. Each job ran three warmup updates, six timed updates and one global save at step nine.

![Integrated throughput of 465,908 tokens per second and split throughput of 465,323.](figures/benchmark.svg)

**Figure 3.** Median global throughput over two runs per layout. The axis starts at zero. The difference of 585 tokens per second is about 0.13% of integrated throughput.

**Table 10.** Performance at batch 176. Time intervals overlap and cannot be added.

| Median of two runs | Integrated | Split |
| --- | ---: | ---: |
| Steady-state MFU | 76.45% | 76.36% |
| MFU range | 76.44–76.46% | 76.33–76.38% |
| Global tokens/s | 465,908 | 465,323 |
| Update time | 7.736 s | 7.746 s |
| Peak allocated per GPU | 54.37 GiB | 54.37 GiB |
| Checkpoint and commit | 21.73 s | 19.75 s |
| Loop with warmup and save | 97.20 s | 92.32 s |
| Slower pod launch to exit | 114.25 s | 110.75 s |

The observed gap was 0.096 percentage points of MFU. We ran integrated, split, split, integrated, with shared compiler caches across trials on each pod. Some CPU checks of earlier snapshots overlapped later jobs. Cache reuse, disk activity and only two trials per variant limit conclusions about startup and checkpoint times. The [raw observations](https://github.com/array2d/kvtorch/blob/main/benchmarks/a800.bench) include all four loss traces.

**Numerical reproducibility.** Across the four runs the largest spread in global mean loss at any update was 0.000020981. Even rerunning the same variant changed the result. The two pods agreed within each run, but separate runs produced different state digests. The first pair differed by at most 0.0045% in per-parameter relative L2 norm. We verified the split inputs against the source bytes. The source of the numerical variation remains unresolved. The default comparison correctly rejects these runs. The command below explicitly uses a post-hoc absolute tolerance of 0.0001 for reporting throughput.

### A second comparison at batch 128

Changing only `batch` to 128 in both configuration files reduced peak allocation to 47.39 GiB per GPU. In [one additional pair](https://github.com/array2d/kvtorch/blob/main/benchmarks/a800-b128.bench), integrated training reached 75.92% MFU and split training reached 75.91%. All nine global losses matched exactly. The four pod snapshots shared a single digest across 136 training fields. This single observation does not guarantee determinism. Each update processed 2,621,440 tokens, so keep this pair separate from the batch 176 results.

## Reproduce the comparison

1. Follow the commands in [14](../tutorial/14-integrated/) and [15](../tutorial/15-split/) on the same two idle machines. Use fresh run directories. Keep the checkpoint schedule, compilation cache policy and hardware fixed. Run one job at a time and reverse the order for the second pair.
2. Verify the global commit and run `tests/inspect_benchmark.py` on each pod. Compare the digests across pods and variants. Keep `KVTORCH_DATA` set so the inspector can check sample IDs and every staged split window against the book. The inspector hashes sorted training field names, dtypes, shapes and bytes, excluding job metadata. It also checks finite tensors, local publication and optimizer steps.
3. Pass the pod 0 logs to the comparison script. It expects fresh runs, matching loss traces and one compiled graph per rank. It recomputes rates and reports medians. A mismatch warrants investigation before comparing performance.

```sh
python3 tests/compare_benchmark.py 14-integrated-01-0.log 15-split-01-0.log
python3 tests/compare_benchmark.py benchmarks/a800-b128.bench
python3 tests/compare_benchmark.py --loss-atol 0.0001 benchmarks/a800.bench
make test-benchmark
```

The input is [Project Gutenberg book 1342](https://www.gutenberg.org/ebooks/1342), verified by SHA-256. Each rank takes consecutive windows of `T + 1` bytes with stride `T`. The last label in one window can be the first input in the next. No two ranks use the same window ID in a microbatch. Later microbatches wrap around the book. This short, wide model and repeated corpus exercise throughput and reproducibility. They provide no evidence of convergence or performance on long-context production models.

---

[5. Implementation and recovery](multinode.md) · [7. Replacing a reference scorer](scorer.md)
