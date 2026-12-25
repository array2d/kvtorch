# Video restoration with a shared GPU ring

Can an independently deployed decoder feed PyTorch directly from GPU memory? [Tutorial 16](../tutorial/16-video-python/) runs Python and PyAV inside each trainer. [Tutorial 17](../tutorial/17-video-cpp/) moves decoding into one process per pod. Its C++ threads write GPU batches where the trainers can use them in place. Both use FFmpeg H.264 decoding with NVDEC, the same compiled model and the same checkpoint protocol.

## Native PyTorch versus the C++ ring

**With NVDEC on both sides, the C++ ring delivered 2.4% more clips/s than multiprocess PyTorch. CPU DataLoader workers were fastest overall, ahead of the ring by 2.8%.** Both native configurations run one Python DDP process per GPU with four persistent DataLoader subprocesses per rank, 64 workers in total. They run independently of kvtorch, KVSpace and deepx-heap-cuda. The C++ configuration uses tutorial 17 with one decoder process per pod and one native thread per GPU.

| Median of three runs | PyTorch CPU decode | PyTorch NVDEC | kvtorch C++ NVDEC |
| --- | ---: | ---: | ---: |
| Global clips/s | 641.0 | 608.9 | 623.5 |
| Training MFU | 62.95% | 59.79% | 61.23% |
| Timed loop (s) | 19.17 | 20.18 | 19.71 |
| Input acquisition over 48 steps (ms) | 20.9 | 163.0 | 1.8 |
| Step p50 (ms) | 397.9 | 422.8 | 410.1 |
| Step p99 (ms) | 427.5 | 444.6 | 420.4 |
| Final checkpoint (ms) | 177 | 177 | 197 |
| Launcher to exit (s) | 35.49 | 40.30 | 38.51 |
| Aggregate CPU seconds | 999 | 1088 | 871 |
| Peak summed RSS per pod (GiB) | 27.7 | 30.3 | 14.0 |
| Peak device memory per GPU (GiB) | 10.85 | 13.00 | 11.30 |

**What to choose.** On these small 320 × 180 frames, CPU workers kept the model fed while leaving the GPU to training. Start there if spare CPU capacity is available. If the input pipeline must use NVDEC, the C++ ring reduced the number of CUDA producers and let trainers borrow two fixed slots per rank. It also lets an independent team change the decoder without changing the trainer. Measure again for higher resolutions, slower storage or constrained CPU budgets.

### How the comparison works

- **CPU** workers decode H.264 with PyAV. The DataLoader pins the packed batches and the trainer enqueues a nonblocking transfer on its current CUDA stream.
- **NVDEC** workers use PyAV with software fallback disabled. Each worker packs a fresh CUDA tensor and returns it through PyTorch CUDA IPC. Workers remain alive until validation finishes. Both GPU paths avoid a trainer-side batch copy.
- **C++** threads use FFmpeg NVDEC and pack directly into the reusable shared GPU ring. The trainer releases the slot after a CUDA event. Native trainers use the same end-of-step event wait before dropping their batch reference.

Each native worker uses spawn, one codec thread and one prefetched batch. Each task is a whole ordered batch. All runs use the high-load schedule below, warm compiler caches, one Inductor compile thread per rank and one OpenMP thread per process. The pods each had a 120-core CPU quota. We rotated CPU → NVDEC → ring, NVDEC → ring → CPU, then ring → CPU → NVDEC. Throughput in rounds 1 / 2 / 3 was CPU 642.6 / 640.6 / 641.0, NVDEC 608.9 / 608.9 / 607.7, ring 623.5 / 623.3 / 624.4 clips/s. A separate two-worker check with two prefetched batches per worker reached 643.1 clips/s on CPU and 610.0 with NVDEC. The two-worker NVDEC job finished in 37.86 s and used 11.97 GiB per GPU. It finished sooner than the ring median despite lower throughput. Worker count matters for short jobs. Those single runs are excluded from the medians. Early tuning runs with different compiler thread settings are also excluded.

All three systems read identical H.264 bytes, offsets and labels. The native implementation memory-maps NumPy files. Each job finishes with a full snapshot per pod, then validation. Native ranks use `torch.save`, atomic rename and NCCL barriers around a rank-zero commit marker. Tutorial 17 uses its coordinator and KVSpace archives. This measures complete training systems. Isolating KVSpace would require keeping the C++ decoder, ring and synchronization fixed and replacing only the sharing mechanism.

All nine trials and both additional worker checks matched the same cache, ordered IDs, global loss trace and final training state. We reopened all 22 pod snapshots and verified the same digest over 100 fields. Held-out PSNR rose from 28.48 to 28.81 dB. A separate byte-level audit matched 380 clips including targets across CPU, GPU DataLoader workers and the C++ ring.

### Reading the measurements

Each step latency is the maximum across ranks from input acquisition through the synchronized update. We report the median of each run's percentiles. With 48 timed steps per run the interpolated p99 is close to the maximum. Input acquisition sums host wait and submission time on the slowest rank. Asynchronous H2D completion is included in the loop, so fetch time alone understates CPU delivery cost.

Wall time covers the slower pod's launcher process through exit, including startup, warmup, final save, evaluation and teardown. The separately launched ring coordinator is outside the wrapper. CPU seconds sum child resource usage on both pods including monitoring commands. Once per second we sampled each launcher's process tree and total device memory. RSS counts shared mappings repeatedly. GPU memory includes all contexts on the most heavily allocated device. These peaks can miss short spikes.

See the [standalone baseline and commands](https://github.com/array2d/kvtorch/tree/main/benchmarks/native_video) and [raw runs](https://github.com/array2d/kvtorch/blob/main/benchmarks/video-native-a800.json). Run `python3 benchmarks/native_video/report.py benchmarks/video-native-a800.json` to recompute the table.

## Earlier comparisons within kvtorch

The following experiments compare tutorial 16 (synchronous Python or one background prefetch thread per rank) with tutorial 17. All three use KVSpace. Their launcher timers start inside the launcher and differ from the external measurements above.

### High-load training

The default `config.json` in both tutorials uses **16 clips per GPU, 512 channels and 256 clips per update**. Every rank calls `torch.compile(model, backend="inductor", fullgraph=True, dynamic=False)`. The run fails if any trainer records a graph count other than one. The compiled region includes normalization and the residual CNN. The loss, NCCL communication, CUDA ring protocol and optimizer remain outside the model graph.

| Median of three runs | Python synchronous | Python prefetch | C++ GPU ring |
| --- | ---: | ---: | ---: |
| Training MFU | 57.65% | 58.76% | 61.27% |
| Global clips/s | 587.1 | 598.4 | 623.9 |
| Timed loop | 20.93 s | 20.54 s | 19.70 s |
| Input acquisition | 1787.9 ms | 1265.6 ms | 1.9 ms |
| GPU activity | 98.22% | 98.35% | 99.48% |
| Peak PyTorch allocation per GPU | 9.10 GiB | 9.10 GiB | 9.06 GiB |
| Launch to exit | 35.64 s | 35.24 s | 36.44 s |

The C++ ring sustained **6.3% more clips/s than synchronous Python** and **4.3% more than Python prefetch**. MFU rose by 3.61 and 2.51 percentage points respectively. All three implementations kept GPUs busy over 98% of the time. The 1.9 ms measures cumulative input acquisition on the slowest rank across all 48 steps. Decoding can overlap training. The ring almost eliminated the trainer's wait for input, but most of the step was spent computing. Its longer setup outweighed the loop savings in these short jobs. The throughput advantage over synchronous Python narrowed as the workload shifted toward convolution.

All nine trials produced identical sample schedules, loss traces and final state digests. All 18 reopened pod archives matched that same digest over 100 training fields. Held-out PSNR rose from 28.48 to 28.81 dB.

Each trial used the same two eight-GPU A800 pods and BF16 autocast. We rotated C++ → synchronous → prefetch, synchronous → prefetch → C++, then prefetch → C++ → synchronous. Eight warmup updates preceded 48 timed updates (12,288 clips) and one global commit at step 56. We sampled NVML once per measured step. The [nine high-load runs](https://github.com/array2d/kvtorch/blob/main/benchmarks/video-high-a800.json) include the model FLOPs, graph count, validation results and digests. Run `make test-video` to verify both profiles.

### How MFU is estimated

Count dense padded convolution products and treat a multiply-add as two FLOPs. Every convolution computes a forward pass and weight gradient. All but the input convolution also compute an input gradient. The model has an 8-channel input, six hidden 3 × 3 convolutions and one output channel. For hidden width `d` this gives

```text
FLOPs/clip = 2 × 180 × 320 × 9 × [2 × 8d + 3 × (6d² + d)]
MFU        = FLOPs/clip × clips/s ÷ (16 × 312 × 10¹²)
```

At width 512 this is 4,902,322,176,000 FLOPs per clip. The estimate excludes bias, activation, residual, loss and optimizer operations from the numerator. All of those operations, input waits and gradient synchronization count toward elapsed time. Use the dense BF16 peak for `peak_tflops`. GPU busy time measures activity, including kernels unrelated to the model. NVDEC has a separate activity counter.

### Tuning and limits

With batch 16 and the C++ ring, width trials at 128, 256, 384 and 512 reached 26.90%, 52.61%, 57.43% and 61.27% MFU respectively. The widest model delivered the highest MFU in this sweep. Increasing width changes work per clip and reduces clips/s. A separate cuDNN autotuning trial at width 256 gave 52.50% versus 52.61% without it, so we kept autotuning off. The sweep used different step counts and does not compare learning quality.

Training windows and hardware match across implementations within each profile. The profiles differ in width, learning rate, number of updates and batch size. Compare implementations within one profile. We hold validation fixed at 64 distinct clips in both profiles. In the high-load run the producer pads the evaluation slot to its normal size and the trainer scores only the first four entries per rank using a view.

### Light-load training

**The C++ ring sustained 6,013 clips/s. Python prefetch finished the short job fastest.** Choose based on whether sustained throughput, independent deployment or time to finish a short run matters most.

| Median of three runs | Python synchronous | Python prefetch | C++ GPU ring |
| --- | ---: | ---: | ---: |
| Training clips/s | 4,201 | 5,772 | 6,013 |
| Timed loop | 15.11 s | 11.00 s | 10.56 s |
| Input acquisition in timed loop | 9.18 s | 5.67 s | 4.66 s |
| GPU activity | 46.9% | 49.1% | 58.1% |
| Decoder activity | 5.0% | 6.9% | 6.9% |
| Launch to exit | 26.13 s | 22.23 s | 23.93 s |

The C++ ring delivered 43.1% more training clips/s than synchronous Python and 4.2% more than Python prefetch. Prefetch captured most of the gain. The separate process and GPU mappings add setup work. The split job took 1.70 s longer than Python prefetch from launch to exit. We did not profile each startup stage separately.

Held-out PSNR improved from **28.48 dB to 29.21 dB**. All nine jobs had identical sample ID, loss trace and final training state digests. We reopened both pods' final archives for every trial. All 18 snapshots matched the same digest across 100 training fields. The separate ring audit passed on 380 clips, including all 375 training clips.

The following timing details apply to the original `config-light.json` runs with online decode. Each job ran 1,024 AdamW updates on two pods of eight A800-SXM4-80GB GPUs with PyTorch 2.7.0+cu126. Each rank trained on four eight-frame clips per step. We warmed up for 32 updates, then timed 992 updates, including input waits, forward, backward, NCCL, optimizer and slot release. We rotated the order of the three variants across three rounds. The [nine run records](https://github.com/array2d/kvtorch/blob/main/benchmarks/video-a800.json) include hashes and timing. Run `make test-video` to check them.

- `clips_s` divides 63,488 measured clips by the slowest rank's elapsed training time. `fetch_s` is the maximum cumulative time spent acquiring input on any rank. It includes synchronous decoding in the first variant and waiting for a producer in the other two. These timers can peak on different ranks.
- `launch_s` measures the slower pod from launcher entry until all roles exit, including setup, warmup, the final global checkpoint and evaluation. Download and offline encoding happen once before the trials. Trial runs reused compiler caches.
- NVML reports GPU and decoder activity on different engines. We sampled each physical device every 32 timed steps and averaged 31 samples per GPU. These percentages cannot be added. GPU activity includes all contexts on the device. PyTorch's allocator excludes external decoder and registered ring allocations.

## Source and objective

The [Xiph test sequence index](https://media.xiph.org/video/derf/) lists FourPeople, Johnny, KristenAndSara, vidyo1, vidyo3 and vidyo4 as public domain. Each deployment verifies SHA-256 for the six 720p WebM files. We decode 600 frames per source, resize to 320 × 180 and encode again with libx264 at CRF 39. Each closed group of eight frames starts with a keyframe and repeated headers. The cache stores packet bytes, frame offsets and reference luma planes.

The first five sources provide 375 training clips. A deterministic permutation cycles through them. The final 64 distinct clips used for evaluation come from vidyo4, which contributes no training inputs. A three-block residual network predicts a correction for frame five using the eight decoded luma planes. The target is frame five before the additional H.264 encode. Original WebM compression is already present in the target.

We report luma PSNR using the global mean squared error on the held-out batch with pixel values scaled to [0, 1]. The network prediction is clipped to this range. This small corpus repeats many times and covers only a few scenes. Use these numbers to check learning and data delivery. Broader restoration quality requires a larger evaluation set.

## Who owns the GPU memory?

```text
pod-local immutable cache      H.264 packets + offsets + reference frames
                 ↓
decoder process                C++ worker per GPU → NVDEC → pack into GPU slot
                 ↓                                      ↓
local KVSpace                  typed handle + IDs + published / consumed
                 ↓                                      ↓
training rank                  map once → slot[n % ring_slots] → compiled model → CUDA event
                 └────────────────── return slot after event ────────────┘
```

For each global rank the decoder owns a CUDA allocation registered through deepx-heap-cuda. KVSpace holds its device handle, dtype and shape. The trainer opens a read-only mapping and checks that its PyTorch storage starts at the mapped address. Each slot is a `uint8[batch,9,180,320]` view. Eight planes are decoded inputs and the ninth is the reference. The two slots occupy 16,588,800 bytes per rank at batch 16 and 4,147,200 bytes at batch 4. The HD profiles use a deeper ring: `ring_slots` defaults to 16, and each slot layout is the same `uint8[batch,9,180,320]`, so 16 slots at batch 8 take 8,294,400 bytes per rank.

1. For zero-based batch `n`, the producer waits until `n < consumed + ring_slots`. It packs the pitched decoder surfaces and reference into slot `n % ring_slots`, synchronizes its CUDA work and publishes `n + 1` with release ordering.
2. The trainer waits for `published > n` with acquire ordering and passes the slot view to the model. Normalization is part of model computation. No batch clone, host staging or trainer-side transfer is required.
3. After backward and the update, the trainer waits for a CUDA event on the current stream and advances `consumed`. The producer retains the allocation through the final evaluation acknowledgment. Any added stream that reads the slot must join before acknowledgment.

The producer still packs device surfaces into contiguous GPU storage. The zero-copy claim covers the handoff to the trainer. The two counters have one writer each. They coordinate buffer reuse within the attempt. Global recovery uses the committed step and rebuilds the input sequence in a new ring. KVSpace remains local to each pod.

## Build against the PyAV wheel

For the tested Linux environment, install `av==17.0.1` and NumPy in each pod's Python environment. The wheel supplied FFmpeg 8 libraries with NVDEC and libx264. Use the matching FFmpeg headers and a CUDA toolkit with the same device order in all roles. From the repository root on each pod run the following once.

```sh
work=/ephstorage/kvtorch-ffmpeg
mkdir -p "$work"
curl -fL https://codeload.github.com/FFmpeg/FFmpeg/tar.gz/refs/tags/n8.0 -o "$work/ffmpeg.tgz"
tar xf "$work/ffmpeg.tgz" -C "$work"
(cd "$work/FFmpeg-n8.0" && ./configure --disable-all --disable-x86asm --disable-autodetect)
export FFMPEG_HEADERS="$work/FFmpeg-n8.0"
bash tutorial/17-video-cpp/decoder/build.sh
```

Follow [16](../tutorial/16-video-python/) and [17](../tutorial/17-video-cpp/) to prepare the data and start a fresh job for each variant. Use `config.json` for the high-load comparison and `config-light.json` for the earlier input-heavy workload. For the prefetch variant, add `"python_prefetch": true` to a copy of 16's configuration and pass it to the coordinator. The C++ role has no PyAV runtime import. It links FFmpeg directly and uses Python to establish the mappings before entering the native thread pool.

## Verify the handoff

With one GPU free and the cache and native decoder prepared, run `make test-video-ring`. The separate audit reads slots back for validation only. It compares Python and C++ GPU output with FFmpeg software decode and the original reference labels. It checks two alternating device addresses, pauses a reader and verifies the final publication and consumption counters. The training runs compare ordered sample IDs, global losses and final state independently.
