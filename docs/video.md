# Video restoration with a shared GPU ring

Can an independently deployed decoder feed PyTorch directly from GPU memory? [Tutorial 17](../tutorial/17-video-cpp/) moves decoding into one process per pod. Its C++ threads decode H.264 with FFmpeg NVDEC and write decoded batches into a GPU ring that the trainers borrow in place. The comparison baseline is plain PyTorch: one DDP process per GPU with a `torch.multiprocessing` DataLoader whose workers decode with PyAV and NVDEC. Both sides train the same compiled residual CNN with identical data, loss and optimizer.

## Native PyTorch NVDEC versus the kvtorch C++ ring

**At 1080p and 2160p the C++ ring matched or beat multiprocess PyTorch NVDEC on every profile, while reducing trainer input wait from 50–80 ms to under 1 ms.** Both configurations use GPU decoding (NVDEC) for every clip; the only difference is the input architecture. The native baseline runs one Python DDP process per GPU with 16 persistent spawn DataLoader workers per rank (256 workers in total across 16 GPUs). It runs independently of kvtorch, KVSpace and deepx-heap-cuda. The kvtorch configuration uses tutorial 17 with one decoder process per pod, 32 C++ decode lanes per GPU and a 16-slot KVSpace GPU ring.

Two pods, eight A800-SXM4-80GB GPUs each, PyTorch 2.7.0+cu126, NCCL 2.26.2, BF16 autocast, `torch.compile(backend="inductor", fullgraph=True, dynamic=False)`, width 512, batch 8 per GPU, `warmup=3`, `steps=10` (7 timed steps). Each profile was run three times per variant; numbers are medians.

| Profile | Variant | Clips/s | MFU | Step mean (ms) | Step median (ms) | GPU busy | Input wait (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1080p × 32 frames | kvtorch ring | 587.3 | 57.7% | 217.6 | 216.0 | 78.1% | 0.0003 |
| 1080p × 32 frames | native NVDEC | 588.3 | 57.8% | 226.1 | 227.8 | 76.7% | 0.0636 |
| 1080p × 64 frames | kvtorch ring | 591.2 | 58.1% | 217.1 | 211.1 | 76.2% | 0.0003 |
| 1080p × 64 frames | native NVDEC | 560.5 | 55.0% | 231.9 | 224.5 | 75.3% | 0.0824 |
| 2160p × 32 frames | kvtorch ring | 585.1 | 57.5% | 218.6 | 209.8 | 76.0% | 0.0003 |
| 2160p × 32 frames | native NVDEC | 593.4 | 58.3% | 221.8 | 218.6 | 76.9% | 0.0534 |
| 2160p × 64 frames | kvtorch ring | 581.5 | 57.1% | 219.4 | 209.0 | 77.4% | 0.0003 |
| 2160p × 64 frames | native NVDEC | 581.1 | 57.1% | 228.3 | 222.5 | 77.3% | 0.0516 |

**What to choose.** With NVDEC on both sides, the GPU compute is the bottleneck in both systems (GPU busy around 76–78%). The C++ ring wins on the input side: the trainer's wait for a batch drops to ~0.3 ms cumulative over the timed window, against 50–80 ms for the native DataLoader. That is the architectural difference: the ring decouples production from consumption through KVSpace, and the producer runs in C++ with a configurable number of decode lanes and ring slots. The native baseline needs one Python process per worker to get the same decode concurrency, which costs memory and CPU.

**Why 16 slots and 32 lanes.** With the original two-slot ring and one decode thread per GPU, the 2160p × 64 profile was limited to 164 clips/s: decode threads blocked on the two-slot `consumed` gate while the trainer was still computing. Widening the ring to 16 slots, spreading clips across all rows so lane count is not capped by batch, giving each lane its own CUDA context (matching the separate contexts of DataLoader worker processes) and removing the per-frame stream synchronization raised the same profile to 581–600 clips/s.

### How the comparison works

- **Native NVDEC** workers use PyAV with software fallback disabled. Each worker packs a fresh CUDA tensor and returns it through PyTorch CUDA IPC. Workers remain alive until validation finishes.
- **C++ ring** threads use FFmpeg NVDEC and pack directly into the shared GPU ring. Each lane has an independent CUDA context. Packing is asynchronous on the lane's stream and synchronized once per clip. The trainer borrows a slot by index, passes that view to the compiled model, and releases the slot after a CUDA event confirms the stream has finished using it.

Native ranks spawn one DDP process per GPU; each rank runs 16 DataLoader workers with prefetch factor 1 and one codec thread per worker. The C++ decoder runs one process per pod with 32 lanes per GPU (`decode_threads=32`) and a 16-slot ring (`ring_slots=16`). All runs use warm compiler caches, one Inductor compile thread per rank and one OpenMP thread per process.

All runs in a profile produced identical sample IDs, global loss traces and final training state digests. The ring and native digests match exactly on all four profiles.

### Reading the measurements

Each step latency is the maximum across ranks from input acquisition through the synchronized update. We report the median of each run's percentiles. With 7 timed steps per run the median is close to the steady-state step. Input acquisition sums host wait and submission time on the slowest rank. Since the ring producer runs concurrently with training and the trainer only waits for `published`, its input wait is near zero. The native workers deliver batches through the DataLoader queue, so the trainer can block for the next batch.

Peak device memory is 4,760 MiB per GPU on both sides. GPU busy time is sampled through NVML once per measured step. NVDEC has a separate activity counter and is not included in GPU busy time.

## Dataset and objective

We use two public-domain 4096 × 2160 60 fps 10-bit H.264 excerpts hosted by Xiph (`DrivingPOV`, `Aerial`). Each deployment prepares four profiles per pod with `benchmarks/video_hd/prepare.py`: 1080p and 2160p sources, each closed group of 32 or 64 frames starting with a keyframe and repeated headers, re-encoded with libx264 at CRF 23. The cache stores packet bytes, frame offsets and reference luma planes.

Each clip holds 32 or 64 frames; the model consumes eight evenly spaced luma planes (320 × 180 after the fixed-point crop) and predicts the reference plane. The target is the center frame before the additional H.264 encode. Original WebM compression is already present in the target.

A three-block residual network with width 512 predicts a correction for the reference plane from the eight decoded planes. We report luma PSNR using the global mean squared error on the held-out batch with pixel values scaled to [0, 1]. The network prediction is clipped to this range. Validation uses 64 distinct clips per profile.

## Who owns the GPU memory?

```text
pod-local immutable cache      H.264 packets + offsets + reference frames
                 ↓
decoder process                C++ lanes per GPU → NVDEC → pack into GPU ring slot
                 ↓                                      ↓
local KVSpace                  typed handle + IDs + published / consumed
                 ↓                                      ↓
training rank                  map once → slot[n % ring_slots] → compiled model → CUDA event
                 └────────────────── return slot after event ────────────┘
```

For each global rank the decoder owns a CUDA allocation registered through deepx-heap-cuda. KVSpace holds its device handle, dtype and shape. The trainer opens a read-only mapping and checks that its PyTorch storage starts at the mapped address. Each slot is a `uint8[batch,9,180,320]` view. Eight planes are decoded inputs and the ninth is the reference. With `ring_slots=16` and `batch=8`, the ring occupies 16 × 8 × 9 × 180 × 320 = 66,355,200 bytes per rank. The 320 × 180 Xiph profile keeps the two-slot layout (4,147,200 bytes per rank at batch 4).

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
bash benchmarks/video_hd/build.sh
```

Follow [tutorial 17](../tutorial/17-video-cpp/) to prepare the data and start a fresh job. The C++ role has no PyAV runtime import. It links FFmpeg directly and uses Python to establish the mappings before entering the native thread pool.

## Verify the handoff

With one GPU free and the cache and native decoder prepared, run `make test-video-ring`. The separate audit reads slots back for validation only. It compares Python and C++ GPU output with FFmpeg software decode and the original reference labels. It checks two alternating device addresses, pauses a reader and verifies the final publication and consumption counters. The training runs compare ordered sample IDs, global losses and final state independently.
