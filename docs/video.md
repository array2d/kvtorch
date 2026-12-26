<a id="video-restoration-with-a-shared-gpu-ring"></a>

# 9. Video decoding into shared memory

The timing tables predate the move to mapped model state in tutorials 16 and 17. Current runs pause at each global target while the archive worker copies a replica. That worker also computes the final model digest and checks local replicas. The trainer exchanges only the digest across pods. Recheck throughput on the revised path before comparing it to the original trials.

Can an independently deployed decoder feed PyTorch directly from GPU memory? [Tutorial 17](../tutorial/17-video-cpp/) moves decoding into one process per pod. Its C++ threads decode H.264 with FFmpeg NVDEC and write decoded batches into a GPU ring that the trainers borrow in place. The native PyTorch baseline uses one data-parallel process per GPU. Its DataLoader workers decode with PyAV and the same hardware decoder. Both sides train the same compiled residual CNN with identical data, loss and optimizer.

## Dataset and objective

We use two public-domain 4096 × 2160 60 fps 10-bit H.264 excerpts hosted by Xiph (`DrivingPOV`, `Aerial`). Each deployment prepares four profiles per pod with `benchmarks/video_hd/prepare.py`: 1080p and 2160p sources, each closed group of 32 or 64 frames starting with a keyframe and repeated headers, re-encoded with libx264 at CRF 23. The cache stores packet bytes, frame offsets and reference luma planes.

Each clip holds 32 or 64 frames; the model consumes eight evenly spaced luma planes (320 × 180 after the fixed-point crop) and predicts the reference plane. The target is the center frame before the additional H.264 encode. Original WebM compression is already present in the target.

A three-block residual network with width 512 predicts a correction for the reference plane from the eight decoded planes. We report luma PSNR using the global mean squared error on the held-out batch with pixel values scaled to [0, 1]. The network prediction is clipped to this range. Validation uses 64 distinct clips per profile.

## Who owns the GPU memory?

![A decoder publishes a packed slot and the trainer returns it after a CUDA event.](figures/video.svg)

**Figure 5.** Lifetime of batch n in a ring of S slots. Publication follows the last producer write. Reuse follows completion of the last consumer read.

For each global rank the decoder owns a CUDA allocation registered through deepx-heap-cuda. KVSpace holds its device handle, dtype and shape. The trainer opens a read-only mapping and checks that its PyTorch storage starts at the mapped address. Each slot is a `uint8[batch,9,180,320]` view. Eight planes are decoded inputs and the ninth is the reference. With `ring_slots=16` and `batch=8`, the ring occupies 16 × 8 × 9 × 180 × 320 = 66,355,200 bytes per rank. The 320 × 180 Xiph profile keeps the two-slot layout (4,147,200 bytes per rank at batch 4).

1. For zero-based batch `n`, the producer waits until `n < consumed + ring_slots`. It packs the pitched decoder surfaces and reference into slot `n % ring_slots`, synchronizes its CUDA work and publishes `n + 1` with release ordering.
2. The trainer waits for `published > n` with acquire ordering and passes the slot view to the model. Normalization is part of model computation. No batch clone, host staging or trainer-side transfer is required.
3. After backward and the update, the trainer waits for a CUDA event on the current stream and advances `consumed`. The producer retains the allocation through the final evaluation acknowledgment. Any added stream that reads the slot must join before acknowledgment.

The producer still packs device surfaces into contiguous GPU storage. The zero-copy claim covers the handoff to the trainer. The two counters have one writer each. They coordinate buffer reuse within the attempt. Global recovery uses the committed step and rebuilds the input sequence in a new ring. KVSpace remains local to each pod.

## Native PyTorch NVDEC versus the kvtorch C++ ring

Both configurations use NVIDIA hardware video decoding (NVDEC) for every clip. They differ in process layout, concurrency, packing and handoff. The native baseline runs one Python DistributedDataParallel (DDP) process per GPU with 16 persistent DataLoader workers started with `spawn` per rank (256 workers across 16 GPUs). It runs independently of kvtorch, KVSpace and deepx-heap-cuda. The kvtorch configuration uses tutorial 17 with one decoder process per pod, 32 C++ decode lanes per GPU and a 16-slot KVSpace GPU ring.

Two pods, eight A800-SXM4-80GB GPUs each, PyTorch 2.7.0+cu126, NCCL 2.26.2, BF16 autocast, `torch.compile(backend="inductor", fullgraph=True, dynamic=False)`, width 512, batch 8 per GPU, `warmup=3`, `steps=10` (7 timed steps). Each profile was run three times per variant; numbers are medians.

### How the comparison works

- **Native NVDEC** workers use PyAV with software fallback disabled. Each worker packs a fresh CUDA tensor and returns it through PyTorch CUDA IPC. Workers remain alive until validation finishes.
- **C++ ring** threads use FFmpeg NVDEC and pack directly into the shared GPU ring. Each lane has an independent CUDA context. Packing is asynchronous on the lane's stream and synchronized once per clip. The trainer borrows a slot by index, passes that view to the compiled model, and releases the slot after a CUDA event confirms the stream has finished using it.

Native ranks spawn one DDP process per GPU; each rank runs 16 DataLoader workers with prefetch factor 1 and one codec thread per worker. The C++ decoder runs one process per pod with 32 lanes per GPU (`decode_threads=32`) and a 16-slot ring (`ring_slots=16`). All runs use warm compiler caches, one Inductor compile thread per rank and one OpenMP thread per process.

All runs in a profile produced identical sample IDs, global loss traces and final training state digests. The ring and native digests match exactly on all four profiles.

### Reading the measurements

Each step latency is the maximum across ranks from input acquisition through the synchronized update. We take the median across runs of each reported statistic. The seven timed steps per run provide little information about tail latency. Input acquisition measures host wait and submission time.

The trainer reported 4,760 MiB on both sides through `torch.cuda.max_memory_allocated()`. This measure excludes allocations in other processes, including decoder contexts and the shared ring. GPU busy time was sampled once per timed step and excludes the separate decode engine. Those samples alone cannot identify the limiting resource.

### Results

**Table 15.** Three-run medians grouped by source resolution and frame count, then ordered by clips per second (descending). Wait sums all seven timed steps on the slowest rank. MFU denotes model FLOP utilization as defined in [Section 6](benchmark.md#mfu-calculation).

| Profile | Variant | Clips/s | MFU | Step mean (ms) | Step median (ms) | GPU busy | Input wait (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1080p × 32 frames | native NVDEC | 588.3 | 57.8% | 226.1 | 227.8 | 76.7% | 0.0636 |
| 1080p × 32 frames | kvtorch ring | 587.3 | 57.7% | 217.6 | 216.0 | 78.1% | 0.0003 |
| 1080p × 64 frames | kvtorch ring | 591.2 | 58.1% | 217.1 | 211.1 | 76.2% | 0.0003 |
| 1080p × 64 frames | native NVDEC | 560.5 | 55.0% | 231.9 | 224.5 | 75.3% | 0.0824 |
| 2160p × 32 frames | native NVDEC | 593.4 | 58.3% | 221.8 | 218.6 | 76.9% | 0.0534 |
| 2160p × 32 frames | kvtorch ring | 585.1 | 57.5% | 218.6 | 209.8 | 76.0% | 0.0003 |
| 2160p × 64 frames | kvtorch ring | 581.5 | 57.1% | 219.4 | 209.0 | 77.4% | 0.0003 |
| 2160p × 64 frames | native NVDEC | 581.1 | 57.1% | 228.3 | 222.5 | 77.3% | 0.0516 |

**Effect size.** Throughput changed by −0.17%, +5.48%, −1.40% and +0.07% relative to native PyTorch in the four profiles, respectively. The largest increase occurred at 1080p with 64 frames. Cumulative acquisition time fell from 51.6–82.4 ms to 0.3 ms. A reduction in host wait need not produce an equal reduction in wall time because other work overlaps input production.

**Limits of the comparison.** The [decoder](../tutorial/17-video-cpp/decoder/__main__.py) schedules ten training batches and one validation batch. Eleven batches fit in sixteen slots. No slot must be reused during the trial. The native loader also has sixteen outstanding prefetch positions. Both designs can therefore prepare the entire schedule ahead of demand. Sustained throughput requires a longer run with repeated slot reuse and observations of `published − consumed`.

A separate synthetic check on one RTX 2060 used two processes and 16 slots for 2,000 batches. The consumer checked every integer after borrowing each slot, including 1,984 reuses. This checks ordering and slot lifetime only. It measures no decoding or training throughput.

An earlier two-slot configuration with one decode thread per GPU reached 164 clips/s at 2160p with 64 frames. The later configuration changed ring depth, scheduling across batches, CUDA contexts and frame synchronization together. The comparison cannot assign the change to ring depth alone.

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

---

[8. Sharded model state](fsdp.md) · [10. Discussion and conclusion](integrated-vs-split.md)
