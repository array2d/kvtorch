# Video restoration with a shared GPU ring

Can an independently deployed decoder feed PyTorch directly from GPU memory? [Tutorial 16](../tutorial/16-video-python/) runs Python and PyAV inside each trainer. [Tutorial 17](../tutorial/17-video-cpp/) moves decoding into one process per pod. Its C++ threads write GPU batches where the trainers can use them in place. Both use FFmpeg H.264 decoding with NVDEC, the same compiled model and the same checkpoint protocol.

## Measurements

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

These are end-to-end training loop measurements with online decode. Each job ran 1,024 AdamW updates on two pods of eight A800-SXM4-80GB GPUs with PyTorch 2.7.0+cu126. Each rank trained on four eight-frame clips per step. We warmed up for 32 updates, then timed 992 updates, including input waits, forward, backward, NCCL, optimizer and slot release. We rotated the order of the three variants across three rounds. The [nine run records](https://github.com/array2d/kvtorch/blob/main/benchmarks/video-a800.json) include hashes and timing. Run `make test-video` to check them.

- `clips_s` divides 63,488 measured clips by the slowest rank's elapsed training time. `fetch_s` is the maximum cumulative time spent acquiring input on any rank. It includes synchronous decoding in the first variant and waiting for a producer in the other two. These timers can peak on different ranks.
- `launch_s` measures the slower pod from launcher entry until all roles exit, including setup, warmup, the final global checkpoint and evaluation. Download and offline encoding happen once before the trials. Trial runs reused compiler caches.
- NVML reports GPU and decoder activity on different engines. We sampled each physical device every 32 timed steps and averaged 31 samples per GPU. These percentages cannot be added. GPU activity includes all contexts on the device. PyTorch's allocator excludes external decoder and registered ring allocations.

The split variant changes process isolation, language and memory management together. The prefetch control helps estimate the effect of overlap. All variants use KVSpace. This experiment cannot isolate KVSpace's contribution or establish a speedup over native PyTorch without KVSpace.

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
training rank                  map once → slot[n % 2] → compiled model → CUDA event
                 └────────────────── return slot after event ────────────┘
```

For each global rank the decoder owns a CUDA allocation registered through deepx-heap-cuda. KVSpace holds its device handle, dtype and shape. The trainer opens a read-only mapping and checks that its PyTorch storage starts at the mapped address. Each slot is a `uint8[4,9,180,320]` view. Eight planes are decoded inputs and the ninth is the reference. The two slots occupy 4,147,200 bytes per rank.

1. For zero-based batch `n`, the producer waits until `n < consumed + 2`. It packs the pitched decoder surfaces and reference into slot `n % 2`, synchronizes its CUDA work and publishes `n + 1` with release ordering.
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

Follow [16](../tutorial/16-video-python/) and [17](../tutorial/17-video-cpp/) to prepare the data and start a fresh job for each variant. For the third trial, add `"python_prefetch": true` to a copy of 16's configuration and pass it to the coordinator. The C++ role has no PyAV runtime import. It links FFmpeg directly and uses Python to establish the mappings before entering the native thread pool.

## Verify the handoff

With one GPU free and the cache and native decoder prepared, run `make test-video-ring`. The separate audit reads slots back for validation only. It compares Python and C++ GPU output with FFmpeg software decode and the original reference labels. It checks two alternating device addresses, pauses a reader and verifies the final publication and consumption counters. The training runs compare ordered sample IDs, global losses and final state independently.
