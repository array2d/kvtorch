# Video restoration with a shared CUDA ring

One decoder process per pod runs a C++ thread pool per local GPU. Each thread decodes clips with FFmpeg NVDEC and packs an eight-frame clip and a reference plane into a GPU ring of `ring_slots` batch slots (default 16 for HD profiles, 2 for the 320 × 180 Xiph profile). A trainer maps the registered allocation once, borrows a slot by index and passes that view to the compiled model. No decoded batch crosses host memory. The trainer acknowledges the slot after a CUDA event confirms that the stream has finished using it.

The model learns to remove compression artifacts added by a second encode. The target is the fifth frame of an eight-frame clip before H.264 compression. Both inputs and targets use luma only. [See the dataset, measurements and correctness checks](../../docs/video.md).

## Prepare each pod

Follow [machine setup](../../docs/multinode.md#prepare-each-machine). Use Linux with eight NVIDIA GPUs per pod, NVDEC, NVML, CUDA, PyTorch 2.7 and PyAV 17.0.1. The container needs driver capabilities for compute, utility and video. Use the same GPU order for every local role. Set these variables in each terminal, replacing `host` with pod 0's address.

```sh
t=tutorial/17-video-cpp
host=10.0.0.10
job=17-video-cpp-01
root=/ephstorage/kvtorch-data/runs/$job
export KVTORCH_DATA=/ephstorage/kvtorch-data/video-datasets
```

Build the decoder on each machine with a C++17 compiler, CUDA headers and runtime, and FFmpeg 8 development packages discoverable through `pkg-config`. The [comparison](../../docs/video.md#build-against-the-pyav-wheel) describes how to link the exact libraries used by PyAV instead.

```sh
bash "$t/decoder/build.sh"
```

Install the encoder dependencies and prepare the immutable cache once per pod. The command downloads six public-domain [Xiph sequences](https://media.xiph.org/video/derf/), verifies their hashes, decodes VP9 and encodes H.264. If `$KVTORCH_DATA/xiph-v1` already exists from a matching preparation, reuse it or select a new root. Each deployment includes its own preparation code.

```sh
python3 -m pip install av==17.0.1 numpy
python3 "$t/encoder"
```

## Train on two pods

Start the coordinator on pod 0 with a fresh job directory.

```sh
python3 "$t/coordinator" "$root/control" --host "$host" --job "$job" --pods 2 --config "$t/config.json" --store-timeout 900
```

In separate terminals launch both pods. Use `pod=1` on the second machine.

```sh
pod=0
python3 "$t/launch" "$root/pod-$pod" --roles "$t" --host "$host" --pod "$pod" --ddp "$host:29511" --job "$job"
```

The default high-load run uses `torch.compile` with Inductor, 512 channels and 16 clips per GPU. Look for a global commit at step 56, one graph per rank, the `VIDEO` record on pod 0 and a successful exit on both pods. To reproduce the earlier 64-channel trial, use `--config "$t/config-light.json"` with a fresh job. It runs 1,024 steps at four clips per GPU.

Keep `world × batch ≤ 375` to avoid duplicate training clips within an update. For validation, `eval_batch` defaults to `batch` and must satisfy `eval_batch ≤ batch` and `world × eval_batch ≤ 75`. The high-load profile scores four held-out clips per GPU. Padding in the last slot is excluded from PSNR. Set `peak_tflops` to the dense BF16 peak per device for MFU on other hardware.

## Higher-resolution profiles

The same roles decode 1080p and 2160p H.264 sources when the configuration adds `source_height`, `source_frames` (32 or 64) and `dataset` set to `hd-{height}-{frames}`. Caches live under `$KVTORCH_DATA` and are prepared once per pod with `benchmarks/video_hd/prepare.py`. Build `benchmarks/video_hd/build/hd.so` on each pod and point `HD_DECODER_LIBRARY` at it. `decode_threads` sets how many C++ decode lanes each GPU runs; `ring_slots` sets the ring depth. The default ring depth for HD profiles is 16, and the trainer maps slot `n % ring_slots`.

The published 32-lane trial scheduled only eleven batches in sixteen slots. To exercise reuse, run `make test-video-reuse` on one GPU with the CUDA heap library available. For a sustained decoding comparison use 2,000 steps, 32 warmup steps and identical ring depths across producers. Choose a positive lane count dividing the batch size for the PyAV comparison in `benchmarks/video_hd/threaded.py`. The trainer reports `RING` with the mean ready count and empty and full observations before waiting on timed batches across ranks. Reuse counts training batches beyond the first fill per rank, including warmup.

Run `make test-video-compare` on an idle GPU for a separate small-model comparison. After a 200-step native warmup, three trials rotate through local input with PyTorch saves, shared input with PyTorch saves, and shared input with KVSpace saves. Each run performs 2,000 updates and rebuilds the model and optimizer every 200 steps. The check compares final state digests. The timed interval includes serialization and restoration and excludes producer startup. Device memory is sampled at save boundaries and includes other processes. The allocator peak covers the trainer only. This workload uses generated inputs and synchronous saves.

## Pausing at a common step

The launcher runs the storage holder as `checkpoint --hold` and starts a separate archive worker. The local training leader publishes parameter shapes and strides. The holder allocates CUDA storage and restores the last globally committed state before the first update. Every trainer reads the boolean `/control/checkpointing` before starting another update. The worker waits for every rank at the same requested step and copies the frozen state to the archive. The controller opens the gate for the next agreed target.

## KVSpace keys

Braces indicate alternatives and repeated entries. Each pod has a local cache, an attempt directory and an archive.

```text
xiph-v1
  /metadata/{sha256,codec,crf}
  /metadata/sources/{FourPeople,Johnny,KristenAndSara,vidyo1,vidyo3,vidyo4}
  /video/
    packets    uint8 [encoded bytes]
    offsets    int64 [3601]
    target     uint8 [450, 180, 320]

run
  /configuration/{dataset,backend,decoder,workers_per_pod,batch,steps,warmup,width,lr,seed,accumulation}
  /configuration/{eval_batch,peak_tflops,autotune}    high-load profile
  /configuration/{source_height,source_frames,decode_threads,ring_slots}    HD profile
  /job/{job,pod,pods,session}
  /job/restore/{snapshot,step}
  /control/{ready,requested,checkpointing,saved,committed}
  /pod/@uint32:{pod}/ip
  /pod/@uint32:{pod}/rank/@uint32:{global_rank}/{local,sample,loss,published}

run/input
  /input/source/sha256
  /input/rank/@uint32:{global_rank}/
    ids          int64 [remaining steps + 1, batch]
    frames       CUDA handle → uint8 [ring_slots, batch, 9, 180, 320]
    published    uint64 written by the decoder
    consumed     uint64 written by the trainer

run/model
  /layout/{path}    parameter shape and stride
  /device/ready
  /source and /state_sha256    video source and final model digests

run/replica-{local}
  /live/{parameter,gradient}/{path}
  /live/optimizer/{path}/{step,exp_avg,exp_avg_sq}

archive/{snapshot}
  /source/sha256
  /checkpoint/{job,pod,pods,snapshot,step}
  /checkpoint/config/{configuration fields}
  /training/published
  /training/slot/@uint8:{step % 2}/
    {step,consumed,accumulated}
    learning_rate/@uint32:0
    {parameter,gradient,gradient_present}/{path}
    optimizer/{path}/{step,exp_avg,exp_avg_sq}

{path}
  {entry,exit}/{weight,bias}
  blocks/@uint32:{0,1,2}/@uint32:{0,2}/{weight,bias}
```
