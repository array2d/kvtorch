# Video restoration with Python and PyAV

Each trainer uses PyAV to drive FFmpeg's H.264 hardware decoder on its own GPU. It wraps CUDA luma planes with DLPack, packs them into a device batch and restores the center frame with a residual CNN. Set `"python_prefetch": true` in a copy of the coordinator config to decode one batch ahead in a Python worker thread. The default path is synchronous.

The model learns to remove compression artifacts added by a second encode. The target is the fifth frame of an eight-frame clip before H.264 compression. Both inputs and targets use luma only. [See the dataset, measurements and correctness checks](../../docs/video.md).

## Prepare each pod

Follow [machine setup](../../docs/multinode.md#prepare-each-machine). Use Linux with eight NVIDIA GPUs per pod, NVDEC, NVML, CUDA, PyTorch 2.7 and PyAV 17.0.1. The container needs driver capabilities for compute, utility and video. Use the same GPU order for every local role. Set these variables in each terminal, replacing `host` with pod 0's address.

```sh
t=tutorial/16-video-python
host=10.0.0.10
job=16-video-python-01
root=/ephstorage/kvtorch-data/runs/$job
export KVTORCH_DATA=/ephstorage/kvtorch-data/video-datasets
```

Install the encoder dependencies and prepare the immutable cache once per pod. The command downloads six public-domain [Xiph sequences](https://media.xiph.org/video/derf/), verifies their hashes, decodes VP9 and encodes H.264. If `$KVTORCH_DATA/xiph-v1` already exists from a matching preparation, reuse it or select a new root. Each deployment includes its own preparation code.

```sh
python3 -m pip install av==17.0.1 numpy
python3 "$t/training/prepare.py"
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
  /configuration/python_prefetch    optional bool
  /configuration/{eval_batch,peak_tflops,autotune}    high-load profile
  /job/{job,pod,pods,session}
  /job/restore/{snapshot,step}
  /control/{ready,requested,checkpointing,saved,committed}
  /pod/@uint32:{pod}/ip
  /pod/@uint32:{pod}/rank/@uint32:{global_rank}/{local,sample,loss,published}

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
