# Standalone PyTorch video baseline

Copy this directory to each pod. It needs PyTorch, NumPy and PyAV only. We used Linux, PyTorch 2.7.0+cu126, PyAV 17.0.1 with libx264 and CUDA support, and two pods with eight A800 GPUs each. Use local storage on each pod and allow enough shared memory for the worker queues. See the [comparison](https://array2d.github.io/kvtorch/docs/video.html).

## Prepare once per pod

```sh
unset PYTHONPATH KVSPACE_LIBRARY KVTORCH_DATA
export VIDEO_DATA=/ephstorage/video-data
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TORCHINDUCTOR_COMPILE_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
python3 prepare.py
```

The encoder verifies six public-domain Xiph downloads, then writes three ordinary NumPy arrays to `$VIDEO_DATA/native-xiph-v1`. Existing source files in `$VIDEO_DATA/video` are verified and reused. Compare the printed digest with the other pod and tutorial 17. Run `python3 audit.py` outside training on a free CUDA device to compare 380 CPU and NVDEC clips with the digest from `make test-video-ring`.

## Run once per pod, concurrently

Keep the environment above. Set `MASTER_ADDR` to the address of pod 0, `MASTER_PORT` to a free port, and `NODE_RANK` to 0 or 1. Use the same GPU order on both pods. Use a fresh output directory for each trial.

```sh
mode=nvdec  # or cpu
out="/ephstorage/video-runs/$mode-01/pod-$NODE_RANK"
python3 measure.py torchrun --nnodes=2 --nproc-per-node=8 \
    --node-rank="$NODE_RANK" --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
    train.py "$mode" "$out" --workers 4 --prefetch 1
```

Each rank has one ordered DataLoader. A task contains a complete batch, allowing each worker to decode directly into a packed tensor. Each spawned worker owns a single-threaded codec. CPU batches pass through pinned memory and a nonblocking transfer on the trainer stream. NVDEC workers allocate fresh CUDA tensors and let PyTorch share them through CUDA IPC. Persistent workers stay alive through validation. The trainer waits for a stream event before releasing each batch, as in the ring benchmark.

Rank 0 emits `VIDEO` JSON. Compare cache, ordered sample IDs, loss trace, state and validation metrics across jobs. Local rank 0 writes a full `state.pt` per pod. Rank 0 writes `commit.json` after a distributed barrier. This benchmark assumes a fresh run and healthy ranks. It implements no restart protocol.

## Measurement

Use the same warm compiler caches, thread settings and GPU allocation in all runs. Wrap each tutorial 17 pod launcher with `python3 /path/to/measure.py` too. Leave the coordinator outside that wrapper. Each pod prints a `METRIC` record. Use the greater wall time and sampled memory peaks of the two pods, and sum their child CPU seconds. The monitor needs Linux procfs and `nvidia-smi`. RSS sums count shared pages repeatedly. GPU memory covers all contexts on the busiest device by memory use. Sampled peaks can miss short spikes.

After exit, set `STATE_SHA256` to the digest from the `VIDEO` record. Run `python3 check_snapshot.py "$out/state.pt" "$STATE_SHA256"` separately on both pods to verify the saved fields. To reproduce the published medians from the repository root, run `python3 benchmarks/native_video/report.py benchmarks/video-native-a800.json`.
