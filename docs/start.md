<a id="build-and-test-kvtorch"></a>

# A. Artifact and reproduction guide

The artifact separates tests that run on a single host from measurements that require accelerators. Begin with a published optimizer tensor before running the [CUDA build and tests](#cuda-build-and-tests). The [recovery experiment](multinode.md#reproduce-the-recovery-checks) runs on the CPU. The [throughput comparison](benchmark.md#reproduce-the-comparison) requires two eight-GPU pods for the reported configuration.

## CPU quickstart

Start with the [CPU quickstart tutorial](../tutorial/0-quickstart/). After training exits, an independent reader can open a single optimizer tensor without importing the model.

Run from the kvtorch repository root. Use Python 3.10–3.13, Git, CMake, Make, a C compiler and a local filesystem with sparse files. Linux also needs libatomic. These commands assume fresh sibling directories. CPU tests use only the Python bindings of deepx-heap-cuda.

```sh
git clone https://github.com/array2d/kvspace.git ../kvspace
git -C ../kvspace checkout --detach v0.3.46
git clone --branch v0.1.1 https://github.com/array2d/kvlangxvalue.git ../kvlangxvalue
git clone https://github.com/array2d/deepx-heap-cuda.git ../deepx-heap-cuda
git -C ../deepx-heap-cuda checkout --detach 5e50bfb39038f79c76993be9fd1d129467499bfb
bash ../kvspace/ci/deps.sh
python3 -m pip install numpy torch==2.7.1
export KVTORCH_DATA="${KVTORCH_DATA:-$HOME/.cache/kvtorch}"
make build
```

`make build` builds KVSpace and the [kvlangxvalue](https://github.com/array2d/kvlangxvalue) shared library. Use the matching Python bindings on every host.

The CPU trainer downloads UCI Wine Quality on first use and verifies its SHA-256 digest. Keep the cache available for restarts. For offline use, copy the verified `raw/` directory into `$KVTORCH_DATA` first. Missing or invalid data stops training if it cannot be loaded.

In the same shell, run each command as a separate process.

```sh
export KVLANGXVALUE_LIBRARY="$PWD/build/kvlangxvalue/lib"
export KVSPACE_LIBRARY="$PWD/../kvspace/build"
export PYTHONPATH="$PWD:$PWD/../kvspace/bindings/py:$PWD/../kvlangxvalue/bindings/py:$PWD/../deepx-heap-cuda/bindings/py"
run=$(mktemp -d)/training
python3 tutorial/0-quickstart/training "$run" init --steps 8
python3 tutorial/0-quickstart/training "$run" train --until 3
python3 tutorial/0-quickstart/reader "$run" optimizer.0.weight.exp_avg
python3 tutorial/0-quickstart/training "$run" train
python3 tutorial/0-quickstart/reader "$run" step
```

The first read prints `published 3` and the first AdamW moment of layer 0's weight. The last read prints `published 8` and `step tensor(8)`. Run `make test-host` to check the CPU implementation. The host test corrupts the pending weight and terminates before publishing step 4. It checks that step 3 remains readable and compares every field after replay with uninterrupted training.

## Core package

The `kvtorch` wheel contains the [five storage and tensor modules](state.md#implementation). Each training tutorial ships its own executable role directories. Run the quickstart trainer and reader directly. For distributed training, copy just the roles you deploy and point the [launcher](multinode.md#launch) at their paths. The coordinator takes a separate JSON configuration.

## Test more roles

After CPU setup, install `torchvision==0.22.1` and run `make test-cpu` for the full CPU suite. GitHub Actions runs it on pull requests and pushes to `main`. The suite checks the generated control roles, standalone imports, real inputs, host training, frozen weights, shard recovery and loopback Gloo. CUDA and NCCL tests require separate GPU runs.

- `make test-video` checks [video benchmark](video.md) results and trainer parity. The optional `make test-video-ring` uses NVDEC on one GPU.
- `make test-distributed-compute` runs [tutorial 18](../tutorial/18-distributed-compute/) with two local nodes and kills one worker midway through its first output.
- `make test-benchmark` checks the independent engines, token windows and FLOP count on CPU. See the [16-GPU comparison](benchmark.md) to run tutorials 14 and 15.
- `make test-shards` checks the [FSDP2](fsdp.md) archive layout, byte estimates and BF16 update rules on CPU. Tutorials 11–13 use BF16-capable GPUs and NCCL for training.
- `make test-multinode` simulates two pods over loopback with CPU/Gloo. It tests configuration, interrupted saves and recovery from a common checkpoint.
- Install `torchvision==0.22.1` for PyTorch 2.7.1 and run `make test-frozen test-roles` to exercise frozen weights and isolated role repositories.
- With torchvision installed, `make test-inputs` checks real rows, labels and mid-epoch replay for tutorials 1–9 on CPU. It downloads missing datasets.
- Try the [DPO scorer swap](scorer.md) or the [two-pod deployment](multinode.md).

## CUDA build and tests

Use Linux with sparse files, shared mappings, file locks and inotify on a local filesystem. Install CUDA development tools, driver libraries, a C compiler, CMake, libatomic, NumPy and matching CUDA builds of PyTorch and torchvision. The single-GPU tests used Python 3.10, PyTorch 2.7.1, torchvision 0.22.1 and an RTX 2060. Prepare all three sibling repositories and allocator headers as in the [CPU setup](#cpu-quickstart).

```sh
make build device
```

`make test` loads the KVSpace, kvlangxvalue and deepx-heap-cuda Python bindings. To test GPU mapping and revocation separately, run this from the deepx-heap-cuda root.

```sh
LD_LIBRARY_PATH="$PWD/build:$LD_LIBRARY_PATH" PYTHONPATH=bindings/py python3 bindings/py/tests/test_mapping.py
```

Use NCCL with one training process per GPU.

```sh
CUDA_VISIBLE_DEVICES=0,1 make test BACKEND=nccl PROCESSES=2
```

To share a single GPU between two training processes, use Gloo. Compilation and mixed precision are independent options.

```sh
CUDA_VISIBLE_DEVICES=0 make test BACKEND=gloo PROCESSES=2
CUDA_VISIBLE_DEVICES=0 make test BACKEND=gloo PROCESSES=2 COMPILED=1 MIXED_PRECISION=1
```

The test checks the live and archive trees, read-only mappings, full-batch gradients and weight agreement. It interrupts optimizer updates, publication and archive copies. It also restores a batch-5 archive, trains to batch 32 while the checkpoint worker is offline, then restarts the worker and compares the final archive with the reference.

## Scope

The first nine tutorials assume fixed membership, equal partitions, full replicas and gradient synchronization on every microbatch. Registered AdamW supports one dense parameter group. Using `no_sync()`, sharded parameters or optimizers, separate process groups, private state or irreversible external actions requires additional ownership rules. Keep mapping, recovery and publication outside manual CUDA Graph capture.

Replay depends on the compute environment. Changing devices, precision or compilation can change rounding and later samples. Single-GPU tests cover process failure. See the [16-GPU experiments](multinode.md#data-and-results) for distributed coverage.

[Design discussion and early experiments](https://github.com/array2d/kvtorch/issues/1)

## Rebuild the paper figures

The [figure sources](https://github.com/array2d/kvtorch/tree/main/docs/figures) use LaTeX and TikZ. To compile in Overleaf, upload the contents of `docs/figures/` to the project root and select `main.tex` as the main document. Each page contains one drawing. To regenerate the SVG files used in the Markdown chapters, install Tectonic and run from the repository root with Python 3.10 or later.

```sh
python3 -m pip install markdown==3.9 pymupdf==1.26.7
make figures
python3 site/build.py
```

The build compiles `main.tex` into `build/figures/main.pdf` and exports each page under its source name. The website uses the checked-in SVG files. Routine site builds need only Python Markdown.

---

[10. Discussion and conclusion](integrated-vs-split.md)
