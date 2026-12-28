<a id="run-distributed-tutorials-on-two-pods"></a>

# 5. Implementation and recovery

We consider a fixed group with one controller per pod. The failure experiment simulates two pods on one host and interrupts one checkpoint writer between two target updates. The observable prediction is that a newer local snapshot alone cannot advance the recovery point. If both pods committed step 2 and only pod 0 saved step 4, **both restart from step 2**.

![Two pods communicate with a coordinator and exchange training collectives directly.](figures/multinode.svg)

**Figure 2.** The controller exchanges checkpoint metadata with the coordinator. Trainers exchange gradients through the NVIDIA Collective Communications Library (NCCL). Each pod retains its own archive.

Each pod has its own shared memory. Only [the local controller](../tutorial/5-dpo/control/) talks to the coordinator. It writes the startup configuration and checkpoint targets into local KVSpace. [Control records](control.md) are JSON, capped at 16 KiB each. Training processes manage DDP or FSDP2 directly. Samples, CUDA handles and tensor contents stay off the control channel.

## Resume and failure boundaries

For an existing [two-pod deployment](#launch), stop the old processes. Keep the coordinator directory and each pod's local archives. Repeat the coordinator command with `--resume` and rerun both launch commands. Keep the job, membership, configuration and data unchanged. The launcher creates a fresh attempt. Missing or inconsistent snapshots stop recovery.

1. The coordinator publishes a session ID, membership, configuration and the last committed snapshot. Each pod reports readiness.
2. Each numbered request names a target step and a unique snapshot. Training stops at that boundary.
3. Each checkpoint writer saves the matching publication, closes its local archive and advances `/control/saved`. The local controller acknowledges that exact snapshot.
4. After all matching receipts arrive, the coordinator atomically replaces `latest.json` and publishes the commit. Each pod advances `/control/committed` and acknowledges observation before the next request.

Duplicate identical receipts are safe. Conflicts fail. If the coordinator exits between replacement and notification, the new manifest still governs recovery. Uncommitted snapshots are ignored. Preserve the manifest and every pod's archive on storage that survives the intended failure. Ephemeral scratch space can disappear on pod replacement. The prototype covers process exits. It lacks power-loss guarantees, automatic failover, elastic membership, archive replication and garbage collection.

## Reproduce the recovery checks

After [CPU setup](start.md#cpu-quickstart), run `make test-multinode`. This simulates two pods over loopback with Gloo and independent directories. After step 2, it kills one checkpoint process and requests step 4. Both groups train to 4. The saved steps are 4 and 2. Recovery starts at 2 and reaches step 6 with all 40 fields matching uninterrupted training.

The loopback test uses a dedicated Wine Quality fixture under `tests/fixtures/ddp/`. It keeps the distributed failure protocol separate from the CPU quickstart.

The first replay differed by up to `7.15e-7`. DDP can rebuild gradient buckets after its first backward pass. The stateless MLP now runs one zero-input forward and backward on resume and clears gradients before replay. Applying this to a stateful model would require protecting buffers and random number state. Exact replay depends on the model and environment.

We also stopped the coordinator after the first global commit in the Semeion DPO run. Both pods restarted from that snapshot and continued at microbatch 3. On the first replay, 170 of 270 training fields differed from the uninterrupted run by at most `5.96e-8`. The fixed ViTs now warm up DDP on resume, preserve random number state and clear temporary gradients before training. Replaying the same snapshot then matched all 270 fields byte for byte on both pods. This recovery comparison covers the DPO configuration in the [two-machine environment](#data-and-results) below.

## Data and results

See [FSDP2 and the 100B run](fsdp.md) for tutorials 11–13. The nine DDP configurations below ran on two machines with eight A800 GPUs each, PyTorch 2.7.0 built for CUDA 12.6 and torchvision 0.22.0. Each job completed two optimizer updates and two global checkpoints. Both pods produced identical training field digests at each checkpoint. Every run had finite values and changed weights. These short tests exercise the protocol and do not measure convergence.

**Table 8.** Two-pod vision workloads in tutorial order.

| Tutorial | Dataset key | Available rows | Distinct training samples | Changed parameter tensors | State fields |
|---|---|---:|---:|---:|---:|
| [1 · Policy](../tutorial/1-ddp-vit/) | `opt` | 3,823 | 1,024 | 44 | 270 |
| [2 · GRPO](../tutorial/2-grpo/) | `pen` | 7,494 | 1,024 | 44 | 270 |
| [3 · Supervised](../tutorial/3-finetune/) | `fashion` | 60,000 | 1,024 | 44 | 270 |
| [4 · Low rank](../tutorial/4-qlora/) | `kmnist` | 60,000 | 1,024 | 46 | 282 |
| [5 · DPO](../tutorial/5-dpo/) | `semeion` | 1,593 | 1,024 | 44 | 270 |
| [6 · Distillation](../tutorial/6-distill/) | `mnist` | 60,000 | 1,024 | 44 | 270 |
| [7 · Agent](../tutorial/7-agent-rl/) | `libras` | 360 | 256 | 44 | 270 |
| [8 · Augmentation](../tutorial/8-synthetic-data/) | `k49` | 232,365 | 1,024 | 44 | 270 |
| [9 · Tool observations](../tutorial/9-agent-tool-rl/) | `sat` | 4,435 | 1,024 | 44 | 270 |

One seeded permutation assigns disjoint rows to global ranks and microbatches. The loader rejects jobs that need more distinct rows than the split contains. For 1–9 the three-layer ViT sees 32 × 32 images. Each optimizer step consumes `batch × 16 × accumulation` samples, usually 16 × 16 × 2. Tutorial 7 uses 4 per rank.

## Prepare each machine

Choose a [distributed tutorial](roles.md#training-methods) and use its roles and `config.json` on both machines. Follow the [CUDA build](start.md#cuda-build-and-tests) on Linux. Each default configuration uses eight visible GPUs per pod. Use a trusted private network with bidirectional connectivity for NCCL. This example provides no TCPStore authentication or encryption. The coordinator and the training rendezvous use separate ports on pod 0, 29510 and 29511.

From the repository root, run this in each terminal. Replace the example host with the reachable address of pod 0. Choose a fresh job directory for each experiment. The two pods can use the same path on separate local volumes.

```sh
export KVLANGXVALUE_LIBRARY="$PWD/build/kvlangxvalue/lib"
export KVSPACE_LIBRARY="$PWD/../kvspace/build"
export PYTHONPATH="$PWD:$PWD/../kvspace/bindings/py:$PWD/../kvlangxvalue/bindings/py:$PWD/../deepx-heap-cuda/bindings/py"
export LD_LIBRARY_PATH="$PWD/../deepx-heap-cuda/build:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export KVTORCH_DATA=/ephstorage/kvtorch-data/datasets
host=10.0.0.10
t=tutorial/5-dpo
job=trial-dpo
root="$PWD/jobs/$job"
```

For [video tutorials 16 and 17](video.md), follow their own encoder and decoder setup and launch instructions. [JEPA-WM on Wall](../tutorial/18-jepa-wm/#train-on-two-pods) uses two eight-GPU pods and requests a global checkpoint every 418 steps.

For tutorials 1–9 and 11–15, download and verify the data once. For another tutorial, set `t` and `job` before defining `root`. Use its own download command. Tutorial 8 uses `synthesizer`, tutorial 14 uses `training` and the others use `dataloader`. The [loader](../tutorial/5-dpo/dataloader/__main__.py) checks SHA-256 hashes before decoding files under `$KVTORCH_DATA/raw`. Consult each source for attribution and usage terms.

```sh
python3 "$t/dataloader" --download
```

## Launch

For [benchmarks 14 and 15](benchmark.md), use their launcher commands and omit `--targets` to save once at the end. Verify both pods with `tests/inspect_benchmark.py`.

Start one [coordinator](../tutorial/5-dpo/coordinator/__main__.py) on pod 0.

```sh
python3 "$t/coordinator" "$root/control" --host "$host" --job "$job" \
  --pods 2 --config "$t/config.json" --targets 1 2
```

In a separate terminal on each machine, start the [launcher](../tutorial/5-dpo/launch/__main__.py). Set `pod=1` on the second machine. Use the same `job`, `host` and tutorial in all terminals.

```sh
pod=0
python3 "$t/launch" "$root/pod-$pod" --roles "$t" --host "$host" \
  --job "$job" --pod "$pod" --ddp "$host:29511"
```

Each role can be checked out independently. The launcher starts processes under `--roles`. Override paths with `--control /repos/controller` or options such as `--training /repos/trainer` or `--reference /repos/scorer`. Roles share the local mount and locks. The holder, sampler, archiver and local training leader also need the same visible GPU 0, user and network namespace.

The coordinator prints `global checkpoint=1 pods=2` and then `global checkpoint=2 pods=2`. For interactive control, replace `--targets 1 2` with `--manual` and enter increasing step numbers through the final step. In tutorials 1–9, 11–13 and 15–17, trainers wait before the first step and at each requested boundary. Every pod must acknowledge the same snapshot before any trainer may start the next update. The store timeout defaults to 120 seconds. Override it on the coordinator and both launchers with `--store-timeout`. The launcher defaults to a 180-second total deadline, adjustable with `--timeout`.

## Inspect a run

For [FSDP2 tutorials 11–13](fsdp.md#verify-a-run), inspect each rank separately with `tests/inspect_shards.py`. The following replica comparison applies to tutorials 1–9. Use the exact `run=` directory printed by the launcher. On a fresh run with a single attempt, execute this on both pods.

```sh
python3 tests/inspect_run.py "$root/pod-$pod"/attempt-*/run --dump "$root/keys-$pod.json"
```

The check expects checkpoints at step 1 and the final step. Compare the two printed `hashes` maps. They cover the names, types, shapes and bytes of training fields. Pod IDs and local observations differ by design. The JSON dump lists actual keys for the three spaces shown in each tutorial.

- **Job** settings are replicated locally under `/configuration/`. A pod stores its own ID under `/job/pod`. Control counters track its local view of the protocol.
- **Pod** identity is a typed integer. `/pod/@uint32:{pod}/ip` records the observed address. Set `POD_IP` if hostname lookup gives the wrong address. A new address leaves the logical key stable.
- **Rank** means `pod × workers_per_pod + local_rank`. Each local rank reports its latest sample IDs and loss, then advances its counter. These observations help diagnose missing ranks. Recovery uses the committed snapshot.
- **Training** publishes one full replica per pod in tutorials 1–9. The holder manages registered GPU memory and the archiver copies it to the host. The `live/checkpoint` space seeds device storage. Global recovery uses `archive/{snapshot}`.

---

[4. Distributed commit protocol](control.md) · [6. Evaluation of process separation](benchmark.md)
