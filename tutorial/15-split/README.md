# Split input, training and checkpoint roles

A separate `dataloader` verifies the book once on each pod and writes a typed table of windows for each global rank. After publication the loader exits. Each trainer reads its mapped token bytes directly into GPU memory. Each trainer maps its local replica. The checkpoint process writes the pod archive from the frozen replica on device zero.

Deploy `dataloader`, `training` and `checkpoint` from independent directories with the corresponding launcher overrides. They exchange keys and process readiness markers without importing each other.

The decoder learns to predict the next byte of [Pride and Prejudice](https://www.gutenberg.org/ebooks/1342). PyTorch compiles the decoder and cross-entropy with Inductor. Only the trainers use NCCL. See the [paired benchmark](../../docs/benchmark.md) for timings, the MFU formula and comparison checks.

[Compare the two layouts](../../docs/integrated-vs-split.md) for debugging, experiment scale and operations.

## Run on two pods

Follow [machine setup](../../docs/multinode.md#prepare-each-machine) in every terminal. Use eight BF16 GPUs per pod, a CUDA toolchain for Inductor and at least 32 GiB of free local disk per snapshot. Set `host` to pod 0's reachable address and choose a fresh job name for each repetition. Run the download once per pod.

```sh
t=tutorial/15-split
job=15-split-01
root=/ephstorage/kvtorch-data/runs/$job
python3 "$t/dataloader" --download
```

Start one coordinator on pod 0. The default schedule saves only the final step.

```sh
python3 "$t/coordinator" "$root/control" --host "$host" --job "$job" --pods 2 --config "$t/config.json" --store-timeout 900
```

In separate terminals run one launcher per pod. Set `pod=1` on the second machine.

```sh
pod=0
python3 "$t/launch" "$root/pod-$pod" --roles "$t" --host "$host" --pod "$pod" --ddp "$host:29511" --job "$job" | tee "$job-$pod.log"
python3 tests/inspect_benchmark.py "$root"/pod-"$pod"/attempt-*/run
```

Check for a global checkpoint and matching SHA-256 digests on both pods. For a retry with multiple attempts, pass the exact `run=` path printed by the launcher to the inspector.

## Pausing at a common step

The launcher runs the storage holder as `checkpoint --hold` and starts a separate archive worker. The local training leader publishes parameter shapes and strides. The holder allocates CUDA storage and restores the last globally committed state before the first update. Every trainer reads the boolean `/control/checkpointing` before starting another update. The worker waits for every rank at the same requested step and copies the frozen state to the archive. The controller opens the gate for the next agreed target.

## KVSpace keys

Each pod has its own spaces. Braces mark alternatives or repeated entries. Rank IDs are global. Each rank reports the window IDs from its last microbatch and its local mean loss at the target step.

```text
run
  /configuration/
    {backend,dataset,workers_per_pod,seed,batch,length,width,layers,head_dim}
    {accumulation,warmup,steps,lr,bucket_mb,deterministic,bf16_reduce,peak_tflops}
  /job/
    {job,pod,pods,session}
    restore/{snapshot,step}
  /control/{ready,requested,checkpointing,saved,committed}
  /pod/@uint32:{pod}/
    ip
    rank/@uint32:{global_rank}/{local,sample,loss,published}

run/input (immutable after the input-ready marker)
  /input/rank/@uint32:{global_rank}/
    sample    int64 [steps × accumulation, batch]
    tokens    uint8 [steps × accumulation, batch, length + 1]

run/model
  /layout/{path}    parameter shape and stride
  /device/ready

run/replica-{local}
  /live/{parameter,gradient}/{path}
  /live/optimizer/{path}/{step,exp_avg,exp_avg_sq}

archive/{snapshot}
  /checkpoint/
    {job,pod,pods,snapshot,step}
    config/{configuration fields}
  /training/
    published
    slot/@uint8:{step % 2}/
      {step,consumed,accumulated}
      learning_rate/@uint32:0
      {parameter,gradient,gradient_present}/{path}
      optimizer/{path}/{step,exp_avg,exp_avg_sq}

{path}
  {token,position,norm,head}/weight
  blocks/@uint32:{layer}/{norm,qkv,out,post,up,down}/weight
```

`consumed` counts microbatches per rank. Only one slot exists in each immutable snapshot. A new commit creates a new directory.
