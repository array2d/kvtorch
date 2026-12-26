# Offload FSDP2 shards to train a 100B decoder

Keep sharded weights, gradients and AdamW moments in host memory with `CPUOffloadPolicy`. GPUs run individual blocks in BF16. FSDP2 moves local shards to the GPU for collectives and sends reduced gradients back to the CPU. The CPU performs the optimizer update. This trades host memory bandwidth and transfers for GPU capacity.

The default configuration uses 19,208,704 parameters for a quick restart test. The separate [100B configuration](100b.json) runs one update at full width and depth. See [memory sizing and measured results](../../docs/fsdp.md#the-100b-run) before selecting it.

The storage holder initializes or restores the mapped shards. Training reads `/control/checkpointing` before every step. A false value permits the update. A true value puts the rank to sleep until the controller releases it. Only the checkpoint worker reads the frozen shards and writes the archive. All pods use the same target step. See [offline repartitioning](../../docs/fsdp.md#changing-the-number-of-pods).

## Run on two pods

Use the [environment setup](../../docs/multinode.md#prepare-each-machine) in each terminal. On each pod, download and verify [Mary Shelley, *Frankenstein*](https://www.gutenberg.org/ebooks/84) from Project Gutenberg. The [loader](dataloader/) publishes the file bytes in local KVSpace. The [trainer](training/) predicts the next byte. The [checkpoint worker](checkpoint/) checks every local shard before acknowledging the pod. These three directories can be deployed independently.

```sh
t=tutorial/13-fsdp-offload
job=trial-shelley
root="/ephstorage/kvtorch-data/runs/$job"
python3 "$t/dataloader" --download
python3 "$t/training" --plan "$t/config.json" --pods 2
```

This example includes its own [coordinator](coordinator/), [pod controller](control/) and [launcher](launch/). Each role can run from a separate checkout.

Use these variables with the [coordinator and launcher commands](../../docs/multinode.md#launch). The [default configuration](config.json) uses eight GPUs per pod, four windows of 128 bytes per rank and two optimizer updates. Each checkpoint requires all 16 shards. Inspect the final snapshot on each pod with the launcher's exact `run=` directory.

```sh
python3 tests/inspect_shards.py "$root/pod-$pod"/attempt-*/run --full
```

Compare a rank's digest with the same rank in a replay. Each rank owns different data. To resume, keep both pods' archives and the coordinator manifest, then follow the [restart procedure](../../docs/multinode.md#resume-and-failure-boundaries).

## Run the 100B profile

Check host RAM and storage first. The large profile omits the optional `deterministic` setting. Allow more than 705 GB of free local disk per pod for a single snapshot. Use a new job and the same environment on both machines. This run consumes 8,192 target bytes. It tests whether one update fits in memory.

```sh
job=trial-shelley-100b
root="/ephstorage/kvtorch-data/runs/$job"
python3 "$t/training" --plan "$t/100b.json" --pods 2
```

On pod 0 start the coordinator.

```sh
python3 "$t/coordinator" "$root/control" --host "$host" --job "$job" \
  --pods 2 --config "$t/100b.json" --targets 1 --store-timeout 1500
```

Start a launcher on each pod. Set `pod=1` on the second machine.

```sh
pod=0
python3 "$t/launch" "$root/pod-$pod" --roles "$t" --host "$host" \
  --job "$job" --pod "$pod" --ddp "$host:29511" --store-timeout 1500 --timeout 1750
```

## KVSpace key tree

Each heading identifies a local space. Braces group siblings or denote repeated indices. The tree shows the default configuration. The job configuration is replicated. The current pod stores only its ranks. On this one-dimensional mesh, `{shard}` equals the global rank. `{path}` expands a PyTorch name into typed key segments.

```text
run/space
├── configuration/
│   ├── {version,tutorial,dataset,backend,workers_per_pod,steps,batch,seed,lr}
│   ├── decoder/{width,layers,heads,length}
│   └── fsdp/{recompute,cpu_offload,block_dtype,deterministic}
├── job/
│   ├── {job,session,pod,pods}
│   └── restore/{step,snapshot}
├── control/{ready,requested,checkpointing,saved,committed}
└── pod/@uint32:{pod}/
    ├── ip
    └── rank/@uint32:{rank}/{local,sample,loss,published}

run/input/space
└── input/tokens

run/rank-{rank}/space
├── parameter/{path}/@uint32:{shard}
├── gradient/{path}/@uint32:{shard}
└── optimizer/{exp_avg,exp_avg_sq}/{path}/@uint32:{shard}

archive/{snapshot}/index/space
└── checkpoint/
    ├── {pod,snapshot,step}
    └── ranks/@uint32:{local}

archive/{snapshot}/rank-{rank}/space
├── checkpoint/
│   ├── {job,pod,pods,rank,snapshot,step}
│   └── config/{configuration subtree}
├── layout/{path}/@uint32:{shard}/{shape,start}
├── parameter/{path}/@uint32:{shard}
├── gradient/{path}/@uint32:{shard}
├── optimizer/
│   ├── exp_avg/{path}/@uint32:{shard}
│   └── exp_avg_sq/{path}/@uint32:{shard}
└── training/published
```

For example, `/parameter/blocks/@uint32:0/qkv/weight/@uint32:3` holds rank 3's local weight. The corresponding `layout` records the global shape and starting row. The XValue type describes the local tensor. See [shard ownership and replay](../../docs/fsdp.md#one-checkpoint-across-ranks).
