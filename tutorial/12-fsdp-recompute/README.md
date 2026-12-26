# Recompute activations and store BF16 blocks

FSDP2 divides persistent training state across ranks. Activations still grow with local batch and sequence length. This decoder uses 512-byte windows and non-reentrant activation checkpointing around each Transformer block. Backward reruns block computations to release saved activations earlier.

AdamW accumulates small updates in float32 master weights. Each update refreshes the bfloat16 working weights. The archive keeps the master weights, bfloat16 block gradients and float32 moments.

The storage holder initializes or restores the mapped shards. Training reads `/control/checkpointing` before every step. A false value permits the update. A true value puts the rank to sleep until the controller releases it. Only the checkpoint worker reads the frozen shards and writes the archive. All pods use the same target step. See [offline repartitioning](../../docs/fsdp.md#changing-the-number-of-pods).

This configuration has 19,405,312 parameters. Each rank owns 1,212,832. To isolate recomputation costs, toggle `fsdp.recompute` in a copy of this configuration and use a fresh job with the same sequence length.

## Run on two pods

Use the [environment setup](../../docs/multinode.md#prepare-each-machine) in each terminal. On each pod, download and verify [Jane Austen, *Pride and Prejudice*](https://www.gutenberg.org/ebooks/1342) from Project Gutenberg. The [loader](dataloader/) publishes the file bytes in local KVSpace. The [trainer](training/) predicts the next byte. The [checkpoint worker](checkpoint/) checks every local shard before acknowledging the pod. These three directories can be deployed independently.

```sh
t=tutorial/12-fsdp-recompute
job=trial-austen
root="/ephstorage/kvtorch-data/runs/$job"
python3 "$t/dataloader" --download
python3 "$t/training" --plan "$t/config.json" --pods 2
```

This example includes its own [coordinator](coordinator/), [pod controller](control/) and [launcher](launch/). Each role can run from a separate checkout.

Use these variables with the [coordinator and launcher commands](../../docs/multinode.md#launch). The [default configuration](config.json) uses eight GPUs per pod, four windows of 512 bytes per rank and two optimizer updates. Each checkpoint requires all 16 shards. Inspect the final snapshot on each pod with the launcher's exact `run=` directory.

```sh
python3 tests/inspect_shards.py "$root/pod-$pod"/attempt-*/run --full
```

Compare a rank's digest with the same rank in a replay. Each rank owns different data. To resume, keep both pods' archives and the coordinator manifest, then follow the [restart procedure](../../docs/multinode.md#resume-and-failure-boundaries).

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
