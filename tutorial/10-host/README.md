# Inspect and restart training from host tensors

In distributed mode, each rank predicts red wine quality from 11 standardized features. A GELU network with hidden widths 128 and 64 minimizes squared error. Each local leader publishes a full host replica. The independent checkpoint process archives that replica. The [standalone CPU example](#restart-a-cpu-trainer) also records tensors saved for backward and optional operator traces.

Each role can live in its own repository. [training](training/) · [checkpoint](checkpoint/) · [reader](reader/)

## Two pods with eight GPUs each

Use [UCI Wine Quality](https://archive.ics.uci.edu/dataset/186) with [config.json](config.json). Follow the [multinode guide](../../docs/multinode.md#prepare-each-machine) to set the environment in each terminal. Set these values for this tutorial and run the download once on each pod.

```sh
t=tutorial/10-host
job=trial-wine
root="$PWD/jobs/$job"
python3 "$t/training" --download
```

This example includes its own [coordinator](coordinator/), [pod controller](control/) and [launcher](launch/). Each role can run from a separate checkout.

Run the [coordinator and launchers](../../docs/multinode.md#launch) with those variables. With 32 examples per rank and 1 microbatch per update, the job processes 1,024 distinct examples and commits steps 1 and 2. Use the [global restart procedure](../../docs/multinode.md#resume-and-failure-boundaries) after a pod failure.

## Distributed key tree

Each heading names a local KVSpace. Paths start at `/` in that space. Braces group siblings or mark repeated indices. Every pod receives the job configuration. The archive repeats it under `/checkpoint/config/`. The IP is metadata. Only local ranks appear under the pod's typed ID, indexed by global rank.

```text
run/space
├── configuration/
│   ├── {backend,batch,dataset,features,seed,steps,tutorial,version}
│   ├── workers_per_pod
│   ├── hidden/@uint32:{i}
│   └── optimizer/
│       ├── lr
│       └── betas/@uint32:{i}
├── control/{committed,ready,requested,saved}
├── job/
│   ├── {job,pod,pods,session}
│   └── restore/{snapshot,step}
└── pod/@uint32:{pod}/
    ├── ip
    └── rank/@uint32:{rank}/{local,loss,published,sample}

run/live/space
└── training/
    ├── published
    └── slot/@uint8:{slot}/
        ├── {accumulated,consumed,step}
        ├── gradient/@uint32:{layer}/{bias,weight}
        ├── gradient_present/@uint32:{layer}/{bias,weight}
        ├── learning_rate/@uint32:0
        ├── optimizer/@uint32:{layer}/
        │   ├── bias/{exp_avg,exp_avg_sq,step}
        │   └── weight/{exp_avg,exp_avg_sq,step}
        └── parameter/@uint32:{layer}/{bias,weight}

archive/{snapshot}/space
├── checkpoint/
│   ├── {job,pod,pods,snapshot,step}
│   └── config/{configuration subtree}
└── training/
    ├── published
    └── slot/@uint8:{slot}/
        ├── {accumulated,consumed,step}
        ├── gradient/@uint32:{layer}/{bias,weight}
        ├── gradient_present/@uint32:{layer}/{bias,weight}
        ├── learning_rate/@uint32:0
        ├── optimizer/@uint32:{layer}/
        │   ├── bias/{exp_avg,exp_avg_sq,step}
        │   └── weight/{exp_avg,exp_avg_sq,step}
        └── parameter/@uint32:{layer}/{bias,weight}
```

## Restart a CPU trainer

The standalone CPU model uses BatchNorm and Dropout to predict wine quality from the same 11 features. `training` reads a seeded permutation of verified rows, computes loss, updates the model and publishes. Each run uses distinct rows, so `steps × batch_size` must fit within 1,599 rows. Start a new run for this input layout. `reader` opens a selected field without importing the model. Follow the [CPU setup](../../docs/start.md#cpu-quickstart) on macOS or Linux. You only need the Python bindings of deepx-heap-cuda.

```sh
make build test-host
export KVSPACE_LIBRARY="$PWD/../kvspace/build"
export PYTHONPATH="$PWD:$PWD/../kvspace/bindings/py:$PWD/../deepx-heap-cuda/bindings/py"
trainer="$PWD/tutorial/10-host/training"
reader="$PWD/tutorial/10-host/reader"
run=$(mktemp -d)/training

python3 "$trainer" "$run" init --steps 8 --trace
python3 "$trainer" "$run" train --until 3
python3 "$reader" "$run" saved.0
python3 "$trainer" "$run" train
python3 "$reader" "$run" optimizer.0.weight.exp_avg
python3 "$reader" "$run"
```

Each command starts a fresh process. Set the two paths to independent checkouts if desired. Initialize a new directory once. The second `train` resumes at step 4. The final command lists field names, shapes and dtypes. Omitting `--trace` still preserves tensors needed by backward.

### CPU key tree

```text
run/space
├── configuration/
│   ├── {batch_size,dataset,seed,steps,trace}
│   └── optimizer/
│       ├── {name,learning_rate,epsilon,weight_decay}
│       └── betas/@uint32:{i}
├── model/{features,hidden,dropout}
└── training/
    ├── published
    └── slot/@uint8:{slot}/
        ├── {step,consumed,accumulated,rng,x,target,prediction,loss}
        ├── learning_rate/@uint32:0
        ├── buffer/@uint32:1/{running_mean,running_var,num_batches_tracked}
        ├── parameter/@uint32:{layer}/{weight,bias}
        ├── gradient/@uint32:{layer}/{weight,bias}
        ├── gradient_present/@uint32:{layer}/{weight,bias}
        ├── optimizer/@uint32:{layer}/{weight,bias}/{step,exp_avg,exp_avg_sq}
        ├── saved/@uint32:{i}
        └── op/@uint32:{i}/{operator path}
```

`published % 2` selects the current slot. At step zero, batch, loss and activation fields contain placeholders. Inputs, predictions, loss, saved values and gradients describe the computation just performed. Parameters, buffers, optimizer and RNG describe the state after the update.

At step 3, `optimizer.0.weight.exp_avg` selects `/training/slot/@uint8:1/optimizer/@uint32:0/weight/exp_avg`. Its `attr.langtype` is `[16,11]float32` and the body occupies 704 bytes. The reader maps this field and the loss. The optimizer name is UTF-8 and the two decay coefficients are float64 values under uint32 indices.

### Storage and lifetime

A dry run determines the order, shapes and types for two fixed slots. The writer copies parameters, buffers and AdamW state to the next slot. It uses `load_state_dict(assign=True)` and binds gradients and optimizer tensors in place. Publication follows successful completion. A restart overwrites a failed write from the last complete state.

`saved_tensors_hooks` copies values into `saved.N` during forward and retrieves them by name during backward. Transposed values survive, original strides and aliases may change. Finish the graph inside the write scope. Clone a reader's slice before holding it long term. With tracing, `op` records nonempty eager operator outputs and skips uninitialized allocations. Kernel-private workspace remains invisible.

Use fixed execution paths and nonempty dense tensors. Reinitialize after changes to the model, device or PyTorch version that affect save order. The CPU test covers one writer and process interruption. Two slots retain limited history and give no power-loss guarantee.

### CPU measurements

On Apple Silicon with Python 3.12, PyTorch 2.7.1 and one CPU thread, we warmed up for 10 steps and alternated five 30-step runs per mode. Times are medians of per-run averages. Sizes count tensor bodies in one slot, excluding keys, attributes, allocator overhead and the other slot.

| Mode | Fields | Bytes per slot | Time per step |
|---|---:|---:|---:|
| Default | 61 | 12,378 | 18.03 ms |
| Trace | 165 | 32,118 | 22.51 ms |

Both modes saved 13 tensors for backward totaling 2,848 bytes. Tracing added 104 outputs and 19,740 bytes. Use these figures only for this small CPU model.

`make test-host` compares each step against native PyTorch and checks binding, backward reads, layout mismatches, view lifetime and crash recovery. It corrupts step 4 before publication and verifies that readers still see step 3. After replay to step 8 all 165 fields match the uninterrupted run.
