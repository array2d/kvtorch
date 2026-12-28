# A ViT policy with one action per image

The loader divides each 8 × 8 digit grid by 16. A sampler reads the previous publication on the same GPU, samples one class and records its log probability, reward and policy step. Training rejects stale policy steps and weights each reward by the current-to-behavior probability ratio.

Each role can live in its own repository. [dataloader](dataloader/) · [reinforcement_learning](reinforcement_learning/) · [training](training/) · [checkpoint](checkpoint/) · [holder](holder/)

![Local data flow and publication counters](dependencies.svg)

## Two pods with eight GPUs each

Use [UCI Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80) with [config.json](config.json). Follow the [multinode guide](../../docs/multinode.md#prepare-each-machine) to set the environment in each terminal. Set these values for this tutorial and run the download once on each pod.

```sh
t=tutorial/1-ddp-vit
job=trial-opt
root="$PWD/jobs/$job"
python3 "$t/dataloader" --download
```

This example includes its own [coordinator](coordinator/), [pod controller](control/) and [launcher](launch/). Each role can run from a separate checkout.

Run the [coordinator and launchers](../../docs/multinode.md#launch) with those variables. With 16 examples per rank and 2 microbatches per update, the job processes 1,024 distinct examples and commits steps 1 and 2. Use the [global restart procedure](../../docs/multinode.md#resume-and-failure-boundaries) after a pod failure.

## Distributed key tree

Each heading names a local KVSpace. Paths start at `/` in that space. Braces group siblings or mark repeated indices. Every pod receives the job configuration. The archive repeats it under `/checkpoint/config/`. The IP is metadata. Only local ranks appear under the pod's typed ID, indexed by global rank.

The live input ring has four slots. Training and registered GPU storage use two each. `{name}` is a dotted parameter name. Its archive `{path}` expands to typed segments, for example `encoder/layers/encoder_layer_0/mlp/@uint32:0/weight`. `training/published` counts microbatches. The control targets count optimizer steps.

```text
run/space
├── configuration/
│   ├── {accumulation,backend,batch,dataset,lr,seed,steps,tutorial,version}
│   ├── workers_per_pod
│   ├── model/
│   │   └── {hidden_dim,image_size,mlp_dim,num_classes,num_heads,num_layers,patch_size}
│   └── producers/@uint32:{i}
├── control/{checkpointing,committed,ready,requested,saved}
├── job/
│   ├── {job,pod,pods,session}
│   └── restore/{snapshot,step}
└── pod/@uint32:{pod}/
    ├── ip
    └── rank/@uint32:{rank}/{local,loss,published,sample}

run/live/space
├── configuration/
│   ├── {accumulation,batches_per_epoch,compiled,epochs,learning_rate,local_batch}
│   └── {mixed_precision,pod,pods,processes,ring_capacity,seed,shared_device}
├── control/{admitted,paused}
├── dataloader/
│   ├── written
│   └── slot/{slot}/{image,sample,target}
├── device/
│   ├── ready
│   ├── gradient/slot/{slot}/{gradient.{name},metrics}
│   └── model/slot/{slot}/
│       └── {optimizer.{name}.exp_avg,optimizer.{name}.exp_avg_sq,parameter.{name}}
├── model/
│   └── {hidden_dim,image_size,mlp_dim,num_classes,num_heads,num_layers,patch_size}
├── reinforcement_learning/
│   ├── written
│   └── slot/{slot}/{action,behavior_log_probability,policy_step,reward}
└── training/
    ├── published
    └── slot/{slot}/
        ├── {accumulated,consumed,epoch,gradient_present.{name},learning_rate.0}
        └── {optimizer.{name}.step,step}

archive/{snapshot}/space
├── checkpoint/
│   ├── {job,pod,pods,snapshot,step}
│   └── config/{configuration subtree}
└── training/
    ├── published
    └── slot/@uint8:{slot}/
        ├── {accumulated,consumed,epoch,metrics,step}
        ├── gradient/{path}
        ├── gradient_present/{path}
        ├── learning_rate/@uint32:0
        ├── optimizer/{path}/{exp_avg,exp_avg_sq,step}
        └── parameter/{path}
```

## Single-host run

Use the same dataset as the two-pod run. The loader verifies the cached files and shuffles real row IDs with a reproducible seed each epoch. Start a fresh run when switching from an older four-class checkpoint.

Complete the [CUDA build](../../docs/start.md#cuda-build-and-tests) and run from the repository root. The commands share one GPU between two Gloo processes. For two GPUs, omit `--shared-device` to use NCCL. The holder also accepts `--compiled` and `--mixed-precision`.

```sh
roles="$PWD/tutorial/1-ddp-vit"
export KVLANGXVALUE_LIBRARY="$PWD/build/kvlangxvalue/lib"
export KVSPACE_LIBRARY="$PWD/../kvspace/build"
export PYTHONPATH="$PWD:$PWD/../kvspace/bindings/py:$PWD/../kvlangxvalue/bindings/py:$PWD/../deepx-heap-cuda/bindings/py"
export LD_LIBRARY_PATH="$PWD/../deepx-heap-cuda/build:${LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export KVTORCH_DATA="${KVTORCH_DATA:-$HOME/.cache/kvtorch}"
python3 "$roles/dataloader" --download
run=$(mktemp -d)/training
python3 "$roles/holder" "$run" --processes 2 --shared-device &
owner=$!
```

Wait for `device storage ready`. Use the same run directory, environment and visible GPU 0 for all local roles. Across containers, share the mount, locks, user and network namespace.

```sh
python3 "$roles/dataloader" "$run" &
loader=$!
python3 "$roles/reinforcement_learning" "$run" &
sampler=$!
python3 "$roles/checkpoint" "$run" --interval 8 &
archive=$!
python3 -m torch.distributed.run --standalone --nproc-per-node=2 "$roles/training" "$run"
wait "$loader" "$sampler" "$archive"
```

The archiver selects the latest complete publication every eight microbatches and always saves the last one. Wait for `consumed=32` before releasing the holder.

```sh
kill "$owner"
wait "$owner"
```

## Recovery

If the holder still owns valid memory, keep the run directory and restart failed producers or the archiver independently. Restart all training ranks together. Producers continue after their own `written` counter. Training restores the published cursor, model and accumulated gradients.

The archiver can start late. Its own CUDA stream copies read-only views from one publication before advancing the archive counter. Set `--interval 1` to select the newest available publication whenever possible. Slow copies can skip intermediate batches. A partial destination is overwritten on retry.

If the holder exits, open mappings remain usable but new opens of old handles fail. When the archive's `consumed` matches `/training/published`, restart the holder with `--hold-only` in the same directory. The leader rebinds at a batch boundary.

If GPU memory is lost and the archive lags behind, stop the old run. Restore the last complete snapshot in a fresh directory. The archive supplies the execution settings.

```sh
old="$run"
restored=$(mktemp -d)/training
run="$restored"
python3 "$roles/holder" "$run" --resume-from "$old/checkpoint" &
owner=$!
```

After the holder is ready, repeat the producer, checkpoint and training commands. Regenerate input starting at `consumed + 1`. A completed run has no batches left to replay.
