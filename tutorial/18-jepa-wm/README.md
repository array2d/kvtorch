# 18 · JEPA-WM on Wall

A reproducible JEPA-WM world model on the Wall environment: the frozen DINOv2 ViT-S/14 encoder, the AdaLN depth-6 predictor with a proprioceptive feature encoder, two-step rollout training, and the official CEM planning evaluation. The upstream model, data pipeline and evaluation live in the external `facebookresearch/jepa-wms` repository. This tutorial shows how kvtorch manages data, training state and planning evaluation around the upstream code.

## Repository and role layout

Roles are independent repositories. The `dataloader`, `training` and `evaluation` roles import the upstream package from `$JEPAWM_HOME` (which must be on `PYTHONPATH`), plus the KVSpace ring buffer and the registered GPU state from `kvtorch`. Upstream source and weights stay out of Git.

| Role | Responsibility |
|---|---|
| `coordinator` | Selects global checkpoint targets and records the latest committed manifest |
| `control` | Local controller: copies configuration into KVSpace and acknowledges checkpoint receipts |
| `launch` | Starts `control`, `dataloader`, `checkpoint` and `training` on one pod |
| `dataloader` | Preprocesses Wall observations once and publishes per-rank batches into KVSpace rings |
| `training` | Runs the official `VideoWM` with DDP and the KVSpace registered optimizer |
| `checkpoint` | Two-slot checkpoint holder and archive worker per pod |
| `evaluation` | Exports predictor and proprio weights from an archived snapshot and runs the official CEM evaluation |

## Prepare each pod

Requirements: eight NVIDIA A800 GPUs per pod, PyTorch 2.7, the official `facebookresearch/jepa-wms` source at commit `13cf1d9c7e476f53c17714d2e0f1dc239a883ce0`, the Wall dataset (`wall_single.zip` from `huggingface.co/datasets/facebook/jepa-wms`), the official DINOv2 ViT-S/14 cache and the upstream Python dependencies (`tensordict`, `gym`, `opencv-python`, `einops`). Use `/ephstorage` on both pods for the data, source and cache.

```sh
t=tutorial/18-jepa-wm
host=10.0.0.10
job=18-jepa-wm-01
root=/ephstorage/jepa-wm/runs/$job
export JEPAWM_HOME=/ephstorage/jepa-wm/src
export JEPAWM_DSET=/ephstorage/jepa-wm/data
export TORCH_HOME=/ephstorage/jepa-wm/torch_hub
export PYTHONPATH="$JEPAWM_HOME:$PWD:$PWD/../kvspace/bindings/py:$PWD/../deepx-heap-cuda/bindings/py"
export KVSPACE_LIBRARY="$PWD/../kvspace/build"
export LD_LIBRARY_PATH="$PWD/../deepx-heap-cuda/build:${LD_LIBRARY_PATH:-}"
```

The DINOv2 cache must contain `$TORCH_HOME/hub/facebookresearch_dinov2_main` (the `dinov2` repo) and `$TORCH_HOME/hub/checkpoints/dinov2_vits14_pretrain.pth`. The training role redirects `torch.hub.load("facebookresearch/dinov2", ...)` to that local copy, so training never contacts the network.

Preprocess the Wall observations once per pod into a memory-mapped BF16 buffer:

```sh
python3 "$t/dataloader" --prepare --config "$t/config.json"
```

This writes `$JEPAWM_DSET/wall_single_bf16_frames.bin` (about 29 GB). Every role reads the same `float32 → uint8`/normalization path as the upstream training transform (`random_horizontal_flip=False`, fixed central crop at scale 1.777, ImageNet mean and std). The file is derived data; keep it under `/ephstorage`.

## Train on two pods

Start the coordinator on pod 0 with a fresh job directory. `--targets` names the global checkpoint steps; pass every epoch boundary to archive each epoch.

```sh
python3 "$t/coordinator" "$root/control" --host "$host" --job "$job" --pods 2 \
  --config "$t/config.json" --store-timeout 900 \
  --targets $(seq 418 418 20900)
```

In separate terminals launch both pods. Use `pod=1` on the second machine.

```sh
pod=0
python3 "$t/launch" "$root/pod-$pod" --roles "$t" --host "$host" --pod "$pod" \
  --ddp "$host:29511" --job "$job"
```

The default configuration is the official Wall reproduction: 16 GPUs, global batch 128 (8 per GPU), 418 batches per epoch, 50 epochs, 20,900 optimizer steps, BF16 autocast, learning rate `5e-4`, AdamW `betas=(0.9, 0.999)` (the official Wall configuration; the paper Table 4 lists 0.995), epsilon `1e-8`, weight decay `1e-7 → 1e-6` cosine schedule, gradient clipping `1.0`, seed `234`, rollout steps `2` with a random prefix. The frozen encoder, predictor and proprioceptive encoder match `init_video_model` from the upstream configuration `configs/vjepa_wm/wall_sweep/wall_4f_fsk5_ask1_r224_vjtranoaug_predAdaLN_ftprop_depth6_repro_2roll_save_2n.yaml`.

The registered optimizer stores the two model slots, two gradient slots and two AdamW moment slots in KVSpace GPU memory on local rank 0; other ranks keep standard replicas and synchronize gradients through DDP/NCCL. `losses.csv` in each attempt directory records per-step loss and fetch/compute/pause times.

## Resume

Stop both pods. Keep the coordinator directory and both archives. Rerun the coordinator with `--resume` and both launch commands, keeping the job, membership, configuration and data unchanged. The coordinator restores the last committed snapshot; training continues from the next step. The dataloader rebuilds the sampler from the epoch and seed, so sample order is preserved across a resume.

## Evaluation

Export a snapshot and run the official CEM planning evaluation. This builds the same evaluation configuration as the upstream `build_plan_eval_args` (`wall_L2_cem_sourcerandstate_H6_nas6_ctxt2.yaml`, 96 episodes, seed 1), then starts one process per GPU through `torch.distributed` and calls the official `evals.simu_env_planning.eval.main`.

```sh
snapshot="$root/pod-0/archive/<session>-<step>"
python3 "$t/evaluation" "$snapshot" "$root/eval" --episodes 96 --seed 1 \
  --workers 8 --pod 0 --pods 1 --master-host "$host" --master-port 29521
python3 "$t/evaluation" "$snapshot" "$root/eval" --episodes 96 --seed 1 \
  --workers 8 --pod 1 --pods 2 --master-host "$host" --master-port 29521
```

Use `--archive` with an archive directory to evaluate every snapshot in order (increasing step). The script skips snapshots whose `eval.csv` already exists. Add `--bfloat16` to wrap the encoder, predictor and proprioceptive encoder in BF16 autocast during evaluation; this is faster but not bit-identical to the official FP32 evaluation and is not the submission protocol.

Each evaluation writes `eval.csv` with `episode_success` under `simu_env_planning/<tag>/epoch-<n>/`. The success rate for an epoch is `episode_success`; the last-ten-epoch mean and standard deviation are computed from those values.

## What was verified

Single-GPU correctness, comparing the upstream `VideoWM` and this tutorial at the same seed and initial weights on one batch (five sampled slices, batch 8):

- data loading: image, action, proprio, state equal bit for bit after the BF16 frame cache; preprocessing full episode vs selected frames max absolute difference `0.0`;
- model initialization: predictor (`17,626,480` parameters) and proprio encoder (`48`) identical;
- encoder output, one-step predictor output, two-step rollout loss and total loss equal bit for bit (`first_loss = 6.749440`, `total_loss = 9.295326`);
- gradients: 94 tensors, maximum absolute difference `5.6e-5`, from BF16 nondeterminism in backward reductions and accumulation order;
- optimizer-updated parameters after one AdamW step: 94 tensors, maximum absolute difference `4.8e-7`.

Two-node 16-GPU short run: 1 full epoch (418 steps), 2 pods, loss 8.839 → 0.299 (rank reports), both archives identical at the epoch snapshot (same SHA-256 over parameters and optimizer state), each epoch about 3.2 minutes of compute at ~190 ms/step.

Interrupt and resume: a run stopped at step 101 and resumed from the committed snapshot 101 reproduces the uninterrupted losses for steps 1–103 exactly, with later steps differing by at most `8.8e-3` because BF16 DDP accumulation is not bit-stable across process restarts.

Official weights on the A800 pods, 96 episodes each: JEPA-WM 78.13% (75/96), DINO-WM 63.54% (61/96).

## KVSpace keys

Each pod has a per-rank input ring, a shared run directory, an archive and a model layout.

```text
run/input-{local}
  /configuration/ring_capacity
  /training/published
  /dataloader/written
  /dataloader/slot/@uint8:{n % ring_capacity}/
    image     bfloat16 [batch, num_frames, 3, 224, 224]
    action    float32  [batch, num_frames, 10]
    proprio   float32  [batch, num_frames, 2]
    state     float32  [batch, num_frames, 2]
    sample    int64    [batch]

run
  /configuration/{...training fields}
  /job/{job,pod,pods,session,restore}
  /control/{checkpointing,requested,saved,committed,ready}
  /model/layout/{path}
  /replica-{local}/live/{parameter,gradient,optimizer}/...
  /pod/@uint32:{pod}/rank/@uint32:{rank}/{local,sample,loss,published}

archive/{snapshot}
  /checkpoint/{job,pod,pods,config,snapshot,step}
  /training/slot/@uint8:{step % 2}/
    {step,consumed,accumulated}
    learning_rate/@uint32:0
    parameter/{predictor,proprio_encoder}/...
    gradient/{...}
    optimizer/{path}/{step,exp_avg,exp_avg_sq}
```
