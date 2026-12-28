# JEPA-WM on Wall

Train a world model on two pods, then use a separate planner to guide an agent through a gap in a wall. Compare six saved models on the same 96 evaluation episodes.

## What does the agent learn?

Imagine the goal is straight ahead, across a wall. Moving toward it leads into the wall. Moving sideways first can lead to the opening. How can an agent compare those moves before it takes one?

During training, a frozen DINOv2 ViT-S/14 encoder turns each 224 × 224 image into visual features. Given recent features, the agent’s own position and candidate actions, a six-layer predictor forecasts future features. Training rolls the prediction forward for two steps and compares it with features from the recorded future frames. The learned components are the predictor and the encoder for the agent’s own state.

At evaluation time, the cross-entropy method (CEM) planner samples action sequences. It uses the world model to predict where each sequence would lead in feature space, scores the predictions by distance to the goal features and refines the search around the best candidates. **The planner chooses actions. The model learns to predict their consequences.**

## Planning results

The reported run used training seed 234. Each checkpoint faced 96 episodes with evaluation seed 1 and the upstream Wall planner. Rows are ordered by epoch. Multiply the epoch by 418 to locate its global step. Loss is the mean of the 418 local losses logged by rank 0 in each epoch.

| Epoch | Mean loss | Goals | Success |
|---:|---:|---:|---:|
| 25 | 0.01325 | 79/96 | 82.29% |
| 30 | 0.01158 | 77/96 | 80.21% |
| 35 | 0.01026 | 78/96 | 81.25% |
| **40** | **0.00934** | **80/96** | **83.33%** |
| 45 | 0.00916 | 78/96 | 81.25% |
| 50 | 0.00836 | 77/96 | 80.21% |

**Which snapshot would you keep?** Epoch 50 had the lowest training loss. Epoch 40 reached three more goals on this evaluation. Predicting recorded features accurately and choosing actions that reach a goal measure different things. The three-episode gap alone cannot establish which model generalizes better.

Mean success was **81.42%** across the six snapshots, with a sample standard deviation of **1.22 percentage points**. All six came from one training run. [See the paper’s evaluation protocol](#comparison-with-the-paper) before comparing scores.

## Follow step 16,720 through KVSpace

1. Each dataloader writes batch 16,720 to slot 0 of its four-slot ring and advances `/dataloader/written`. The trainer signals consumption through `/training/published` before the loader can reuse that slot.
2. PyTorch DistributedDataParallel (DDP) synchronizes gradients across 16 ranks. Each trainer updates its mapped parameters and AdamW state and publishes its completed step.
3. Both pods have the same target, 40 × 418 = 16,720, in `/control/requested`. Trainers pause at that boundary. Each pod’s checkpoint worker waits for all local ranks, archives local rank 0’s replica and verifies the snapshot. The coordinator commits the checkpoint across both pods before training continues.
4. After training exits, the evaluator can open that archive, export just `predictor` and `proprio_encoder` weights and run the [upstream planner](https://github.com/facebookresearch/jepa-wms/tree/13cf1d9c7e476f53c17714d2e0f1dc239a883ce0). It needs neither the training processes nor their live GPU allocations.

## Repository and role layout

The role directories can run from independent checkouts. The dataloader, trainer and evaluator import the upstream package from `$JEPAWM_HOME` via `PYTHONPATH`. Upstream source and weights stay outside this repository.

| Role | Responsibility |
|---|---|
| `checkpoint` | Holds live GPU allocations and runs a separate archive worker on each pod |
| `control` | Publishes local configuration and reports checkpoint receipts |
| `coordinator` | Selects global checkpoint targets and records the latest committed manifest |
| `dataloader` | Preprocesses Wall observations and publishes batches to per-rank rings |
| `evaluation` | Exports archived weights and runs the official planner |
| `launch` | Starts the local roles on one pod |
| `training` | Runs the upstream `VideoWM` with DDP and a registered optimizer |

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
export PYTHONPATH="$JEPAWM_HOME:$PWD:$PWD/../kvspace/bindings/py:$PWD/../kvlangxvalue/bindings/py:$PWD/../deepx-heap-cuda/bindings/py"
export KVLANGXVALUE_LIBRARY="$PWD/build/kvlangxvalue/lib"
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

On each pod, local rank 0 publishes the model layout. The checkpoint holder allocates a live replica for **every local rank**. Each trainer maps its own parameters, gradients and AdamW tensors. Global rank 0 writes per-step losses and timings to `losses.csv` in its attempt directory. Its epoch index starts at zero, so epoch 40 in the table corresponds to index 39.

## Resume

Stop both pods. Keep the coordinator directory and both archives. Rerun the coordinator with `--resume` and both launch commands, keeping the job, membership, configuration and data unchanged. The coordinator restores the last committed snapshot; training continues from the next step. The dataloader rebuilds the sampler from the epoch and seed, so sample order is preserved across a resume.

## Evaluation

On pod 0, set `session` to the committed session identifier for epoch 40. Export that snapshot and run the official CEM planning evaluation. This builds the same evaluation configuration as the upstream `build_plan_eval_args` (`wall_L2_cem_sourcerandstate_H6_nas6_ctxt2.yaml`, 96 episodes, seed 1), then starts one process per GPU through `torch.distributed` and calls the official `evals.simu_env_planning.eval.main`.

```sh
session="REPLACE_WITH_COMMITTED_SESSION"
snapshot="$root/pod-0/archive/$session-16720"
python3 "$t/evaluation" "$snapshot" "$root/eval" --episodes 96 --seed 1 \
  --workers 8 --pod 0 --pods 1 --master-host "$host" --master-port 29521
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

Two-node 16-GPU short run: 1 full epoch (418 steps), 2 pods, loss 8.839 → 0.299 (rank reports), both archives identical at the epoch snapshot (same SHA-256 over parameters and optimizer state), about 190 ms of compute per step.

Interrupt and resume: a run stopped at step 101 and resumed from the committed snapshot 101 reproduces the uninterrupted losses for steps 1–103 exactly, with later steps differing by at most `8.8e-3` because BF16 DDP accumulation is not bit-stable across process restarts.

## KVSpace keys

Each pod has a per-rank input ring, a shared run directory, an archive and a model layout.

```text
run/input-{local}
  /configuration/ring_capacity
  /training/published
  /dataloader/written
  /dataloader/slot/{n % ring_capacity}/
    image     bfloat16 [batch, num_frames, 3, 224, 224]
    action    float32  [batch, num_frames, 10]
    proprio   float32  [batch, num_frames, 2]
    state     float32  [batch, num_frames, 2]
    sample    int64    [batch]

run
  /configuration/{...training fields}
  /job/{job,pod,pods,session,restore}
  /control/{checkpointing,requested,saved,committed,ready}
  /pod/@uint32:{pod}/rank/@uint32:{rank}/{local,sample,loss,published}

run/model
  /layout/{path}
  /device/ready

run/replica-{local}
  /live/{parameter,gradient,optimizer}/...

archive/{snapshot}
  /training/published
  /checkpoint/{job,pod,pods,config,snapshot,step}
  /training/slot/@uint8:{step % 2}/
    {step,consumed,accumulated}
    learning_rate/@uint32:0
    parameter/{predictor,proprio_encoder}/...
    gradient/{...}
    gradient_present/{...}
    optimizer/{path}/{step,exp_avg,exp_avg_sq}
```

## Seed 234 results (A800 pods)

Single seed 234, 50 epochs, 16×A800-SXM4-80GB, PyTorch 2.7.0+cu126, NCCL 2.26.2, BF16 autocast, DDP, KVSpace registered state.

The 50 epochs took **4,326 seconds (72.1 minutes, 19.2 GPU-hours)** including 50 global checkpoint commits. This is training wall time. Planning evaluation runs separately. The paper reports 50 minutes on 16 H100 GPUs in Table 6. The hardware differs, so the time difference cannot isolate kvtorch overhead.

| Metric | Reported value |
|---|---:|
| Batches per epoch | 418 |
| Global batch | 128 (8 per GPU) |
| Mean checkpoint pause per step | 1.5–2.4 ms |
| Mean compute per step | 188–191 ms |
| Mean input fetch per step | 3.0–3.1 ms |
| Optimizer steps | 20,900 |
| Peak trainer GPU memory (allocated / reserved) | 8,254 MiB / 9,360 MiB |

Mean loss on rank 0 fell from 0.50018 to 0.06814, 0.04554, 0.03687 and 0.03131 over epochs 1–5. The [planning results](#planning-results) pair later losses with goal counts.

## Comparison with the paper

The local checks below use the **official weights**, evaluated on 96 episodes with seed 1. The paper aggregates the last ten epochs across three training seeds. Rows follow descending paper success rate.

| Model | Paper, Table 2 | Official weights on A800 |
|---|---:|---:|
| JEPA-WM | 78.8% ± 3.9 | 78.13% (75/96) |
| DINO-WM | 64.1% ± 4.6 | 63.54% (61/96) |

The kvtorch run reproduced the training and planning workflow for one seed. Matching the paper’s protocol still requires evaluating epochs 41–44 and 46–49 for seed 234 and training two additional seeds with evaluations at every epoch from 41 through 50. The six-checkpoint mean cannot establish an improvement over the paper.
