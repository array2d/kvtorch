# JEPA-WM on Wall

Train a world model on two pods, then use a separate planner to guide an agent through a gap in a wall. Compare six saved models on the same 96 evaluation episodes.

## Wall replays

Watch the red dot move through the gap. These 96 episodes come from the **epoch 50** checkpoint evaluated on eight GPUs. The simulator counts a success when the agent finishes less than 4.5 units from its goal. The video shows the agent and the wall. The goal position is hidden.

<div id="wall-player"></div>

**Compare two failures.** In episode 3 the agent stays on the left side of the wall. In episode 14 it crosses the gap but finishes too far from the goal.

[Original MP4 files](report/trajectories/) · [Wall training dataset](https://osf.io/bmw48/files/osfstorage/678ac8fff57516fd9edd6046) · [Simulator and success rule](https://github.com/facebookresearch/jepa-wms/blob/13cf1d9c7e476f53c17714d2e0f1dc239a883ce0/evals/simu_env_planning/envs/wall_gym_wrap.py#L60-L66)

## What does the agent learn?

Imagine the goal is straight ahead, across a wall. Moving toward it leads into the wall. Moving sideways first can lead to the opening. How can an agent compare those moves before it takes one?

**Training uses recorded trajectories.** The [Wall dataset loader](https://github.com/facebookresearch/jepa-wms/blob/13cf1d9c7e476f53c17714d2e0f1dc239a883ce0/app/plan_common/datasets/wall_dset.py) reads observations from `wall_single/obses/episode_*.pth` alongside recorded actions and states. A frozen DINOv2 ViT-S/14 encoder turns each 224 × 224 image into features. A six-layer predictor uses recent features, the agent’s own state and actions to predict future features. Training compares a two-step rollout with the recorded future and updates the predictor and the encoder for the agent’s own state.

**Planning tests a new route in the simulator.** The evaluator samples a start and a goal on opposite sides of the wall. In each of 30 rounds, the cross-entropy method (CEM) planner scores 300 candidate six-step action sequences against the goal in feature space. The planner uses the best 10 candidates to refine its sampling distribution.

**Where do the videos come from?** The world model predicts features. The [JEPA-WM evaluator](https://github.com/facebookresearch/jepa-wms/blob/13cf1d9c7e476f53c17714d2e0f1dc239a883ce0/evals/simu_env_planning/planning/plan_evaluator.py#L533-L559) executes the chosen actions in Wall and records the simulator’s observations. Each [replay](https://array2d.github.io/kvtorch/tutorials/18-jepa-wm/#wall-replays) contains 31 frames at 30 frames per second. The success and failure labels come from the simulator.

## Planning results

All six checkpoints came from **one training run with seed 234**. Each row uses one eight-GPU pod, evaluation seed 1 and 96 episodes. Rows follow epoch order. Mean loss covers the 418 steps logged by global rank 0 in that epoch.

| Epoch | Mean loss | Goals | Success |
|---:|---:|---:|---:|
| 25 | 0.01325 | 79/96 | 82.29% |
| 30 | 0.01158 | 77/96 | 80.21% |
| 35 | 0.01026 | 78/96 | 81.25% |
| **40** | **0.00934** | **80/96** | **83.33%** |
| 45 | 0.00915 | 78/96 | 81.25% |
| 50 | 0.00836 | 79/96 | 82.29% |

Mean success was **81.77%** with a sample standard deviation of **1.09 percentage points** across snapshots. Epoch 50 had the lowest training loss among these six, while epoch 40 reached one more goal. That small difference leaves open which model generalizes better. [The paper](#comparison-with-the-paper) also measures variation across training seeds.

**Why are there two scores for epoch 50?** The first evaluation used two pods with 16 GPUs and reached 77/96 goals (80.21%). Reopening the same snapshot on eight GPUs yielded 79 successes and 17 failures, matching the replay labels. The [upstream evaluator](https://github.com/facebookresearch/jepa-wms/blob/13cf1d9c7e476f53c17714d2e0f1dc239a883ce0/evals/simu_env_planning/eval.py#L158-L172) includes the rank in its random seed. Changing the GPU count redistributes episodes across ranks and can change their start and goal positions. Only the eight-GPU rerun enters the table and mean.

## Follow step 16,720 through KVSpace

1. Each dataloader writes batch 16,720 to slot 0 of its four-slot ring and advances `/dataloader/written`. The trainer signals consumption through `/training/published` before the loader can reuse that slot.
2. PyTorch DistributedDataParallel (DDP) synchronizes gradients across 16 ranks. Each trainer updates its mapped parameters and AdamW state and publishes its completed step.
3. Both pods have the same target, 40 × 418 = 16,720, in `/control/requested`. On reaching it, trainers set `/control/checkpointing` and wait before the next update. Each pod’s checkpoint worker waits for every local rank, archives local rank 0’s replica, verifies the snapshot and publishes `/control/saved`.
4. The coordinator commits after both pods report success. The local controllers release the trainers for the next target. At step 16,721, rank 0 spent **326.8 ms** in `next_step`. The checkpoint worker handled the copy while the trainer waited.
5. After training ended, the evaluator reopened the archive for step 16,720 and exported only the `predictor` and `proprio_encoder` weights. The eight-GPU evaluation took about 20 minutes. It needed no live trainer or training GPU allocation.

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

Requirements: eight NVIDIA A800 GPUs per pod, PyTorch 2.7, the official `facebookresearch/jepa-wms` source at commit `13cf1d9c7e476f53c17714d2e0f1dc239a883ce0`, the official DINOv2 ViT-S/14 cache and the upstream Python dependencies (`tensordict`, `gym`, `opencv-python`, `einops`). Use `/ephstorage` on both pods for the data, source and cache.

[Download wall_single.zip (1.67 GB)](https://osf.io/download/49rnx/) from the [DINO-WM project](https://github.com/gaoyuezhou/dino_wm#datasets). Extract the training data so that `$JEPAWM_DSET/wall_single/obses/` contains the recorded episodes.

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

Use `--archive` with an archive directory to evaluate every snapshot in order (increasing step). The script skips snapshots whose `eval.csv` already exists. Give each GPU layout its own output directory when repeating an evaluation. Use the default FP32 setting for the official evaluation protocol. Adding `--bfloat16` enables BF16 autocast for the encoder, predictor and proprioceptive encoder and can change the results.

Each evaluation writes `eval.csv` with `episode_success` under `simu_env_planning/<tag>/epoch-<n>/`. Use one `episode_success` per selected epoch under the same evaluation settings.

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

Global rank 0 recorded 20,900 consecutive steps. The table gives full-run means and medians in execution order.

| Step phase | Mean | Median |
|---|---:|---:|
| Check or wait in `next_step` | 2.52 ms | 1.65 ms |
| Schedule and fetch input | 3.15 ms | 3.07 ms |
| Compute and synchronize | 198.29 ms | 188.59 ms |

**How long does saving interrupt training?** The first step after each of 49 intermediate commits spent a median **345.2 ms** in `next_step` (317.4–602.7 ms). The other 20,851 steps took a median 1.64 ms there. The final commit has no following step. These timings include coordination and waiting for the other ranks, so they cannot isolate the copy time.

**Why is the mean compute time higher than the median?** Epochs 5–7 averaged 346.0, 359.1 and 319.9 ms per step. Across the full run, compute and synchronization totaled 4,144.3 seconds. The phase timers exclude publication and logging. Peak trainer GPU memory was 8,254 MiB allocated and 9,360 MiB reserved.

Mean training loss fell from 0.50018 at epoch 1 to 0.03131 at epoch 5. It reached its minimum of 0.00780 at epoch 49. The six [planning evaluations](#planning-results) did not include epoch 49.

## Comparison with the paper

The local checks below use the **official weights**, evaluated on 96 episodes with seed 1. The paper aggregates the last ten epochs across three training seeds. Rows follow descending paper success rate.

| Model | Paper, Table 2 | Official weights on A800 |
|---|---:|---:|
| JEPA-WM | 78.8% ± 3.9 | 78.13% (75/96) |
| DINO-WM | 64.1% ± 4.6 | 63.54% (61/96) |

The kvtorch run reproduced the training and planning workflow for one seed. Matching the paper’s protocol still requires evaluating epochs 41–44 and 46–49 for seed 234 and training two additional seeds with evaluations at every epoch from 41 through 50. The six-checkpoint mean cannot establish an improvement over the paper.
