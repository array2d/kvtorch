# kvtorch

**kvtorch gives PyTorch training state an address so components can evolve independently.** A reader can open one AdamW tensor without importing the model. A team can replace a live DPO scorer with a cache without changing the trainer.

[When to use KVSpace by model size](docs/adoption.md#when-to-use-kvspace-by-model-size) · [CPU quickstart](docs/start.md) · [Training tutorials](docs/roles.md#training-methods) · [Distributed tasks](tutorial/18-distributed-compute/) · [Memory model](docs/state.md) · [Multi-node training](docs/multinode.md) · [16-GPU benchmark](docs/benchmark.md) · [Video decoding](docs/video.md) · [100B experiment](docs/fsdp.md#the-100b-run)

## Why give training state an address?

A trainer, a rollout worker and a checkpoint writer all need access to model weights. They may live in different repositories, run in different processes and need the weights at different times. **How can they agree on which update is safe to read without importing each other’s code?**

Our starting point was [KVLang](https://kvlang.com/). Its runtime uses [KVSpace](https://github.com/array2d/kvspace) to store data structures, values and thread stacks. KVSpace allocates memory and lets programs locate it by a typed key or by an anchor and a subkey. Two processes can use the same key even when they map the memory at different virtual addresses. [kvlangxvalue](https://github.com/array2d/kvlangxvalue) gives those processes a common way to read typed values, from a learning rate stored as `float64` to the shape and element type of a mapped tensor.

[deepx-infer](https://github.com/array2d/deepx-infer) applies this idea to inference weights, execution plans and session caches. **kvtorch brings it to training**, where values change as the model learns. The writer prepares an update in a spare slot, then publishes it by advancing a counter. A reader sees a complete update and can hold a tensor view until it finishes. The writer waits before reusing that storage.

## Can a world model plan a path through a wall opening?

In [JEPA-WM on Wall](tutorial/18-jepa-wm/), a world model predicts how a move will change the agent’s view. A planner uses those predictions to steer through a gap and stop near the goal. Training on two pods with 16 NVIDIA A800 GPUs took **72.1 minutes for 50 epochs**, including 50 global checkpoint commits.

After training ended, a separate evaluator loaded six archived snapshots on one eight-GPU pod. The planner reached the goal in **80 of 96 episodes at epoch 40** and **79 of 96 at epoch 50**. The team could repeat an evaluation with a different GPU count without restarting training. [Compare the six checkpoints and the epoch 50 rerun](tutorial/18-jepa-wm/#planning-results).

## One training job, separate Python environments

**Inference and training can belong to the same job and use different Python interpreters, virtual environments and PyTorch builds.** In [online distillation](tutorial/6-distill/), a frozen teacher runs inference and publishes logits for the student. In [reinforcement learning](tutorial/7-agent-rl/), a sampler reads a published policy and returns actions, rewards and behavior log probabilities for the trainer.

Suppose a custom inference operator only ships for CPython 3.8. The training team wants CPython 3.12 and a newer PyTorch build for `torch.compile`. Run each role from its own virtual environment. The trainer can upgrade without loading or rebuilding the teacher's operator. Both processes agree on the data they exchange through KVSpace.

The 3.8 example requires a compatible native adapter. The current Python packages have higher minimum versions. See [how to isolate dependencies within one job](docs/roles.md#one-job-multiple-python-environments).

## Run Python work on multiple cores

**Separate processes let one training job run Python code on several CPU cores at once.** On a standard CPython build, each process has its own Global Interpreter Lock (GIL). While the trainer runs Python for batch 12, a loader can prepare batch 13 on another core. Both processes can use the same virtual environment.

The loader can publish a tensor in a KVSpace slot and pass its key and batch number to the trainer. The trainer can read the mapped bytes without serializing the whole batch. The potential gain is higher job throughput. A single Python thread still executes at its usual speed. [The current experiments do not isolate this effect.](docs/roles.md#parallel-python-execution)

## Which training jobs benefit?

Start with the data another process needs. A sub-billion-parameter video model may benefit from a shared input ring. A 70B adapter run may need only the frozen base revision and the small trainable state. For a 100B full training job, estimate how long the slowest pod keeps the other trainers paused.

The [five model-size ranges](docs/adoption.md#when-to-use-kvspace-by-model-size) compare alternatives for input processing, parallel training, checkpointing and recovery. The [storage estimates](docs/adoption.md#estimate-the-bytes-at-stake) separate live memory from archive traffic.

## Read one optimizer tensor

Follow the [CPU setup](docs/start.md#cpu-quickstart) on Linux or macOS to build KVSpace and set the Python paths. From the repository root, start the [Wine Quality quickstart](tutorial/0-quickstart/) and stop after three updates.

```sh
export RUN=$(mktemp -d)/training
python3 tutorial/0-quickstart/training "$RUN" init --steps 8
python3 tutorial/0-quickstart/training "$RUN" train --until 3
```

Open a fresh Python process in the same shell. Read the first moment that AdamW maintains for the weights of layer 0.

```python
import os
from kvtorch.kvspace import connect, published_number
from kvtorch.kvtorch import read_state

with connect(os.environ["RUN"]) as space:
    step = published_number(space, "training")
    key = "optimizer.0.weight.exp_avg"
    moment = read_state(space, "training", [key])[key]
    print(step, moment.shape, moment.dtype)
    # 3 torch.Size([16, 11]) torch.float32
```

Update 3 selects slot 1. The [typed path](docs/state.md#typed-keys-and-values) distinguishes the slot index, the layer index and the field names.

```text
/training/slot/@uint8:1/optimizer/@uint32:0/weight/exp_avg
```

Exit the reader or release its views before continuing with `python3 tutorial/0-quickstart/training "$RUN" train`. The trainer restores the last published state and finishes at step 8.

## Replace a DPO scorer

In [direct preference optimization](tutorial/5-dpo/), a frozen reference model scores the chosen and rejected responses. With fixed inputs and reference weights, a cache can serve those scores by sample ID. The trainer needs the scores in the original batch order regardless of how the scorer produced them.

| Role | Responsibility in this example |
|---|---|
| [Input](tutorial/5-dpo/dataloader/) | Publish sample IDs, images and preference pairs built from Semeion digit labels. |
| [Loss](tutorial/5-dpo/reference/) | Publish both reference log probabilities in input order, then advance `/reference/written`. |
| [Training](tutorial/5-dpo/training/) | Compute the differentiable loss in PyTorch and publish weights, gradients, AdamW state and the input cursor together. |
| [State](tutorial/5-dpo/checkpoint/) | Keep registered GPU memory alive in the [holder](tutorial/5-dpo/holder/) and archive complete updates. |

In the [CPU comparison](docs/scorer.md), live and cached scoring produced identical log probabilities for 32 pairs. The loss and all 20 model fields matched exactly after one update.

To adopt this pattern, choose one boundary in your training loop. Agree on the keys, shapes, dtypes, sample order and publication rule. Give each data key [one writer](docs/state.md#one-writer-per-data-key). Once the trainer uses that contract, each producer can ship independently.

## Recover a complete update

- **One host.** If training stops after microbatch 13 and the holder retains the published GPU state, resume at 14. If GPU memory is lost and the last archive covers batch 8, replay from 9. [Recovery walkthrough](tutorial/1-ddp-vit/README.md#recovery)
- **Multiple pods.** KVSpace manages memory locally. Readers on the same GPU can map registered tensors without copying. Archiving copies them to host memory. Trainers communicate through NCCL. The [coordinator](docs/control.md) exchanges metadata and commits a checkpoint after every pod confirms the same snapshot.

## What we have tested

The [18 training tutorials](docs/roles.md) cover DDP, preference learning, distillation, agent rollouts and FSDP2. Each role directory can run from its own checkout. The [CPU regression suite](docs/start.md#test-more-roles) checks real inputs, role isolation, shard recovery and interrupted checkpoints.

[Distributed compute](tutorial/18-distributed-compute/) runs a Ray-style task graph on two CPU nodes. Tasks share local tensors by KVSpace key. One input travels to the second node, where two tasks reuse it. Only their combined result travels back. The example kills a worker halfway through a write and checks every element after retry.

In a [16-GPU benchmark](docs/benchmark.md), moving input preparation and checkpoint validation into separate processes changed median steady-state MFU from 76.45% to 76.36%. Both versions compiled the same decoder and loss. Inputs were staged before timing. Repeated runs showed small numerical differences. [Choose a layout for development, scaling and operations](docs/integrated-vs-split.md).

In [video restoration](docs/video.md) on 16 A800s with `torch.compile`, decoding 1080p and 2160p H.264 with NVDEC, a C++ decoder fed GPU ring slots directly to trainers at 581–591 clips/s. Native PyTorch with 16 NVDEC DataLoader workers per GPU reached 560–593 clips/s on the same profiles. The C++ ring cut trainer input wait from 50–80 ms to under 1 ms, and both produced identical loss traces and final training states.

In [tutorials 11–13](docs/fsdp.md#one-checkpoint-across-ranks), a storage holder keeps `run/rank-{rank}/space` alive. The tree contains `parameter`, `gradient` and `optimizer/{exp_avg,exp_avg_sq}`. Training checks `/control/checkpointing` before each update. A common target in `/control/requested` freezes all pods at the same step. The checkpoint process alone writes the archive.

In the [100B experiment](docs/fsdp.md#the-100b-run), 16 A800 GPUs across two pods trained a decoder with FSDP2 and CPU offload. Each rank updated and saved its own rows. We verified one optimizer update and a globally committed checkpoint. Sustained throughput, convergence and recovery at that scale remain unverified.
