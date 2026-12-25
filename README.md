# kvtorch

**Give training state an address so PyTorch components can evolve independently.** [KVSpace](https://github.com/array2d/kvspace) allocates memory that components can address by typed keys.

The idea began in [KVLang](https://kvlang.com/), where KVSpace holds data structures, values and thread stacks. [deepx-infer](https://github.com/array2d/deepx-infer) uses it for inference weights, execution plans and caches. **kvtorch brings the same idea to training.** A separate process can open one AdamW tensor by key without importing the model.

## Replace a DPO scorer

With fixed inputs and reference weights, swap live scoring for a lookup by sample ID. The [trainer](tutorial/5-dpo/) stays unchanged.

| Role | Contract |
|---|---|
| Input | Publish sample IDs, images and preference pairs. |
| Loss | Publish both log probabilities in input order, then advance `/reference/written`. |
| Training | Compute loss and publish weights, gradients, AdamW state and the input cursor together. |
| State | Keep GPU memory alive and archive complete updates. |

[CPU test](docs/scorer.md) · Both scorers matched exactly on 32 pairs, the loss and all 20 model fields after one update.

## Recover together

If training stops after microbatch 13, a surviving holder lets it resume at 14. If GPU memory is lost and the archive covers batch 8, replay from 9.

Readers map registered tensors on the same GPU without copying. Across pods, trainers use NCCL. The coordinator commits a checkpoint once every pod confirms the same step.

[100B on 16 GPUs](docs/fsdp.md) · We verified one FSDP2 update and save with CPU offload.

[CPU quickstart](docs/start.md) · [13 tutorials](docs/roles.md) · [Two pods](docs/multinode.md) · [Memory model](docs/state.md)
