# kvtorch

**Replace a PyTorch training component without rewriting the trainer.** Data loaders, agents, scorers and checkpoint writers can live in separate repositories. They share typed keys and tensor views through [KVSpace](https://github.com/array2d/kvspace).

## Replace a DPO scorer

Cache reference scores by sample ID for fixed inputs and weights. The [trainer](tutorial/5-dpo/) keeps the same code.

| Role | Contract |
|---|---|
| Input | Publish IDs, images and preference pairs in order. |
| Loss | Publish both log probabilities in that order, then advance `/reference/written`. |
| Training | Compute the differentiable loss and publish weights, gradients, AdamW state and the input cursor together. |
| State | Keep GPU memory alive and archive complete updates. |

In the [CPU experiment](docs/scorer.md), both scorers produced identical scores for 32 pairs, the same loss and identical values for all 20 model fields after one update.

## Recover together

On one host, if a trainer exits after microbatch 13, a surviving holder lets it resume at 14. If GPU memory is lost and the last archive covers batch 8, replay from 9.

On each pod, readers map registered tensors on the same GPU without copying. Archiving copies to host memory. Across pods, trainers use NCCL. The coordinator exchanges only metadata and commits a checkpoint once every pod confirms the same step.

**[100B on 16 GPUs](docs/fsdp.md)** · FSDP2 and CPU offload let each rank update and checkpoint its own rows. We verified one global update and save.

[CPU quickstart](docs/start.md) · [Core package](docs/start.md#core-and-tutorial-packages) · [13 tutorials by role](docs/roles.md) · [Two pods, 16 GPUs](docs/multinode.md) · [Typed keys and tensor lifetime](docs/state.md)
