<a id="four-roles-in-a-training-job"></a>

# 2. Execution model

We model a training job as a set of producers and consumers. A producer writes named records. A consumer selects a record by its sample identity and the training publication it depends on. Placing two roles in one process changes the cost of their exchange. It leaves the meaning of a sample and its associated update unchanged.

The [training methods](#training-methods) below apply this model to supervised learning, preference learning and reinforcement learning.

## One job, multiple Python environments

A training job can have one input sequence and one restart point while its processes use independent Python environments. Each process starts its own interpreter and loads the PyTorch build and native operators that it needs. Install each virtual environment (`venv`) with the interpreter selected for that role. Activating a different environment in an already running interpreter cannot change the binary interface of an imported operator.

### Online distillation

In [tutorial 6](../tutorial/6-distill/#distributed-key-tree), the teacher reads a batch, runs frozen weights and publishes `/teacher/slot/{slot}/logits` before advancing `/teacher/written`. The student pairs the logits with the same images in the same order and differentiates only its own loss. Both sides must agree on the teacher weights, class order, shape, data type and meaning of the logits. The student applies the temperature. This example transfers logits through host memory.

For example, a teacher operator may be available only for CPython 3.8. The student team may choose CPython 3.12 or later with a compatible newer PyTorch build to run `torch.compile`. That interpreter choice belongs to this example. The compiler's supported Python versions depend on the PyTorch release.

### Reinforcement learning

In [tutorial 7](../tutorial/7-agent-rl/#distributed-key-tree), the sampler uses the published policy for inference and writes `action`, `reward`, `behavior_log_probability` and `policy_step` under `/reinforcement_learning/slot/{slot}/`. The trainer recomputes probabilities for the recorded actions and updates the policy. It verifies the recorded policy step before using the batch. This exchange runs in both directions. A rollout engine can change its dependencies independently as long as it can still interpret the policy weights and produce records with the same semantics.

### Launch and compatibility

For the single-host examples, choose the interpreter explicitly for each role. The commands below replace the teacher and student commands in tutorial 6 after the holder, loader and checkpoint worker have started. Set `INFERENCE_VENV` and `TRAINING_VENV` to the two environment directories. Both must support their installed packages.

```sh
"$INFERENCE_VENV/bin/python" "$roles/teacher" "$run" &
"$TRAINING_VENV/bin/python" -m torch.distributed.run --standalone --nproc-per-node=2 "$roles/training" "$run"
```

The bundled multi-pod launchers start roles with `sys.executable`. Changing a role's source path alone keeps that interpreter. Use a supervisor that selects the interpreter for each role when deploying separate environments. Keep the ranks of one distributed training group on a consistent training stack.

**Current package limits.** kvtorch requires Python 3.10 or newer. The KVSpace, kvlangxvalue and deepx-heap-cuda Python bindings each require at least 3.9. A 3.8-only operator needs an adapter compatible with that interpreter, for example a native extension using the KVSpace C interface that implements the same publication and slot-reuse rules. The bundled teacher cannot run unchanged on 3.8. This combination has not been tested.

The processes still need compatible storage layouts, access to the same local run directory and locks, and agreement on when a reader may release storage. For shared GPU allocations, they also need compatible driver support and access to the same physical device. A virtual environment isolates Python packages. Host drivers remain shared.

## Parallel Python execution

When CPython enables the Global Interpreter Lock (GIL), only one thread at a time can execute Python bytecode in a given interpreter. Each role running in a separate process has its own lock. Independent roles can use different cores even when launched from the same virtual environment. Many native PyTorch operations already release the lock. Free-threaded CPython builds can also run Python threads in parallel when the GIL is disabled.

Consider a rollout worker that simulates independent environments in Python. Two workers can advance different environments concurrently using the same published policy. Each worker needs an exclusive output slot or key. The trainer must still match each trajectory to the policy that produced it. In [tutorial 7](../tutorial/7-agent-rl/), the sampler waits for the previous training publication. Adding processes cannot remove that dependency. A parallel rollout experiment could split environments within a policy step while preserving the existing policy check.

**What the examples establish.** The [decoder benchmark](benchmark.md) prepares inputs before timing. The [video comparison](video.md) uses multiple DataLoader processes on one side and C++ decoder threads on the other. Neither measures the speedup from running Python bytecode in separate interpreters.

**How to test it.** Run the same Python-heavy workload with one worker, then with multiple threads in one interpreter, then with the same number of worker processes. Keep the CPU budget, native thread counts, input order, policy weights and total work fixed. Use the same KVSpace slots throughout. Compare completed trajectories per second, trainer wait, CPU use by core and end-to-end update time. Check that the same samples and policy steps reach the trainer. To measure the contribution of KVSpace separately, hold the process layout fixed and compare the existing transfer method with mapped slots.

## Units of work

Consider one tool call in a reinforcement learning (RL) rollout. **Input** records what the agent did. **Loss** evaluates the response. **Training** recomputes the action probability under the current policy and backpropagates. **State** keeps enough information to recover, including the response if the call cannot be replayed.

These roles describe responsibilities. One process can serve several roles, and one role can span several repositories.

- **Training** selects matching inputs and scores, runs forward and backward, accumulates gradients and updates parameters. Training owns publication. Each FSDP rank publishes its own shard. In the GPU vision tutorials that counts microbatches. The `step` field counts optimizer updates.
- **Input** produces examples, preference pairs or trajectories. Loaders read datasets, inference workers sample candidates and agents record actions, observations and the behavior policy version.
- **Loss** defines the objective. Detached outputs such as teacher logits, rewards, reference scores and offline advantages can come from independent workers. Differentiable terms stay in the trainer's autograd graph. Publishing a loss scalar alone cannot transport that graph to another process.
- **State** manages storage lifetime and recovery. The `holder` initializes the layout and holds registered GPU memory. The `checkpoint` process archives complete publications. In a cluster, a coordinator commits one snapshot across all pods.

## Process and repository boundaries

The deployment can assign a data loader, a trainer, an agent and a checkpoint writer to four different repositories. An agent can produce both a trajectory and its reward. A trainer can own the differentiable part of the loss. The checkpoint writer consumes a completed publication. For each key the contract specifies a writer, a tensor layout, the sample or step it belongs to, and the last reader that must release it.

A data-parallel training process has a **rank**, its position in a fixed group. DistributedDataParallel (DDP) keeps one model replica per rank. Fully Sharded Data Parallel (FSDP2) partitions parameters. A **pod** groups local processes that share an allocation domain. A worker on another host must obtain the bytes through a transport.

[Distributed compute](../tutorial/18-distributed-compute/) separates identity from placement on two hosts. Two tasks on the receiving host reuse the same local copy of an input. A failed producer can repeat a pure operation because downstream tasks wait for the writer to exit successfully. Section 10 discusses why the same rule needs refinement for agents with external effects.

## Training methods

The first eighteen rows link to runnable examples. Start with the CPU quickstart. The other seventeen support [multinode training](multinode.md). The remaining rows sketch extensions. All vision archives include progress, weights, gradients and optimizer state. The last column highlights method-specific requirements.

**Table 3.** Role assignments. Implemented workloads appear in tutorial order, followed by proposed extensions in alphabetical order.

| Method | Training | Input | Loss | State |
|---|---|---|---|---|
| [0 · CPU quickstart](../tutorial/0-quickstart/) | Train a small regression model | 11 standardized wine features | Mean squared error | Read an AdamW moment and resume from published CPU tensors |
| [1 · DDP ViT policy](../tutorial/1-ddp-vit/) | Update replicated policy | Images, sampled actions, old log probabilities | Classification reward weighted by policy ratio | Check policy step and recover partial accumulation |
| [2 · GRPO](../tutorial/2-grpo/) | Recompute action probabilities | Group of samples per image | Normalize rewards within groups, clip ratios | Replay whole groups using seed, group size and policy version |
| [3 · Supervised fine-tuning](../tutorial/3-finetune/) | Update all classifier parameters | Labeled images | Cross-entropy | Seed, epoch and batch order |
| [4 · Low-rank branch](../tutorial/4-qlora/) | Update base and adapter | Labeled images | Cross-entropy | Full model and low-rank head |
| [5 · DPO](../tutorial/5-dpo/) | Update policy | Chosen and rejected labels | Frozen reference scores and relative preference loss | Keep original reference under `/frozen/` |
| [6 · Distillation](../tutorial/6-distill/) | Update student | Images | Teacher logits and temperature-scaled KL | Frozen teacher weights |
| [7 · Agent RL](../tutorial/7-agent-rl/) | Evaluate actions over time | Simulated repeated actions | Discounted rewards and clipped group objective | Horizon, seed and policy version |
| [8 · Data augmentation](../tutorial/8-synthetic-data/) | Update classifier | Augmented Kuzushiji-49 images | Cross-entropy | Noise scale, seed and batch |
| [9 · Agent with tools](../tutorial/9-agent-tool-rl/) | Update policy without conditioning on observations | Simulated tool observations | Discounted action rewards | Ring holds observations. External calls would need a durable log |
| [11 · FSDP2](../tutorial/11-fsdp/) | Update local rows of a decoder | Disjoint windows of *Alice* | Next-byte cross-entropy | Every rank saves its own shard |
| [12 · FSDP2 with recomputation](../tutorial/12-fsdp-recompute/) | Recompute blocks in backward | Longer windows of *Pride and Prejudice* | Next-byte cross-entropy | BF16 block weights and gradients, FP32 moments |
| [13 · FSDP2 with offload](../tutorial/13-fsdp-offload/) | Compute on GPU and update on CPU | Windows of *Frankenstein* | Next-byte cross-entropy | Validate all local shards and commit across pods, including the [100B run](fsdp.md) |
| [14 · Integrated benchmark](../tutorial/14-integrated/) | Compiled DDP decoder | Trainers build windows of *Pride and Prejudice* | Compiled next-byte cross-entropy | Local rank zero writes and accepts a replica |
| [15 · Split benchmark](../tutorial/15-split/) | Same compiled DDP decoder | One loader publishes typed windows per pod | Same compiled loss | A separate process validates and accepts the replica |
| [16 · Video in Python](../tutorial/16-video-python/) | Compiled residual CNN with DDP | PyAV and NVDEC inside the trainer, optional prefetch | Luma reconstruction MSE | Rebuild the sample schedule from step and source digest |
| [17 · Video in C++](../tutorial/17-video-cpp/) | Same CNN consuming mapped slots | Independent C++ NVDEC threads | Same luma objective | GPU ring ownership, CUDA completion and global snapshots |
| [18 · JEPA-WM on Wall](../tutorial/18-jepa-wm/) | Predict future visual features over two steps | Frames, actions and proprioception | Distance to frozen encoder features | Export the predictor and proprioceptive encoder from an epoch snapshot for planning |
| Diffusion | Update denoiser | Samples, conditioning, noise and timesteps | Noise or velocity error | Schedule, RNG and moving average |
| GAN | Alternate generator and discriminator | Real samples and latent variables | Adversarial objectives | Both models, optimizers and update phase |
| Instruction tuning or multimodal SFT | Update model or projector | Conversations, media, masks | Target tokens only | Templates, tokenizer, encoders and cursor |
| Language model pretraining | Update language model | Tokenized and packed shards | Next-token cross-entropy | Shard cursor, partial sequences and LR schedule |
| LoRA or QLoRA | Update adapters only | Supervision or preference pairs | SFT, DPO or another objective | Base version, quantization, adapters and optimizer |
| Off-policy RL | Update actor and critic | Environment and replay samples | Temporal difference and policy objectives | Replay priorities, target networks and environment |
| Online preference learning | Update policy from new pairs | Versioned candidates | Judge rankings and preference loss | Judge version, deduplication and pair receipts |
| PPO, RLHF or RLAIF | Update policy and critic | Trajectories, old probabilities and values | Advantages, clipped policy, value loss and KL | Policy, critic, reference and rollout cursor |
| Reward modeling | Update scorer | Human or AI rankings | Pairwise ranking or regression | Label version and score normalization |
| Self-supervised or contrastive | Update encoder | Augmented views or image-text pairs | Contrastive or masked prediction | Negative queue, momentum encoder and sampler |

## Deploy roles independently

Each numbered tutorial is a collection of independent repositories. Copy a role directory anywhere. Roles use kvtorch, KVSpace, PyTorch and their own runtime dependencies. Each role owns its implementation, including any data decoding, control protocol or shard validation it needs. This intentional duplication lets teams release roles independently. No role imports another role or tutorial.

Maintain the control protocol, coordinator and pod controller in `tools/control_plane/`. Run `make sync-control` after editing those sources and commit the generated entry points. `make check-control` detects missing or changed copies without rewriting files. Deploy only the role directory. Neither the generator nor its sources are needed at runtime.

The core library runs without the tutorials. Arrows in the diagrams represent runtime data flow. Run `make test-roles` to check core and role isolation and exercise separate CPU trainer and reader deployments.

The boundary works when producers agree on keys, types, meanings, order and publication timing. Changing a data source affects Input. Replacing a frozen model with cached scores affects Loss. Changing archive frequency affects State. Revisit Training when the objective, update rule or input semantics change.

For DPO and distillation, retain the original frozen model in both the live space and the archive. A legacy archive missing `/frozen/` needs those original weights before recovery.

## Where the design needs more work

All input rings currently share a batch number and a consumption cursor. Online sampling waits for the preceding training publication. A slow tool can stall a whole job. Three changes would support asynchronous agents.

1. Match records by job, sample or trajectory ID, schema, policy and scorer version. Define when to reject, recompute or reuse stale results. The current `policy_step` covers only part of this.
2. Track each source's acknowledged position for fan-out, out-of-order scoring and repeated use. Commit consumed IDs with training state. Record external request IDs, responses and idempotency decisions.
3. Test substitutions and interruptions. Compare the first update with a replacement scorer. Interrupt scoring, optimization and archiving separately. Check for lost samples, duplicate updates and drift in frozen weights. Trace reproducible intermediates only as needed.

---

[1. Introduction](adoption.md) · [3. Tensor lifetime and publication](state.md)
