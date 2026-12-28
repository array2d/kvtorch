<a id="training-state-and-tensor-lifetime"></a>

# 3. Tensor lifetime and publication

A path identifies a field. A publication number selects a consistent group of fields. A reader holds the selected allocation until its last use. The [KVTree](#kvtree) specifies the paths. The writer and reader protocol also applies to [registered GPU memory](#registered-gpu-memory) with an additional device completion requirement.

## Why give training state an address?

We built kvtorch so that replacing a training component would not require every other component to adopt its implementation. The idea comes from [KVLang](https://kvlang.com/). Its runtime uses [KVSpace](https://github.com/array2d/kvspace) to allocate and address the data behind values, data structures and thread stacks. A typed key identifies an allocation even when two processes map it at different virtual addresses.

[deepx-infer](https://github.com/array2d/deepx-infer) applies this idea to inference. A loader can populate weights that an executor looks up alongside execution plans and session caches. In kvtorch, PyTorch still runs the model and autograd. KVSpace gives selected training state a layout that independent loaders, scorers, trainers and checkpoint writers can use. Neither application needs to compile the model in KVLang.

Consider the [CPU reader](../tutorial/0-quickstart/reader/). After step 3 it can open `optimizer.0.weight.exp_avg`, the first AdamW moment for layer 0's weights. The publication counter selects slot 1, and the [typed path](#typed-keys-and-values) selects the tensor inside that slot. The reader needs no model class, optimizer object or running trainer. It needs the key, the tensor layout and the rule for deciding which update is complete.

## Typed keys and values

Each path segment has a type. An XValue carries the storage medium, body and attributes. For host tensors, `attr.langtype` (tag 1) describes shape and dtype. For GPU records, tag 1 describes the handle and tag 3 describes the underlying tensor. The native library stores bytes and attributes. Bindings interpret them and check shapes.

[kvlangxvalue](https://github.com/array2d/kvlangxvalue) stores Python configuration leaves as `bool`, `int64`, `float64` and `[]char/utf8`. Older snapshots with `char/utf8` string leaves require conversion before reuse. Tensor allocation stays in KVSpace so PyTorch can map the body directly.

In the [CPU tutorial](../tutorial/0-quickstart/), `@uint8:1` selects slot 1 and `@uint32:0` selects element 0. These are typed numeric keys.

```text
/configuration/optimizer/name                         []char/utf8    AdamW
/configuration/optimizer/betas/@uint32:0              float64      0.9
/configuration/optimizer/betas/@uint32:1              float64      0.999
/configuration/trace                                  bool
/training/published                                   uint64
/training/slot/@uint8:1/parameter/@uint32:0/weight     [16,11]float32
/training/slot/@uint8:1/optimizer/@uint32:0/weight/exp_avg  [16,11]float32
/training/slot/@uint8:1/saved/@uint32:0                [8,11]float32
```

- [config.py](../kvtorch/config.py) reads and writes nested nonempty maps and lists. Map keys may be strings, booleans, int64 or float64. Lists use contiguous uint32 indices. Leaves can be scalars, UTF-8 strings, vectors or tensors. The string `"3"`, integer `3` and literal string `"@int64:3"` encode as `3`, `@int64:3` and `%40int64:3`. Decoding rejects collisions such as Python's equal keys `True` and `1`.
- [keys.py](../kvtorch/keys.py) maps dotted PyTorch names to hierarchical paths. Use `reserve_state(..., indexed=True)` for typed slots. `read_state(space, "training", ["optimizer.0.weight.exp_avg"])` maps one field. Readers also recognize the original GPU layout with string slots and full parameter names.
- For variable-length agent trajectories, one possible extension is `/rollout/slot/@uint8:1/` with `trajectory_id`, `policy_step`, `offsets`, `tokens`, `reward` and `done`. Offsets `[0,2,5]` select lengths 2 and 3 from one contiguous tensor. Reserve capacity up front, publish the actual length and index tool calls by trajectory ID and sequence number.

```python
from pathlib import Path
from tempfile import mkdtemp
from kvtorch.config import read_config, write_config
from kvtorch.kvspace import connect

directory = Path(mkdtemp()) / "run"
with connect(directory, create=True) as space:
    write_config(space, "/scoring/", {
        "models": {7: {"name": "reward", "weight": 0.75}},
        "rules": [{"name": "valid_tool_call", "required": True}],
    })

with connect(directory) as space:
    rules = read_config(space, "/scoring/")
    assert rules["models"][7]["weight"] == 0.75
```

## From allocation to publication

KVSpace allocates memory and lets a process address the value by its full key or by an anchor plus a subkey. kvtorch gives those allocations tensor shapes, dtypes, readable versions and reuse rules.

1. The writer prepares the next state while readers use the previous complete one.
2. Once writes and device work finish, Training advances `/training/published`. This also acknowledges input consumption. The separate `step` field counts actual AdamW updates.
3. Readers select storage by publication and hold views until finished. The writer waits for the last reader before reusing an old slot.

![A writer publishes step 4 while a reader holds slot 1 at step 3.](figures/state.svg)

**Figure 1.** Publication and reclamation in the two-slot CPU example. Step 4 can become visible while a reader holds step 3. Step 5 waits for that reader before writing slot 1.

### Safety argument

Let `p` denote the latest publication in a two-slot record. A reader selects `p mod 2` under the access lock and pins that slot before releasing the lock. The writer prepares `(p + 1) mod 2`. It must obtain exclusive access to that slot before reuse. A crash before publication leaves `p` as the latest readable version. After publication, a new reader can observe the completed writes, and a reader of the old slot still excludes a conflicting writer. This argument assumes a single publisher, surviving allocations and completion of device work before publication. A reader that never releases its view can block progress indefinitely.

A sampler on the same GPU maps the published registered weights directly. Input transfers, gradient synchronization and host archiving still move data. The CPU example copies persistent state between slots. A slow scorer or long-lived view can stall a writer.

## Tensor lifetime

**Publication determines what is readable. The last reader determines when storage can be reused.** Closing a connection or finishing a forward pass alone cannot establish that a slot is free.

### Readers and writers

1. Fix each persistent field's path, shape and dtype at initialization. The XValue body contains binary data. Keep slot allocations in place throughout training.
2. Give one role exclusive write access to each path. Fill an unpublished slot under a write lock and atomically advance the counter after every transfer completes. A crash before publication leaves the previous state readable.
3. Select a slot and acquire a shared lock under the connection lock. Tensors, slices and autograd references can retain the mapping beyond `connect`. Compute, transfer and archive outside the connection lock.
4. Host readers use separate copy-on-write mappings. An in-place edit affects private pages. Aliases in one read follow PyTorch semantics. GPU readers use driver-enforced read-only mappings.
5. Reuse requires both consumption and release of every view. File locks wait across processes and the kernel releases them on process exit. A conflicting local view or nested connection to the same space fails immediately. Use `clone()` for long-lived data.
6. For state, read only `published % 2`. For an input ring, read only `training/published < n <= written`. Capacity comes from configuration. A training publication acknowledges all input rings together.

### Training and replay

7. Standalone training publishes ready device slots and host scalars. The archiver independently selects a complete publication. Always restore progress and tensors from the same version.
8. Synchronize gradients on each microbatch. The local leader publishes and decides admission at the batch boundary. Peers wait on `admitted`. Previously admitted work can finish after restart. The total number of batches must fill whole accumulation windows.
9. Restore the original model, optionally call `model.compile()` in place and wrap it in DDP. Keep original parameter names. Mapping, waits, collective scheduling, optimizer work and publication stay outside the compiled region.
10. Preserve membership, partitions, device mode, compilation and precision. Derive seeds from the epoch for standalone data, batch for sampling, and batch and rank for training. On mixed-precision overflow, advance consumption and update the scaler. Count only executed optimizer updates.
11. Linux readers subscribe to inotify and recheck the aligned uint64 counter. Writers publish atomically while the `publication` file is open. Normal close and forced exit can both wake readers. The counter decides readiness.

### Device ownership

12. The holder allocates physical memory for registered tensors. PyTorch manages unregistered replicas, activations, temporaries and communication buffers.
13. Alternate parameters and AdamW moments by optimizer step and gradients by microbatch. Compute into the next slot. Synchronize the stream and finish host progress before advancing `/training/published`.
14. After backward, rebind parameter storage and increment tensor versions. Preserve parameter objects and gradient accumulators so DDP hooks remain valid.
15. Each exiting process releases its own mappings. The holder can outlive the trainer. A complete archive provides a separate recovery point when physical memory is lost.
16. For standalone checkpoints, acquire the archive destination, then lock the current progress, model and gradient slots in one connection. Copy outside the connection lock. Publish only after the archiver's CUDA stream finishes. A partial copy stays invisible.

## Where does a restart begin?

Suppose a single-host training group has published microbatch **13** and the latest checkpoint covers **8**.

**Table 4.** Recovery after microbatch 13 with an archive at 8, by failure type.

| Failure | Recovery |
|---|---|
| Only the checkpoint process exits | Training continues. Restart the archiver to select a complete publication |
| Registered memory is also lost | Restore the complete archive in a fresh directory and replay from **9** |
| Training exits and the holder still owns valid GPU memory | Restart the entire group at **14** |

The trainer publishes parameters, gradients, AdamW state and the consumed batch together. A restart can recover partial gradient accumulation. See the [single-host procedure](../tutorial/1-ddp-vit/README.md#recovery). For sharded models, see [FSDP2 checkpoint ownership](fsdp.md#one-checkpoint-across-ranks). For multiple pods the [global manifest](multinode.md#resume-and-failure-boundaries) selects the common checkpoint.

## Registered GPU memory

In tutorials 1–9 the holder registers the local leader's parameters, gradients and AdamW moments. Other ranks keep standard replicas. The sampler directly reads committed weights. The holder, local leader, sampler and checkpoint writer need the same physical GPU, user and network namespace.

The holder uses [deepx-heap-cuda](https://github.com/array2d/deepx-heap-cuda) to allocate two model slots and two gradient slots. Tensors are aligned to 256 bytes. Each registered XValue has `storage=3` and a 96-byte handle with offset and length. Tag 1 is `[96]uint8`. Tag 3 stores shape and dtype. `ready` means every handle was written. Opening the handle establishes whether it is still usable.

After microbatch 5 and two updates, the host and gradient slots are 1 and the model slot is 0. Microbatch 6 writes gradient slot 0 and model slot 1. A crash during the update leaves batch 5 intact. An overflow that skips the update keeps model slot 0.

With float32 weights, gradients and two moments, registered storage costs 4 arrays × 4 bytes × 2 slots = 32 bytes per parameter element. Budget separately for alignment, activations, other replicas and communication.

```python
from kvtorch.kvtorch import open_tensor

weight = open_tensor(directory, "parameter.heads.head.weight")
gradient = open_tensor(directory, "gradient.heads.head.weight")
```

Each open selects a publication independently. To read a consistent group, call `read_device_state(kvspace, "model")` and `read_device_state(kvspace, "gradient")` within one `connect`. Writing a read-only mapping triggers a CUDA access error. Release all references, including slices, before slot reuse.

Zero-copy publication and reading apply to registered tensors on the same GPU. The holder restores them from host storage on startup. Archiving, input transfers, sampling outputs, overflow detection and distributed communication still move data. The registered optimizer supports dense single-group AdamW with every parameter participating in each batch.

## Implementation

**Table 5.** Implementation responsibilities by module name.

| Module | Responsibility |
|---|---|
| [activations.py](../kvtorch/activations.py) | Save values for backward and optionally trace operator outputs into a host slot |
| [config.py](../kvtorch/config.py) | Read and write typed configuration trees |
| [deepx-heap-cuda bindings](https://github.com/array2d/deepx-heap-cuda/tree/5e50bfb39038f79c76993be9fd1d129467499bfb/bindings/py) | Allocate GPU memory, export and revoke handles and map read-only or writable storage independently of KVSpace and PyTorch |
| [keys.py](../kvtorch/keys.py) | Encode typed path segments and translate dotted field names |
| [kvlangxvalue bindings](https://github.com/array2d/kvlangxvalue/tree/v0.1.1/bindings/py) | Define the language type tag and encode and decode configuration scalars and strings |
| [KVSpace bindings](https://github.com/array2d/kvspace/tree/v0.3.46/bindings/py) | Address and allocate values, read and write XValue attributes and map host memory |
| [kvspace.py](../kvtorch/kvspace.py) | Manage slot locks, counters, wakeups and GPU handle publication. A mapping retains its shared lock until the last view disappears |
| [kvtorch.py](../kvtorch/kvtorch.py) | Map memory to PyTorch tensors, bind AdamW, read and write state and operate input rings |

## KVTree

The following is the standalone [ViT tutorial](../tutorial/1-ddp-vit/) under the run directory's `space`. Each `{name}` is a full PyTorch name such as `heads.head.weight`. Dots belong to the key. Slots start at zero. `make test` checks the live and archive trees against this layout.

```text
/
├── configuration/
│   ├── accumulation
│   ├── batches_per_epoch
│   ├── compiled
│   ├── epochs
│   ├── learning_rate
│   ├── local_batch
│   ├── mixed_precision
│   ├── processes
│   ├── ring_capacity
│   ├── seed
│   └── shared_device
├── control/
│   ├── admitted
│   └── paused
├── device/
│   ├── gradient/
│   │   └── slot/
│   │       └── {slot}/
│   │           ├── gradient.{name}
│   │           ├── metrics
│   │           └── scaler.{dynamic}
│   ├── model/
│   │   └── slot/
│   │       └── {slot}/
│   │           ├── optimizer.{name}.exp_avg
│   │           ├── optimizer.{name}.exp_avg_sq
│   │           └── parameter.{name}
│   └── ready
├── model/
│   ├── hidden_dim
│   ├── image_size
│   ├── mlp_dim
│   ├── num_classes
│   ├── num_heads
│   ├── num_layers
│   └── patch_size
├── dataloader/
│   ├── written
│   └── slot/
│       └── {slot}/
│           ├── image
│           ├── sample
│           └── target
├── reinforcement_learning/
│   ├── written
│   └── slot/
│       └── {slot}/
│           ├── action
│           ├── behavior_log_probability
│           ├── policy_step
│           └── reward
└── training/
    ├── published
    └── slot/
        └── {slot}/
            ├── accumulated
            ├── consumed
            ├── epoch
            ├── gradient_present.{name}
            ├── learning_rate.0
            ├── optimizer.{name}.step
            ├── scaler.{static}
            └── step
```

### Writers and recovery

- Initialization fixes `/model` and `/configuration`. Learning rates are float64, dimensions, epochs and seeds are int64, and execution switches are bool.
- The loader writes batch n into `/dataloader/slot/{n % ring_capacity}`. The default capacity lets it run four batches ahead.
- The sampler owns `/reinforcement_learning`. For batch n it takes the matching input and weights published at n−1 and writes actions, rewards, behavior log probabilities and policy step.
- Training owns `/training` and `/control/admitted`. The live training slot holds scalars. Use `store_counter` to set `/control/paused` to 1 to pause or 0 to resume.
- The holder owns `/device`. Metrics contain mean reward and mean loss. With mixed precision, dynamic scaler fields are `scale` and `_growth_tracker`. Static fields are `backoff_factor`, `growth_factor` and `growth_interval`.
- The checkpoint writer owns `checkpoint/space`. This standalone ViT archive contains `/configuration/`, `/model/` and `/training/`. Each training slot merges progress, model and gradients as host tensors. Archive `published` counts archive publications. The current slot's `consumed` identifies the recovery batch.

### One writer per data key

The tutorials assign one writer to each published data key. In DPO the scorer reads batch `n`, preserves its row order and publishes one pair of score vectors for that batch. The trainer applies the same partition to inputs and scores. A replacement scorer that finishes rows asynchronously must assemble the vectors in input order.

For a future multi-producer queue, use an atomic fetch-and-add on a shared counter to claim an index `i`. Only its owner writes the payload under `/results/@uint64:{i}/`. Publish readiness for that index after writing all fields. A reader waiting for index 7 cannot infer that it is ready from the completion of index 8. If the index must match a particular input, assign it before dispatch or store the original sample ID with the result.

This queue is a design option. The current counter helpers provide loads and stores. A separate load followed by a store cannot reserve a unique index across producers.

### Asynchronous checkpoints

The standalone writer's `--interval` counts microbatches since the last archived `consumed` and defaults to 8. It selects the newest complete batch after each interval and always archives the final batch. Training can proceed without acknowledgement until a pinned slot needs reuse. Never combine weights from batch 8 with a cursor from batch 13.

---

[2. Execution model](roles.md) · [4. Distributed commit protocol](control.md)
