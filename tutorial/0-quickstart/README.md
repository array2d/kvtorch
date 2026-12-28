# Train, inspect and resume on CPU

Train a small PyTorch network for three updates, exit, then read an AdamW tensor from a different process. Restart training from the same directory and finish at step eight. The reader needs only a field name and the run directory.

## Run the example

Follow [CPU setup](../../docs/start.md#cpu-quickstart) first. From the repository root, run the commands below. The trainer downloads [UCI Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality) on first use, verifies its SHA-256 digest and predicts red wine quality from 11 standardized features.

```sh
export KVLANGXVALUE_LIBRARY="$PWD/build/kvlangxvalue/lib"
export KVSPACE_LIBRARY="$PWD/../kvspace/build"
export PYTHONPATH="$PWD:$PWD/../kvspace/bindings/py:$PWD/../kvlangxvalue/bindings/py:$PWD/../deepx-heap-cuda/bindings/py"
trainer=tutorial/0-quickstart/training
reader=tutorial/0-quickstart/reader
run=$(mktemp -d)/training

python3 "$trainer" "$run" init --steps 8
python3 "$trainer" "$run" train --until 3
python3 "$reader" "$run" optimizer.0.weight.exp_avg
python3 "$trainer" "$run" train
python3 "$reader" "$run" step
```

The first read prints `published 3`, the typed key and the first moment of layer 0's weights. The next trainer starts at step 4. The last read prints `published 8` and `step tensor(8)`. Omit the field name to list all fields. To inspect operator outputs, initialize a fresh directory with `--trace`.

## How it works

The [trainer](training/) copies the last published parameters, buffers and optimizer state into the next slot. It binds PyTorch tensors to that slot's KVSpace storage with `load_state_dict(assign=True)` and updates AdamW state in place. After the update succeeds it advances `/training/published`. An interrupted write leaves the previous step available for replay.

The [reader](reader/) maps just the requested field and loss without importing the trainer. Each directory can run from its own checkout. Release reader views before reusing a slot, or clone the values you want to keep.

## KVSpace keys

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

The `op` subtree is optional. See the [memory model](../../docs/state.md) for mapping lifetimes. Run `make test-host` to check storage addresses, backward reads, native PyTorch equivalence and crash recovery.
