# Shared tutorial runtime

The [kvtorch core](../../docs/state.md#implementation) provides typed keys, configuration, shared memory and PyTorch tensor bindings. This optional package contains the code that runs the examples. It depends on the core and can be installed alongside a single role. It imports no numbered tutorial.

| Module | Responsibility |
|---|---|
| [datasets](datasets.py) | Download, verify and prepare the public datasets |
| [cluster](cluster.py) | Select rank inputs, publish progress and support the vision examples |
| [control](control.py), [coordinator](coordinator.py), [pod_control](pod_control.py) | Exchange small control records and commit a checkpoint across pods |
| [launch](launch.py) | Start and supervise local roles |
| [fsdp](fsdp.py), [shards](shards.py) | Train the byte decoder and validate its row shards |

## Use from a checkout

The [build instructions](../../docs/start.md) put the repository root on `PYTHONPATH`. Run tutorial commands under `tutorial.common`. For example, size the 100B profile without allocating its weights.

```sh
python3 -m tutorial.common.fsdp tutorial/13-fsdp-offload/100b.json --pods 2
```

See the [two-pod guide](../../docs/multinode.md) for dataset, coordinator and launcher commands.

## Deploy a role independently

Build the two wheels from the repository root.

```sh
python3 -m pip wheel --no-deps --wheel-dir dist . ./tutorial/common
```

Install the core wheel for applications that need the storage API. Install both wheels for roles using `tutorial.common`. Provide the [native libraries and bindings](../../docs/start.md) and the role's own dependencies, such as torchvision for vision roles. Copy only the selected role directory and point the launcher at its path. The coordinator reads the job configuration separately.

`make test-roles` imports the core with tutorial imports disabled. It then loads each role in a separate process with only the shared packages available and exercises the CPU trainer and reader from separate directories.
