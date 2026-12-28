# Distributed compute with KVSpace object references

How much of a Ray-style task graph can run on two machines with independent memory? Here the driver places four PyTorch tasks on two CPU nodes. Each task runs in a fresh process. A KVSpace key identifies a tensor across processes and machines. Each machine owns the bytes it stores under that key.

## Run locally

Follow the [CPU build instructions](../../docs/start.md#cpu-quickstart) through `make build`. No dataset, GPU or Ray installation is needed. From the kvtorch repository root run the following commands.

```sh
export KVLANGXVALUE_LIBRARY="$PWD/build/kvlangxvalue/lib"
export KVSPACE_LIBRARY="$PWD/../kvspace/build"
export PYTHONPATH="$PWD:$PWD/../kvspace/bindings/py:$PWD/../kvlangxvalue/bindings/py:$PWD/../deepx-heap-cuda/bindings/py"
python3 tutorial/18-distributed-compute/main.py
make test-distributed-compute
```

Both runs start two node processes on loopback, each with a separate KVSpace. The second run also kills a worker. Look for these lines in the combined output.

```text
sent /object/@uint64:0 bytes=2097152
retry /object/@uint64:1 after SIGKILL
sent /object/@uint64:3 bytes=2097152
PASS elements=262144 sum=6004868222287872
```

## Run on two machines

Build and export the same paths on each machine. Use a trusted private network. The connections have no authentication or encryption. Replace `10.0.0.10` with node 0's reachable IPv4 address in both commands. Node 0 listens on port 29718 for PyTorch TCPStore and announces an ephemeral TCP port for tensor data. Both ports must be reachable from node 1. Use `--port` on both sides to change the control port.

Start node 0, which runs the driver and local tasks.

```sh
python3 tutorial/18-distributed-compute/main.py --node 0 --host 10.0.0.10
```

Within 60 seconds start node 1 on the other machine. Omit `--crash` for a normal run. Restart both commands for each trial.

```sh
python3 tutorial/18-distributed-compute/main.py --node 1 --host 10.0.0.10 --crash
```

## Follow one object

The [driver](https://github.com/array2d/kvtorch/blob/main/tutorial/18-distributed-compute/main.py) computes `x² + 3x` element by element. The input contains the integers 0 through 262143.

```python
source = graph.put(values)
square = graph.remote(1, "multiply", source, source)
twice = graph.remote(0, "add", source, source)
subtotal = graph.remote(1, "add", square, source)
result = graph.remote(0, "add", subtotal, twice)
with graph.get(result) as tensor:
    torch.testing.assert_close(tensor, values * values + 3 * values)
```

1. `put` reserves an object reference. Keep the source unchanged until execution. The driver copies the input into its local KVSpace once when the graph runs.
2. `remote` returns a new key and appends a task to the selected node's ordered plan. The driver inserts one send and one receive the first time a node needs a missing key. Later tasks on that node reuse the local object.
3. `get` submits the graph once. TCPStore carries the remote plan, data port and completion signal. Tensor bodies travel over a separate TCP connection in plan order. A short read fails the run. Use the result view inside the `with` block.

The two branches can execute concurrently. Each node runs one task at a time. Both readers of `source` on node 1 use the same local allocation, including the two operands of the multiply.

```text
node 0                                      node 1
x ─────────────── 2 MiB ──────────────────► x
│                                           │
2x                                          x²
│                                           │
│  ◄───────────── 2 MiB ─────────────────── x² + x
└─ add → x² + 3x
```

## KVTree and tensor lifetime

Each node preallocates its local objects before launching workers. Every leaf has attribute 1 set to `[262144]int64` and a 2,097,152-byte binary body. Only the key crosses a local process boundary as a task argument. A worker maps the body and writes through PyTorch's `out=` argument.

```text
node 0                          node 1
/object/                        /object/
  @uint64:0   x                   @uint64:0   x
  @uint64:2   2x                  @uint64:1   x²
  @uint64:3   x² + x              @uint64:3   x² + x
  @uint64:4   x² + 3x
```

A key names one logical result for the job. Offsets and virtual addresses stay local. A key can exist before its bytes are ready. Only a successful worker exit or a complete receive allows the next command to run. Workers read completed inputs without modifying them. The node owns all allocations until the job exits.

## Kill a writer

With `--crash`, node 1's first worker computes half the square and kills itself with `SIGKILL`. The node waits for the worker to exit, then retries that task once in a new process. The replacement overwrites the entire destination from immutable inputs. Only then can the next worker read it. Other failures and a second kill fail the run.

We ran this graph between macOS and Linux with PyTorch 2.7.1, including a trial with each machine hosting the killed worker. The normal and interrupted runs matched the local expression at all 262,144 positions. Each run transferred 4 MiB of tensor payload in total. This excludes control traffic and transport headers.

This experiment fixes placement, operation names, tensor layout and the two-node topology. It starts a process per task to make lifetime visible. It provides no actor service, automatic scheduling or node recovery. A node or driver failure loses the temporary job state. Retrying a pure tensor operation is safe here. External side effects would require their own commit protocol.
