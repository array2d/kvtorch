"""Run a sharded next-byte decoder using the pod's published configuration."""

import argparse
import json
import math
import mmap
import os
import sys
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.optim.adamw import adamw
from torch.utils.checkpoint import checkpoint as recompute

from kvtorch.config import read_config, write_config
from kvtorch.keys import field_path
from kvtorch.kvspace import (
    LANGTYPE,
    connect,
    exclusive,
    inline_value,
    store_counter,
    watch_reach,
)
from kvtorch.kvtorch import (
    _value,
    copy_tensor,
    encode_langtype,
    write_tensor,
)


def indices(count, seed, world, batch, steps):
    if batch * world * steps > count:
        raise ValueError(f"need {batch * world * steps} distinct examples, only {count} available")
    ids = torch.randperm(count, generator=torch.Generator().manual_seed(seed))
    return ids[:batch * world * steps].view(steps, world, batch)


def settings(run):
    with connect(run) as space:
        return read_config(space, "/configuration/"), read_config(space, "/job/")


def rank_root(pod, rank):
    return f"/pod/@uint32:{pod}/rank/@uint32:{rank}/"


def report(run, local, number, sample, loss, pod=None):
    value = loss.detach().float().item()
    if not math.isfinite(value):
        raise ValueError("non-finite rank loss")
    rank = dist.get_rank()
    if pod is None:
        pod = rank // int(os.environ["LOCAL_WORLD_SIZE"])
    root = rank_root(pod, rank)
    # Readers use the same local connection lock. Publish only after all fields are ready.
    with connect(run) as space:
        if _value(space, root + "local").item() != local:
            raise ValueError("local rank mismatch")
        _value(space, root + "sample").copy_(sample)
        _value(space, root + "loss").fill_(value)
        store_counter(space, root + "published", number)


def bounds(rows, rank, world):
    """PyTorch Shard(0) follows torch.chunk, including a possible short last chunk."""
    if not 0 <= rank < world or rows < 1:
        raise ValueError("invalid shard geometry")
    size = (rows + world - 1) // world
    start = min(rows, rank * size)
    return start, min(size, rows - start)


def shard_key(kind, name, rank):
    return f"/{kind}/{field_path(name)}/@uint32:{rank}"


def directory(archive, snapshot, rank):
    return Path(archive) / snapshot / f"rank-{rank}"


def record(job, cfg, snapshot, step, rank):
    return dict(job=job["job"], pod=job["pod"], pods=job["pods"], rank=rank,
                config=cfg, snapshot=snapshot, step=step)


def layout(shapes, rank, world):
    for name, shape in shapes.items():
        start, count = bounds(shape[0], rank, world)
        if count:
            yield name, start, (count, *shape[1:])


KINDS = ("parameter", "gradient", "optimizer/exp_avg", "optimizer/exp_avg_sq")


def field_dtype(cfg, kind, name):
    dtype = cfg["fsdp"]["block_dtype"]
    if dtype not in ("float32", "bfloat16"):
        raise ValueError(f"unsupported block dtype {dtype}")
    if name.startswith("blocks.") and kind == "gradient":
        return getattr(torch, dtype)
    return torch.float32


def write_shard(path, meta, shapes, tensors):
    """Copy only the current rank's local tensors directly into KVSpace bodies."""
    rank = meta["rank"]
    world = meta["pods"] * meta["config"]["workers_per_pod"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with connect(path, create=True) as space:
        write_config(space, "/checkpoint/", meta)
        for name, start, shape in layout(shapes, rank, world):
            root = shard_key("layout", name, rank)
            write_tensor(space, root + "/shape", torch.tensor(shapes[name], dtype=torch.int64))
            write_tensor(space, root + "/start", torch.tensor(start))
            for kind in KINDS:
                value = tensors[kind, name]
                if tuple(value.shape) != shape or value.dtype != field_dtype(meta["config"], kind, name):
                    raise ValueError(f"invalid local tensor {kind} {name}")
                write_tensor(space, shard_key(kind, name, rank), value)
        write_tensor(space, "/training/published", torch.tensor(meta["step"], dtype=torch.uint64))


def validate(space, meta, shapes):
    """Inspect headers only. The checkpoint process never builds a model replica."""
    if (read_config(space, "/checkpoint/") != meta or
            _value(space, "/training/published").item() != meta["step"]):
        raise ValueError("checkpoint identity or publication mismatch")
    rank = meta["rank"]
    world = meta["pods"] * meta["config"]["workers_per_pod"]
    for name, start, shape in layout(shapes, rank, world):
        root = shard_key("layout", name, rank)
        if (tuple(_value(space, root + "/shape").tolist()) != tuple(shapes[name])
                or _value(space, root + "/start").item() != start):
            raise ValueError(f"wrong shard offset or global shape for {name}")
        for kind in KINDS:
            value = inline_value(space, shard_key(kind, name, rank))
            dtype = field_dtype(meta["config"], kind, name)
            if (value.get_attr(LANGTYPE) != encode_langtype(shape, dtype)
                    or value.body_length != dtype.itemsize * torch.Size(shape).numel()):
                raise ValueError(f"invalid field {kind} {name}")


@torch.no_grad()
def restore_shard(path, meta, shapes, destinations):
    with connect(path) as space:
        validate(space, meta, shapes)
        for (kind, name), target in destinations.items():
            key = shard_key(kind, name, meta["rank"])
            copy_tensor(key, target, _value(space, key))


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(width, bias=False)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.post = nn.LayerNorm(width, bias=False)
        self.up = nn.Linear(width, 4 * width, bias=False)
        self.down = nn.Linear(4 * width, width, bias=False)

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm(x)).view(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(y.transpose(1, 2).reshape(b, t, d))
        return x + self.down(F.gelu(self.up(self.post(x))))


class Decoder(nn.Module):
    def __init__(self, width, heads, layers, length):
        super().__init__()
        if min(width, heads, layers, length) < 1 or width % heads:
            raise ValueError("invalid decoder dimensions")
        self.token = nn.Embedding(256, width)
        self.position = nn.Embedding(length, width)
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(width, bias=False)
        self.head = nn.Linear(width, 256, bias=False)

    def forward(self, ids, checkpoint_blocks):
        x = self.token(ids) + self.position(torch.arange(ids.shape[1], device=ids.device))
        for block in self.blocks:
            x = recompute(block, x, use_reentrant=False) if checkpoint_blocks else block(x)
        return self.head(self.norm(x))


def schema(cfg):
    with torch.device("meta"):
        model = Decoder(**cfg["decoder"])
    return {name: tuple(p.shape) for name, p in model.named_parameters()}


def plan(cfg, world):
    shapes = schema(cfg)
    if world < 2:
        raise ValueError("at least two ranks required")
    total = sum(math.prod(shape) for shape in shapes.values())
    snapshot = sum(math.prod(shape) * sum(field_dtype(cfg, kind, name).itemsize for kind in KINDS)
                   for name, shape in shapes.items())
    local = [sum(math.prod(shape) for _, _, shape in layout(shapes, rank, world))
             for rank in range(world)]
    if sum(local) != total:
        raise ValueError("shards do not cover the model")
    return dict(parameters=total, world=world, largest_rank_elements=max(local),
                state_bytes_per_largest_rank=max(local) * 16, snapshot_bytes=snapshot,
                state_device="cpu" if cfg["fsdp"]["cpu_offload"] else "cuda")


def build(cfg, rank, local, *, initialize=True):
    from torch.distributed.fsdp import (
        CPUOffloadPolicy,
        MixedPrecisionPolicy,
        fully_shard,
    )

    device = torch.device("cuda", local)
    offload = cfg["fsdp"]["cpu_offload"]
    options = dict(reshard_after_forward=True, mp_policy=MixedPrecisionPolicy(
        param_dtype=torch.bfloat16, reduce_dtype=torch.float32))
    if offload:
        options["offload_policy"] = CPUOffloadPolicy(pin_memory=True)
    with torch.device("meta"):
        model = Decoder(**cfg["decoder"])
    for block in model.blocks:
        block.to(dtype=field_dtype(cfg, "gradient", "blocks."))
        fully_shard(block, **options)
    fully_shard(model, **options)
    model.to_empty(device="cpu" if offload else device)
    if not initialize:
        return model
    # Initialize unique local rows. No device ever materializes the full model.
    torch.manual_seed(cfg["seed"] + rank)
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim == 1:
                p.to_local().fill_(1)
            else:
                rows = p.to_local()
                # Initialize one local shard at a time, including CPU-offloaded models.
                values = torch.empty_like(rows, device=device, dtype=torch.float32)
                rows.copy_(values.normal_(std=1 / math.sqrt(cfg["decoder"]["width"])))
    return model


def local_view(tensor, rank, world):
    from torch.distributed.tensor import DTensor, Shard

    if (not isinstance(tensor, DTensor) or tensor.placements != (Shard(0),)
            or tensor.device_mesh.size() != world or tensor.device_mesh.get_local_rank() != rank):
        raise ValueError("expected the default one-dimensional FSDP2 world mesh")
    return tensor.detach().to_local()


class ShardAdamW:
    def __init__(self, model, rank, world, step, lr):
        self.model, self.rank, self.world, self.lr = model, rank, world, lr
        self.fields = {}
        self.steps = {}
        self.local_parameters = {}
        for name, p in model.named_parameters():
            local = local_view(p, rank, world)
            if local.numel() == 0:
                continue
            self.local_parameters[name] = local
            self.fields["parameter", name] = local.float()
            self.steps[name] = torch.tensor(float(step))
            for kind in ("optimizer/exp_avg", "optimizer/exp_avg_sq"):
                self.fields[kind, name] = torch.zeros_like(local, dtype=torch.float32)

    @torch.no_grad()
    def refresh(self):
        for name, weight in self.local_parameters.items():
            weight.copy_(self.fields["parameter", name])

    @torch.no_grad()
    def update(self):
        for name, weight in self.local_parameters.items():
            p = self.model.get_parameter(name)
            if local_view(p, self.rank, self.world).data_ptr() != weight.data_ptr():
                raise RuntimeError("FSDP replaced a local shard")
            grad = local_view(p.grad, self.rank, self.world)
            work = self.fields["parameter", name]
            adamw([work], [grad.float()], [self.fields["optimizer/exp_avg", name]],
                  [self.fields["optimizer/exp_avg_sq", name]], [], [self.steps[name]],
                  foreach=False, amsgrad=False, beta1=0.9, beta2=0.999, lr=self.lr,
                  weight_decay=0.01, eps=1e-8, maximize=False)
            if work is not weight:
                weight.copy_(work)

    def snapshot(self, step):
        if any(s.item() != step for s in self.steps.values()):
            raise ValueError("expected all AdamW parameters to advance together")
        return self.fields | {("gradient", name): local_view(self.model.get_parameter(name).grad, self.rank, self.world)
                              for name in self.local_parameters}


def batches(run, cfg, world):
    # Retain a private mapping after closing the input connection.
    with connect(run / "input") as source:
        value = inline_value(source, "/input/tokens")
        view = source.map_bodies({"tokens": value}, mmap.ACCESS_COPY)["tokens"]
        tokens = torch.frombuffer(view, dtype=torch.uint8)
    length = cfg["decoder"]["length"]
    count = (len(tokens) - 1) // length
    order = indices(count, cfg["seed"], world, cfg["batch"], cfg["steps"])
    return tokens.unfold(0, length + 1, length), order


def run_steps(run, archive, cfg, job, rank, local, world):
    shapes = schema(cfg)
    sizing = plan(cfg, world)
    windows, order = batches(run, cfg, world)
    step = job["restore"]["step"]
    model = build(cfg, rank, local, initialize=not step)
    owned = sum(local_view(p, rank, world).numel() for p in model.parameters())
    if owned != sum(math.prod(s) for _, _, s in layout(shapes, rank, world)):
        raise ValueError("unexpected parameter count")
    if local == 0:
        print(f"shards ready, storage={sizing['state_device']} block_dtype={cfg['fsdp']['block_dtype']}", flush=True)
    opt = ShardAdamW(model, rank, world, step, cfg["lr"])
    if step:
        snapshot = job["restore"]["snapshot"]
        meta = record(job, cfg, snapshot, step, rank)
        restore_shard(directory(archive, snapshot, rank), meta, shapes,
                      opt.fields)
        opt.refresh()
    dist.barrier(device_ids=[local])
    if local == 0:
        with connect(run) as space:
            store_counter(space, "/control/ready", 1)
    print(f"rank={rank} local_elements={owned} global={sizing['parameters']} restored={step}", flush=True)
    target = watch_reach(run, "/control/requested", step + 1) if step < cfg["steps"] else step
    while step < cfg["steps"]:
        sample = order[step, rank]
        tokens = windows[sample].to(device=local, dtype=torch.long)
        model.zero_grad(set_to_none=True)
        logits = model(tokens[:, :-1], cfg["fsdp"]["recompute"])
        loss = F.cross_entropy(logits.float().flatten(0, 1), tokens[:, 1:].flatten())
        if local == 0:
            print(f"forward step={step+1} local_loss={loss.item():.8f}", flush=True)
        loss.backward()
        opt.update()
        step += 1
        metric = loss.detach().clone()
        dist.all_reduce(metric)
        if not math.isfinite(metric.item()):
            raise ValueError("non-finite loss")
        if local == 0:
            print(f"updated step={step} global_loss={metric.item()/world:.8f}", flush=True)
        if step > target:
            target = watch_reach(run, "/control/requested", step)
        if step == target:
            snapshot = f"{job['session']}-{step}"
            meta = record(job, cfg, snapshot, step, rank)
            write_shard(directory(run / "pending", snapshot, rank), meta, shapes,
                        opt.snapshot(step))
        report(run, local, step, sample, loss, job["pod"])
        if local == 0:
            print(f"published={step} loss={metric.item()/world:.8f}", flush=True)
    print(f"rank={rank} complete peak_allocated={torch.cuda.max_memory_allocated()}", flush=True)


def train(run, archive, local):
    cfg, job = settings(run)
    world = job["pods"] * cfg["workers_per_pod"]
    rank = job["pod"] * cfg["workers_per_pod"] + local
    if (cfg["backend"] != "nccl" or world < 2 or rank != int(os.environ["RANK"])
            or world != int(os.environ["WORLD_SIZE"]) or not 0 <= local < cfg["workers_per_pod"]):
        raise ValueError("expected a fixed multi-GPU NCCL topology")
    torch.cuda.set_device(local)
    torch.use_deterministic_algorithms(cfg["fsdp"].get("deterministic", False))
    with exclusive(run, f"training-{local}"):
        dist.init_process_group("nccl", timeout=timedelta(seconds=180))
        try:
            run_steps(run, archive, cfg, job, rank, local, world)
        finally:
            dist.destroy_process_group()


if __name__ == "__main__":
    if "--plan" in sys.argv[1:]:
        parser = argparse.ArgumentParser(description="Size an FSDP configuration without allocating weights")
        parser.add_argument("--plan", type=Path, required=True)
        parser.add_argument("--pods", type=int, default=2)
        args = parser.parse_args()
        config = json.loads(args.plan.read_text())
        print(json.dumps(plan(config, args.pods * config["workers_per_pod"]), indent=2))
    else:
        train(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[4]))
