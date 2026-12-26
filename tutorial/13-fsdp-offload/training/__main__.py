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

from kvtorch.config import read_config
from kvtorch.keys import field_path
from kvtorch.kvspace import (
    connect,
    exclusive,
    inline_value,
    store_counter,
    next_step,
)
from kvtorch.kvtorch import (
    publish_rank_step,
    live_tensors,
)


def indices(count, seed, world, batch, steps):
    if batch * world * steps > count:
        raise ValueError(f"need {batch * world * steps} distinct examples, only {count} available")
    ids = torch.randperm(count, generator=torch.Generator().manual_seed(seed))
    return ids[:batch * world * steps].view(steps, world, batch)


def settings(run):
    with connect(run) as space:
        return read_config(space, "/configuration/"), read_config(space, "/job/")


def bounds(rows, rank, world):
    """PyTorch Shard(0) follows torch.chunk, including a possible short last chunk."""
    if not 0 <= rank < world or rows < 1:
        raise ValueError("invalid shard geometry")
    size = (rows + world - 1) // world
    start = min(rows, rank * size)
    return start, min(size, rows - start)


def shard_key(kind, name, rank):
    return f"/{kind}/{field_path(name)}/@uint32:{rank}"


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


def live_fields(run, cfg, shapes, rank, world, writable):
    paths = {(kind, name): shard_key(kind, name, rank)
             for name, _, shape in layout(shapes, rank, world) for kind in KINDS}
    device = "cpu" if cfg["fsdp"]["cpu_offload"] else rank % cfg["workers_per_pod"]
    with connect(run / f"rank-{rank}") as kvspace:
        views = live_tensors(kvspace, paths.values(), device, writable)
    return {key: views[path] for key, path in paths.items()}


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


def build(cfg, local, fields):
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
        options["offload_policy"] = CPUOffloadPolicy(pin_memory=False)
    with torch.device("meta"):
        model = Decoder(**cfg["decoder"])
    for block in model.blocks:
        block.to(dtype=field_dtype(cfg, "gradient", "blocks."))
        fully_shard(block, **options)
    fully_shard(model, **options)
    bind_fields(model, fields, "cpu" if offload else device)
    return model


def bind_fields(model, fields, device):
    from torch.distributed.tensor import DTensor

    def shard(parameter, tensor):
        return DTensor(tensor, parameter._spec, requires_grad=False)

    parameters = {}
    for name, parameter in model.named_parameters():
        shape = parameter.to_local().shape
        weight = fields["parameter", name] if shape.numel() else torch.empty(shape, device=device)
        parameters[name] = shard(parameter, weight.to(parameter.dtype))
    model.load_state_dict(parameters, assign=True)
    for name, parameter in model.named_parameters():
        if parameter.to_local().numel():
            parameter.grad = shard(parameter, fields["gradient", name])


def local_view(tensor, rank, world):
    from torch.distributed.tensor import DTensor, Shard

    if (not isinstance(tensor, DTensor) or tensor.placements != (Shard(0),)
            or tensor.device_mesh.size() != world or tensor.device_mesh.get_local_rank() != rank):
        raise ValueError("expected the default one-dimensional FSDP2 world mesh")
    return tensor.detach().to_local()


class ShardAdamW:
    def __init__(self, model, rank, world, step, lr, fields):
        self.model, self.rank, self.world, self.lr = model, rank, world, lr
        self.fields = fields
        self.steps = {name: torch.tensor(float(step)) for kind, name in fields if kind == "parameter"}

    @torch.no_grad()
    def update(self):
        for name, step in self.steps.items():
            parameter = self.model.get_parameter(name)
            gradient = self.fields["gradient", name]
            if local_view(parameter.grad, self.rank, self.world).data_ptr() != gradient.data_ptr():
                raise RuntimeError("FSDP replaced a registered gradient")
            master = self.fields["parameter", name]
            adamw([master], [gradient.float()], [self.fields["optimizer/exp_avg", name]],
                  [self.fields["optimizer/exp_avg_sq", name]], [], [step],
                  foreach=False, amsgrad=False, beta1=0.9, beta2=0.999, lr=self.lr,
                  weight_decay=0.01, eps=1e-8, maximize=False)
            working = local_view(parameter, self.rank, self.world)
            if working.data_ptr() != master.data_ptr():
                working.copy_(master)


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


def run_steps(run, cfg, job, rank, local, world):
    shapes = schema(cfg)
    sizing = plan(cfg, world)
    windows, order = batches(run, cfg, world)
    step = job["restore"]["step"]
    fields = live_fields(run, cfg, shapes, rank, world, True)
    model = build(cfg, local, fields)
    owned = sum(local_view(p, rank, world).numel() for p in model.parameters())
    if owned != sum(math.prod(s) for _, _, s in layout(shapes, rank, world)):
        raise ValueError("unexpected parameter count")
    if local == 0:
        print(f"shards ready, storage={sizing['state_device']} block_dtype={cfg['fsdp']['block_dtype']}", flush=True)
    opt = ShardAdamW(model, rank, world, step, cfg["lr"], fields)
    dist.barrier(device_ids=[local])
    if local == 0:
        with connect(run) as space:
            store_counter(space, "/control/ready", 1)
    print(f"rank={rank} local_elements={owned} global={sizing['parameters']} restored={step}", flush=True)
    while step < cfg["steps"]:
        next_step(run)
        sample = order[step, rank]
        tokens = windows[sample].to(device=local, dtype=torch.long)
        model.zero_grad(set_to_none=False)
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
        publish_rank_step(run, local, step, sample, loss, job["pod"])
        if local == 0:
            print(f"published={step} loss={metric.item()/world:.8f}", flush=True)
    print(f"rank={rank} complete peak_allocated={torch.cuda.max_memory_allocated()}", flush=True)


def train(run, local):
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
            run_steps(run, cfg, job, rank, local, world)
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
        train(Path(sys.argv[1]), int(sys.argv[2]))
