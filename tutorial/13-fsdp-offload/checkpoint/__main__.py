"""Validate the local shard set before acknowledging this pod."""

import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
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
    encode_langtype,
)


def settings(run):
    with connect(run) as space:
        return read_config(space, "/configuration/"), read_config(space, "/job/")


def rank_root(pod, rank):
    return f"/pod/@uint32:{pod}/rank/@uint32:{rank}/"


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


def checkpoint(run, archive):
    cfg, job = settings(run)
    shapes = schema(cfg)
    workers = cfg["workers_per_pod"]
    first = job["pod"] * workers
    step = job["restore"]["step"]
    archive.mkdir(parents=True, exist_ok=True)
    with exclusive(archive, "checkpoint"):
        watch_reach(run, "/control/ready", 1)
        while step < cfg["steps"]:
            step = watch_reach(run, "/control/requested", step + 1)
            snapshot = f"{job['session']}-{step}"
            pending = run / "pending" / snapshot
            for rank in range(first, first + workers):
                key = rank_root(job["pod"], rank) + "published"
                if watch_reach(run, key, step) != step:
                    raise ValueError("rank missed checkpoint boundary")
                meta = record(job, cfg, snapshot, step, rank)
                with connect(directory(run / "pending", snapshot, rank)) as saved:
                    validate(saved, meta, shapes)
            with connect(pending / "index", create=True) as index:
                write_config(index, "/checkpoint/", dict(snapshot=snapshot, step=step, pod=job["pod"],
                                                        ranks=list(range(first, first + workers))))
            pending.rename(archive / snapshot)
            with connect(run) as space:
                store_counter(space, "/control/saved", step)
            print(f"validated {workers} shards at step={step}", flush=True)


if __name__ == "__main__":
    checkpoint(Path(sys.argv[1]), Path(sys.argv[2]))
