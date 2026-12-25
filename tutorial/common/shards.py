"""Immutable dim-0 shards. One writer and one KVSpace per global rank and snapshot."""
from pathlib import Path

import torch

from kvtorch.config import read_config, write_config
from kvtorch.keys import field_path
from kvtorch.kvspace import connect, inline_value, LANGTYPE
from kvtorch.kvtorch import _value, copy_tensor, encode_langtype, write_tensor


def bounds(rows, rank, world):
    """PyTorch Shard(0) follows torch.chunk, including a possible short last chunk."""
    if not 0 <= rank < world or rows < 1:
        raise ValueError("invalid shard geometry")
    size = (rows + world - 1) // world
    start = rank * size
    if start >= rows:
        raise ValueError("empty shards are unsupported, reduce the world size")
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
        yield name, start, (count, *shape[1:])


KINDS = ("parameter", "gradient", "optimizer/exp_avg", "optimizer/exp_avg_sq")


def field_dtype(cfg, kind, name):
    dtype = cfg["fsdp"]["block_dtype"]
    if dtype not in ("float32", "bfloat16"):
        raise ValueError(f"unsupported block dtype {dtype}")
    if name.startswith("blocks.") and kind in ("parameter", "gradient"):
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
