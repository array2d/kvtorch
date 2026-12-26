"""Own live shards and archive frozen optimizer updates in separate processes."""

import signal
import sys
from contextlib import ExitStack
from tempfile import TemporaryDirectory

import deepx_heap_cuda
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
    checkpointing,
    load_counter,
    store_counter,
    watch_reach,
)
from kvtorch.kvtorch import (
    _value,
    encode_langtype,
    copy_tensor,
    write_tensor,
    reserve_live_tensors,
    live_tensors,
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


def write_shard(path, meta, shapes, tensors):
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


def prepare(run, archive, cfg, job, stack):
    shapes = schema(cfg)
    workers = cfg["workers_per_pod"]
    world = workers * job["pods"]
    restore = job["restore"]
    for local in range(workers):
        rank = job["pod"] * workers + local
        exchange = None
        if not cfg["fsdp"]["cpu_offload"]:
            stack.enter_context(torch.cuda.device(local))
            torch.empty(1, device="cuda")
            exchange = stack.enter_context(deepx_heap_cuda.Exchange())
        specification = {shard_key(kind, name, rank): (shape, field_dtype(cfg, kind, name))
                         for name, _, shape in layout(shapes, rank, world) for kind in KINDS}
        with connect(run / f"rank-{rank}", create=True) as kvspace:
            reserve_live_tensors(kvspace, specification, exchange)
        fields = live_fields(run, cfg, shapes, rank, world, True)
        if restore["step"]:
            meta = record(job, cfg, restore["snapshot"], restore["step"], rank)
            restore_shard(directory(archive, restore["snapshot"], rank), meta, shapes, fields)
        else:
            torch.manual_seed(cfg["seed"] + rank)
            for (kind, name), tensor in fields.items():
                if kind != "parameter":
                    tensor.zero_()
                elif tensor.ndim == 1:
                    tensor.fill_(1)
                else:
                    tensor.normal_(std=cfg["decoder"]["width"] ** -0.5)
        if exchange is not None:
            torch.cuda.synchronize()
        del fields


def checkpoint(run, archive):
    cfg, job = settings(run)
    shapes = schema(cfg)
    workers = cfg["workers_per_pod"]
    first = job["pod"] * workers
    ranks = list(range(first, first + workers))
    archive.mkdir(parents=True, exist_ok=True)
    with exclusive(archive, "checkpoint"):
        with connect(run) as kvspace:
            step = load_counter(kvspace, "/control/saved")
        while step < cfg["steps"]:
            step = watch_reach(run, "/control/requested", step + 1)
            for rank in ranks:
                key = rank_root(job["pod"], rank) + "published"
                if watch_reach(run, key, step) != step:
                    raise ValueError("rank missed checkpoint boundary")
            with connect(run) as kvspace:
                if not checkpointing(kvspace):
                    raise ValueError("live shards are writable")
            snapshot = f"{job['session']}-{step}"
            destination = archive / snapshot
            index = dict(snapshot=snapshot, step=step, pod=job["pod"], ranks=ranks)
            if not destination.exists():
                with TemporaryDirectory(dir=archive) as temporary:
                    pending = Path(temporary)
                    for rank in ranks:
                        fields = live_fields(run, cfg, shapes, rank, workers * job["pods"], False)
                        meta = record(job, cfg, snapshot, step, rank)
                        write_shard(directory(pending, snapshot, rank), meta, shapes, fields)
                        del fields
                    with connect(pending / snapshot / "index", create=True) as saved:
                        write_config(saved, "/checkpoint/", index)
                    (pending / snapshot).rename(destination)
            with connect(destination / "index") as saved:
                if read_config(saved, "/checkpoint/") != index:
                    raise ValueError("wrong local index")
            for rank in ranks:
                with connect(directory(archive, snapshot, rank)) as saved:
                    validate(saved, record(job, cfg, snapshot, step, rank), shapes)
            with connect(run) as kvspace:
                store_counter(kvspace, "/control/saved", step)
            print(f"saved {workers} shards at step={step}", flush=True)


if __name__ == "__main__":
    run, archive = map(Path, sys.argv[1:3])
    if sys.argv[3:] == ["--hold"]:
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
        with ExitStack() as stack:
            prepare(run, archive, *settings(run), stack)
            (run / "storage-ready").touch()
            signal.pause()
    else:
        checkpoint(run, archive)
