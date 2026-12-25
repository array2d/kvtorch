"""Compiled, fixed-shape next-byte training. All timing uses the slowest rank."""

import json
import os
import time
from contextlib import nullcontext
from datetime import timedelta

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import bf16_compress_hook
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel

from kvtorch.config import read_config, write_config
from kvtorch.keys import field_path
from kvtorch.kvspace import connect, published_number, store_counter, watch_reach
from kvtorch.kvtorch import (
    _value,
    live_training_fields,
    read_state,
    restore_adamw,
    write_tensor,
)


class Block(nn.Module):
    def __init__(self, d, head):
        super().__init__()
        self.head = head
        self.norm = nn.LayerNorm(d, bias=False)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.post = nn.LayerNorm(d, bias=False)
        self.up = nn.Linear(d, 4 * d, bias=False)
        self.down = nn.Linear(4 * d, d, bias=False)

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm(x)).view(b, t, 3, d // self.head, self.head).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(y.transpose(1, 2).reshape(b, t, d))
        return x + self.down(F.gelu(self.up(self.post(x)), approximate="tanh"))


class Decoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg["width"]
        self.token = nn.Embedding(256, d)
        self.position = nn.Embedding(cfg["length"], d)
        self.blocks = nn.Sequential(*(Block(d, cfg["head_dim"]) for _ in range(cfg["layers"])))
        self.norm = nn.LayerNorm(d, bias=False)
        self.head = nn.Linear(d, 256, bias=False)

    def forward(self, x, y):
        h = (self.token(x) + self.position.weight).bfloat16()
        logits = self.head(self.norm(self.blocks(h)))
        return F.cross_entropy(logits.flatten(0, 1), y.flatten())


def flops_per_token(cfg):
    # Forward + backward for projections, MLP and head. Count only the causal triangle.
    d, t, layers = cfg["width"], cfg["length"], cfg["layers"]
    return 6 * (12 * layers * d * d + 256 * d) + 6 * layers * d * (t + 1)


def reduce_max(values):
    tensor = torch.tensor(values, dtype=torch.float64, device="cuda")
    dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
    return tensor.tolist()


def run_training(run, archive, load, finish, variant):
    local, rank, world = (int(os.environ[k]) for k in ("LOCAL_RANK", "RANK", "WORLD_SIZE"))
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", timeout=timedelta(seconds=900))
    try:
        train(run, archive, load, finish, variant, local, rank, world)
    finally:
        dist.destroy_process_group()


def train(run, archive, load, finish, variant, local, rank, world):
    with connect(run) as space:
        cfg = read_config(space, "/configuration/")
        job = read_config(space, "/job/")
    pod, workers = job["pod"], cfg["workers_per_pod"]
    if world != workers * job["pods"] or rank != pod * workers + local:
        raise ValueError("rank topology mismatch")
    accum, warmup, total = cfg["accumulation"], cfg["warmup"], cfg["steps"]
    start = job["restore"]["step"]
    if min(cfg[k] for k in ("width", "length", "layers", "head_dim", "batch", "peak_tflops")) <= 0:
        raise ValueError("model dimensions, batch and peak TFLOP/s must be positive")
    if not (0 < warmup < total and accum >= 1 and cfg["width"] % cfg["head_dim"] == 0):
        raise ValueError("invalid warmup, accumulation or head geometry")
    if not torch.cuda.is_bf16_supported() or os.environ.get("TORCH_COMPILE_DISABLE") == "1":
        raise RuntimeError("BF16 and torch.compile are required")
    offsets, data = load(run, cfg, rank, world)
    if data.shape != (total * accum, cfg["batch"], cfg["length"] + 1):
        raise ValueError("unexpected input layout")
    if cfg["deterministic"]:
        torch.use_deterministic_algorithms(True)
    torch.manual_seed(cfg["seed"])
    model = Decoder(cfg).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], fused=True)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    if start:
        restore = job["restore"]
        with connect(archive / restore["snapshot"]) as saved:
            expected = dict(job=job["job"], pods=job["pods"], pod=pod, config=cfg, **restore)
            if read_config(saved, "/checkpoint/") != expected or published_number(saved, "training") != start:
                raise ValueError("wrong snapshot")
            state = read_state(saved, "training")
        if state["step"].item() != start or state["consumed"].item() != start * accum:
            raise ValueError("checkpoint cursor mismatch")
        restore_adamw(model, opt, scaler, state)
        del state
    # Compile the loss and decoder before wrapping. Keep collectives and storage outside the graph.
    torch._dynamo.config.optimize_ddp = False
    compiled = torch.compile(model, backend="inductor", fullgraph=True, dynamic=False)
    ddp = DistributedDataParallel(
        compiled,
        device_ids=[local],
        gradient_as_bucket_view=True,
        broadcast_buffers=False,
        bucket_cap_mb=cfg["bucket_mb"],
    )
    if cfg["bf16_reduce"]:
        ddp.register_comm_hook(None, bf16_compress_hook)
    if local == 0:
        archive.mkdir(parents=True, exist_ok=True)
        with connect(run) as space:
            store_counter(space, "/control/ready", 1)
    dist.barrier(device_ids=[local])
    torch.cuda.synchronize()
    if start == total:
        return
    losses = torch.zeros(total - start, device="cuda")
    torch.cuda.reset_peak_memory_stats()
    targets = []
    elapsed = checkpoint_seconds = 0.0
    measured = 0
    step = start
    wall = time.perf_counter()
    while step < total:
        target = watch_reach(run, "/control/requested", step + 1)
        if not step < target <= total:
            raise ValueError("invalid checkpoint target")
        targets.append(target)
        first_measured = max(step, start + warmup)
        for n in range(step, target):
            if n == first_measured:
                torch.cuda.synchronize()
                dist.barrier(device_ids=[local])
                torch.cuda.synchronize()
                before = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            for micro in range(accum):
                batch = data[n * accum + micro].long()
                with ddp.no_sync() if micro + 1 < accum else nullcontext():
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        loss = ddp(batch[:, :-1], batch[:, 1:]) / accum
                    loss.backward()
                    losses[n - start].add_(loss.detach())
            opt.step()
        torch.cuda.synchronize()
        if target > first_measured:
            elapsed += time.perf_counter() - before
            measured += target - first_measured
        if not torch.isfinite(losses[step - start : target - start]).all():
            raise RuntimeError("non-finite loss")
        if not torch._dynamo.utils.counters["stats"]["unique_graphs"]:
            raise RuntimeError("no compiled graph executed")
        save_begin = time.perf_counter()
        snapshot = f"{job['session']}-{target}"
        if local == 0:
            fields = live_training_fields(
                model, opt, scaler, step=target, consumed=target * accum, accumulated=0
            )
            with connect(archive / (snapshot + ".pending"), create=True) as saved:
                write_config(
                    saved,
                    "/checkpoint/",
                    dict(
                        job=job["job"], pod=pod, pods=job["pods"], config=cfg, snapshot=snapshot, step=target
                    ),
                )
                # The snapshot is immutable. Only the published slot needs storage.
                root = f"/training/slot/@uint8:{target % 2}/"
                for name, tensor in fields.items():
                    write_tensor(saved, root + field_path(name), tensor)
                write_tensor(saved, "/training/published", torch.tensor(target, dtype=torch.uint64))
            del fields
        root = f"/pod/@uint32:{pod}/rank/@uint32:{rank}/"
        with connect(run) as space:
            _value(space, root + "sample").copy_(offsets[target * accum - 1])
            _value(space, root + "loss").copy_(losses[target - start - 1])
            store_counter(space, root + "published", target)
        if local == 0 and finish is not None:
            finish(run, archive, job, cfg, target)
        watch_reach(run, "/control/committed", target)
        checkpoint_seconds += time.perf_counter() - save_begin
        step = target
    end = time.perf_counter()
    graphs = torch._dynamo.utils.counters["stats"]["unique_graphs"]
    times = reduce_max([elapsed, checkpoint_seconds, end - wall, torch.cuda.max_memory_allocated(), graphs])
    dist.all_reduce(losses)
    if rank == 0:
        tokens = world * cfg["batch"] * cfg["length"] * accum
        rate = tokens * measured / times[0] if measured else 0
        result = dict(
            variant=variant,
            targets=targets,
            gpu=torch.cuda.get_device_name(),
            torch_version=torch.__version__,
            compile_backend="inductor",
            world=world,
            config=cfg,
            start=start,
            measured=measured,
            parameters=sum(p.numel() for p in model.parameters()),
            tokens_per_step=tokens,
            step_ms=1000 * times[0] / measured if measured else None,
            train_s=times[0],
            checkpoint_s=times[1],
            loop_s=times[2],
            peak_allocated_gib=times[3] / 2**30,
            graphs_max=int(times[4]),
            tokens_s=rate if measured else None,
            flops_per_token=flops_per_token(cfg),
            mfu=rate * flops_per_token(cfg) / (world * cfg["peak_tflops"] * 1e12) if measured else None,
            losses=(losses / world).tolist(),
        )
        print("BENCH " + json.dumps(result), flush=True)
