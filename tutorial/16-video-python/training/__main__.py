"""Eight-frame luma restoration with a held-out source and global snapshots."""

import ctypes as C
import hashlib
import json
import os
import sys
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn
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

if __package__:
    from .input_video import VARIANT, batches, load_cache
else:
    from input_video import VARIANT, batches, load_cache


class Telemetry:
    """Sample the physical device for this CUDA rank. NVML GPU activity includes all contexts."""

    class Rates(C.Structure):
        _fields_ = [("gpu", C.c_uint), ("memory", C.c_uint)]

    def __init__(self, local):
        self.lib = C.CDLL("libnvidia-ml.so.1")
        self.handle = C.c_void_p()
        uuid = str(torch.cuda.get_device_properties(local).uuid)
        if not uuid.startswith("GPU-"):
            uuid = "GPU-" + uuid
        self.check(self.lib.nvmlInit_v2())
        self.check(self.lib.nvmlDeviceGetHandleByUUID(uuid.encode(), C.byref(self.handle)))

    @staticmethod
    def check(status):
        if status:
            raise RuntimeError(f"NVML error {status}")

    def sample(self):
        rates = self.Rates()
        dec, period = C.c_uint(), C.c_uint()
        self.check(self.lib.nvmlDeviceGetUtilizationRates(self.handle, C.byref(rates)))
        self.check(self.lib.nvmlDeviceGetDecoderUtilization(self.handle, C.byref(dec), C.byref(period)))
        return rates.gpu, dec.value


class Restore(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.entry = nn.Conv2d(8, width, 3, padding=1)
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(width, width, 3, padding=1), nn.ReLU(), nn.Conv2d(width, width, 3, padding=1)
            )
            for _ in range(3)
        )
        self.exit = nn.Conv2d(width, 1, 3, padding=1)
        nn.init.zeros_(self.exit.weight)
        nn.init.zeros_(self.exit.bias)

    def forward(self, slot):
        # The first operation consumes the borrowed uint8 CUDA view.
        x = slot[:, :8].float() / 255

        h = self.entry(x - 0.5)
        for block in self.blocks:
            h = h + block(h)
        return x[:, 4:5] + self.exit(h).float()


def train(run, archive, local, rank, world):
    with connect(run) as space:
        cfg = read_config(space, "/configuration/")
        job = read_config(space, "/job/")
    pod = job["pod"]
    start = job["restore"]["step"]
    total, batch, warmup = cfg["steps"], cfg["batch"], cfg["warmup"]
    valid = cfg.get("eval_batch", batch)
    if (
        world != cfg["workers_per_pod"] * job["pods"]
        or rank != pod * cfg["workers_per_pod"] + local
        or not 0 < world * batch <= 375
        or not 0 < valid <= batch
        or world * valid > 75
        or cfg.get("peak_tflops", 312) <= 0
        or not 0 < warmup < total
        or cfg["accumulation"] != 1
        or cfg["decoder"] != "h264"
    ):
        raise ValueError("invalid video schedule")
    offset = rank * batch + torch.arange(batch)
    ids = (cfg["seed"] + torch.arange(start, total)[:, None] * world * batch + offset) * 73 % 375
    # Keep a fixed slot shape. Only the first valid examples contribute to PSNR.
    evaluation = 375 + rank * valid + torch.arange(batch) % valid
    ids = torch.cat([ids, evaluation[None]])
    digest, cache = load_cache(run, cfg)
    copies = [None] * world
    dist.all_gather_object(copies, digest)
    if len(set(copies)) != 1:
        raise ValueError("different pod caches")
    occupancy = []
    source = batches(run, cache, ids, cfg, rank, local, occupancy)
    torch.manual_seed(cfg["seed"])
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = cfg.get("autotune", False)
    model = Restore(cfg["width"]).to("cuda", memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], fused=True)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    if start:
        restore = job["restore"]
        with connect(archive / restore["snapshot"]) as saved:
            if (
                read_config(saved, "/checkpoint/")
                != dict(job=job["job"], pods=job["pods"], pod=pod, config=cfg, **restore)
                or published_number(saved, "training") != start
                or read_config(saved, "/source/")["sha256"] != digest
            ):
                raise ValueError("snapshot mismatch")
            state = read_state(saved, "training")
        restore_adamw(model, opt, scaler, state)
    torch._dynamo.config.optimize_ddp = False
    ddp = DistributedDataParallel(
        torch.compile(model, backend="inductor", fullgraph=True, dynamic=False),
        device_ids=[local],
        broadcast_buffers=False,
    )
    if local == 0:
        archive.mkdir(parents=True, exist_ok=True)
        with connect(run) as space:
            store_counter(space, "/control/ready", 1)
    if start == total:
        return
    trace = hashlib.sha256(ids.numpy())
    monitor = Telemetry(local)
    samples = []
    durations = []
    if VARIANT == "cpp" and cfg.get("python_prefetch"):
        raise ValueError("python_prefetch requires the Python decoder")

    elapsed = waiting = saving = 0.0
    measured = 0
    losses = torch.zeros(total - start, device="cuda")
    step = start
    while step < total:
        target = watch_reach(run, "/control/requested", step + 1)
        if not step < target <= total:
            raise ValueError("invalid target")
        first = max(step, start + warmup)
        for n in range(step, target):
            if n == first:
                torch.cuda.synchronize()
                dist.barrier(device_ids=[local])
                torch.cuda.synchronize()
                begin = time.perf_counter()
            tick = time.perf_counter()
            with next(source) as slot:
                if n >= first:
                    waiting += time.perf_counter() - tick
                    if (n - first) % max(1, (total - warmup) // 31) == 0:
                        samples.append(monitor.sample())
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = (ddp(slot) - slot[:, 8:9].float() / 255).square().mean()
                loss.backward()
                opt.step()
                losses[n - start] = loss.detach()
            if n >= first:
                durations.append(time.perf_counter() - tick)
        torch.cuda.synchronize()
        if target > first:
            elapsed += time.perf_counter() - begin
            measured += target - first
        if not torch.isfinite(losses).all():
            raise RuntimeError("nonfinite training loss")
        tick = time.perf_counter()
        snapshot = f"{job['session']}-{target}"
        if local == 0:
            fields = live_training_fields(model, opt, scaler, step=target, consumed=target, accumulated=0)
            with connect(archive / (snapshot + ".pending"), create=True) as saved:
                write_config(
                    saved,
                    "/checkpoint/",
                    dict(
                        job=job["job"], pods=job["pods"], pod=pod, config=cfg, snapshot=snapshot, step=target
                    ),
                )
                write_config(saved, "/source/", dict(sha256=digest))
                for name, value in fields.items():
                    write_tensor(saved, f"/training/slot/@uint8:{target % 2}/" + field_path(name), value)
                write_tensor(saved, "/training/published", torch.tensor(target, dtype=torch.uint64))
        with connect(run) as space:
            root = f"/pod/@uint32:{pod}/rank/@uint32:{rank}/"
            _value(space, root + "sample").copy_(ids[target - start - 1])
            _value(space, root + "loss").copy_(losses[target - start - 1])
            store_counter(space, root + "published", target)
        watch_reach(run, "/control/committed", target)
        saving += time.perf_counter() - tick
        step = target
    with torch.no_grad():
        with next(source) as slot:
            slot = slot[:valid]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(slot).clamp(0, 1)
            y = slot[:, 8:9].float() / 255
            mse = torch.stack(
                [((slot[:, 4:5].float() / 255) - y).square().mean(), (pred - y).square().mean()]
            )
        if next(source, None) is not None:
            raise ValueError("extra batches")
        dist.all_reduce(mse)
        psnr = (-10 * torch.log10(mse / world)).tolist()
    dist.all_reduce(losses)
    dist.all_gather_object(copies, trace.hexdigest())
    times = torch.tensor(
        [elapsed, waiting, saving, torch.cuda.max_memory_allocated()], device="cuda", dtype=torch.float64
    )
    dist.all_reduce(times, op=dist.ReduceOp.MAX)
    seconds, fetch_s, save_s, peak = times.tolist()
    rates = torch.tensor(samples, dtype=torch.float64, device="cuda").reshape(-1, 2).sum(dim=0)
    dist.all_reduce(rates)
    gpu, decoder = (rates / (world * max(len(samples), 1))).tolist()
    monitor.check(monitor.lib.nvmlShutdown())
    latency = torch.tensor(durations, dtype=torch.float64, device="cuda")
    if measured:
        dist.all_reduce(latency, op=dist.ReduceOp.MAX)
    state_hash = hashlib.sha256()
    for key, value in sorted(
        live_training_fields(model, opt, scaler, step=total, consumed=total, accumulated=0).items()
    ):
        state_hash.update(str((key, tuple(value.shape), value.dtype)).encode())
        state_hash.update(value.cpu().contiguous().numpy())
    hashes = [None] * world
    dist.all_gather_object(hashes, state_hash.hexdigest())
    if len(set(hashes)) != 1:
        raise ValueError("rank state mismatch")
    graphs = torch._dynamo.utils.counters["stats"]["unique_graphs"]
    if graphs != 1:
        raise RuntimeError("expected one compiled graph per rank")
    if VARIANT == "cpp":
        slots = int(cfg.get("ring_slots", 16)) if "source_height" in cfg else 2
        depth = torch.tensor(occupancy[warmup:-1], device="cuda", dtype=torch.int64)
        counters = torch.stack((depth.sum(), (depth == 0).sum(), (depth == slots).sum()))
        dist.all_reduce(counters)
        count = world * measured
        if rank == 0 and count:
            total_depth, empty, full = counters.tolist()
            print("RING", json.dumps(dict(mean_ready=total_depth / count, empty=empty,
                                          full=full, observations=count, slots=slots,
                                          reused_batches=max(0, total - start - slots))), flush=True)
    if rank == 0:
        # Each convolution contributes forward and weight gradient. Only the first
        # has no input gradient. Count the nominal dense 3x3 padded footprint.
        d = cfg["width"]
        flops = 2 * 180 * 320 * 9 * (2 * 8 * d + 3 * (6 * d * d + d))
        rate = world * batch * measured / seconds if measured else None
        result = dict(
            model_flops_per_clip=flops,
            mfu=rate * flops / (world * cfg.get("peak_tflops", 312) * 1e12) if measured else None,
            validation_clips=world * valid,
            variant="prefetch" if cfg.get("python_prefetch") else VARIANT,
            state_sha256=hashes[0],
            gpu_busy_pct=gpu,
            decoder_busy_pct=decoder,
            samples_per_gpu=len(samples),
            world=world,
            config=cfg,
            start=start,
            measured=measured,
            compile_backend="inductor",
            graphs=graphs,
            cache=digest,
            sample_ids_sha256=hashlib.sha256("".join(copies).encode()).hexdigest(),
            max_rank_step_ms=(latency * 1000).tolist(),
            train_s=seconds,
            clips_s=rate,
            fetch_s=fetch_s,
            checkpoint_s=save_s,
            peak_mib=peak / 2**20,
            baseline_psnr=psnr[0],
            restored_psnr=psnr[1],
            first_loss=(losses[0] / world).item(),
            last_loss=(losses[-1] / world).item(),
            loss_sha256=hashlib.sha256((losses / world).cpu().numpy()).hexdigest(),
        )
        print("VIDEO " + json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    local, rank, world = (int(os.environ[k]) for k in ("LOCAL_RANK", "RANK", "WORLD_SIZE"))
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", timeout=timedelta(seconds=300))
    try:
        train(Path(sys.argv[1]), Path(sys.argv[2]), local, rank, world)
    finally:
        dist.destroy_process_group()
