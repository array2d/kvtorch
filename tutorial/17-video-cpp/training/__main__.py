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

from kvtorch.config import read_config
from kvtorch.kvspace import connect, next_step
from kvtorch.kvtorch import _value, publish_rank_step, register_replica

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


def train(run, local, rank, world):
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
    model = Restore(cfg["width"]).to(memory_format=torch.channels_last)
    opt = register_replica(run, model, local, cfg["lr"], start, digest)
    torch._dynamo.config.optimize_ddp = False
    ddp = DistributedDataParallel(
        torch.compile(model, backend="inductor", fullgraph=True, dynamic=False),
        device_ids=[local],
        broadcast_buffers=False,
    )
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
    first = start + warmup
    for number in range(start, total):
        pause = time.perf_counter()
        next_step(run)
        saving += time.perf_counter() - pause
        if number == first:
            dist.barrier(device_ids=[local])
            torch.cuda.synchronize()
        tick = time.perf_counter()
        with next(source) as slot:
            if number >= first:
                waiting += time.perf_counter() - tick
                if (number - first) % max(1, (total - warmup) // 31) == 0:
                    samples.append(monitor.sample())
            opt.zero_grad(set_to_none=False)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = (ddp(slot) - slot[:, 8:9].float() / 255).square().mean()
            loss.backward()
            opt.step()
            losses[number - start] = loss.detach()
        torch.cuda.synchronize()
        if number >= first:
            durations.append(time.perf_counter() - tick)
            elapsed += durations[-1]
            measured += 1
        publish_rank_step(run, local, number + 1, ids[number - start], loss, pod)
    pause = time.perf_counter()
    next_step(run)
    saving += time.perf_counter() - pause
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
    with connect(run / "model") as kvspace:
        state_hash = bytes(_value(kvspace, "/state_sha256").tolist()).hex()
    hashes = [None] * world
    dist.all_gather_object(hashes, state_hash)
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
        train(Path(sys.argv[1]), local, rank, world)
    finally:
        dist.destroy_process_group()
