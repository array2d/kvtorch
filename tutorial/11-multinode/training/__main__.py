"""Training owns all tensor communication. One DDP worker per pod for this example."""
import sys
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from kvtorch.config import read_config
from kvtorch.kvspace import connect, exclusive, published_number, store_counter, watch_reach
from kvtorch.kvtorch import (
    commit_state, initialize_adamw, live_training_fields, read_state, reserve_state, restore_adamw,
)


def train(run, archive, device):
    with connect(run) as space:
        cfg = read_config(space, "/configuration/")
        job = read_config(space, "/job/")
    if job["pod"] != dist.get_rank() or job["pods"] != dist.get_world_size():
        raise ValueError("DDP topology differs from control membership")
    torch.manual_seed(cfg["seed"])
    model = torch.nn.Linear(cfg["features"], 1, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["optimizer"]["lr"],
                            betas=tuple(cfg["optimizer"]["betas"]), foreach=False)
    scaler = torch.amp.GradScaler(device.type, enabled=False)
    step = job["restore"]["step"]
    if step:
        with connect(archive / job["restore"]["snapshot"]) as saved:
            record = read_config(saved, "/checkpoint/")
            if (record != dict(job=job["job"], pod=job["pod"], pods=job["pods"],
                               config=cfg, **job["restore"]) or published_number(saved, "training") != step):
                raise ValueError("local archive differs from global manifest")
            state = read_state(saved, "training")
            if state["step"].item() != step or state["consumed"].item() != step:
                raise ValueError("local step differs from global manifest")
            restore_adamw(model, opt, scaler, state)
    else:
        initialize_adamw(model, opt)
        state = live_training_fields(model, opt, scaler, step=0, consumed=0, accumulated=0)
    with connect(run / "live", create=True) as space:
        reserve_state(space, "training", state, step, indexed=True)
    del state
    network = DistributedDataParallel(model, device_ids=[device.index] if device.type == "cuda" else None)
    with connect(run) as space:
        store_counter(space, "/control/ready", 1)
    print(f"rank={job['pod']} restored={step} backend={dist.get_backend()} device={device}", flush=True)
    while step < cfg["steps"]:
        target = watch_reach(run, "/control/requested", step + 1)
        for n in range(step + 1, target + 1):
            # The synthetic shard is deterministic for (seed, step, pod).
            seed = cfg["seed"] + (n - 1) * job["pods"] + job["pod"]
            generator = torch.Generator(device=device).manual_seed(seed)
            x = torch.randn(cfg["batch"], cfg["features"], generator=generator, device=device)
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(network(x), x.sum(dim=1, keepdim=True))
            loss.backward()
            opt.step()
            fields = live_training_fields(model, opt, scaler, step=n, consumed=n, accumulated=0)
            commit_state(run / "live", "training", n, fields)
        watch_reach(run, "/control/committed", target)
        step = target


if __name__ == "__main__":
    run, archive, endpoint = sys.argv[1:]
    torch.set_num_threads(1)
    with connect(run) as space:
        job = read_config(space, "/job/")
        backend = read_config(space, "/configuration/").get("backend", "gloo")
    if backend == "nccl":
        if not torch.cuda.is_available() or not dist.is_nccl_available():
            raise RuntimeError("NCCL training requires a visible GPU and a PyTorch build with NCCL")
        torch.cuda.set_device(0)
        device = torch.device("cuda", 0)
    elif backend == "gloo":
        device = torch.device("cpu")
    else:
        raise ValueError(f"unsupported training backend {backend!r}")
    with exclusive(run, "training"):
        dist.init_process_group(backend, init_method="tcp://" + endpoint, rank=job["pod"],
                                world_size=job["pods"], timeout=timedelta(seconds=120))
        try:
            train(Path(run), Path(archive), device)
        finally:
            dist.destroy_process_group()
