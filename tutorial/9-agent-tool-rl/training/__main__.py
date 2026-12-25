import math
import os
import sys
from contextlib import ExitStack
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.distributed as distributed
from torch.nn.parallel import DistributedDataParallel
from torchvision.models.vision_transformer import VisionTransformer

from kvtorch.kvspace import (
    connect,
    exclusive,
    load_counter,
    published_number,
    store_counter,
    watch,
    watch_reach,
)
from kvtorch.kvtorch import (
    RegisteredAdamW,
    _value,
    commit_state,
    read_ring,
    read_state,
    read_training_state,
    restore_adamw,
    scalars,
    training_progress,
)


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


def ready(directory, local, network, begin, image_size):
    if begin:
        # Our fixed ViTs have no mutable buffers. Rebuild DDP buckets before
        # replay so gradient reductions follow the uninterrupted order.
        if any(p.grad is not None for p in network.parameters()):
            raise ValueError("cluster recovery requires an optimizer boundary")
        with torch.random.fork_rng(devices=[local]):
            network(torch.zeros(1, 3, image_size, image_size, device=f"cuda:{local}")).sum().backward()
        network.zero_grad(set_to_none=True)
    dist.barrier(device_ids=[local])
    if local == 0:
        with connect(Path(directory).parent) as space:
            store_counter(space, "/control/ready", 1)


def vision_report(directory, local, number, partition, loss, ring):
    with connect(directory) as space:
        ids = read_ring(space, ring, number, ("sample",))["sample"][partition]
    report(Path(directory).parent, local, number, ids, loss)


def admit(directory, number, rank):
    if rank:
        watch_reach(directory, "/control/admitted", number)
        return
    watch_reach(directory, "/reinforcement_learning/written", number)
    with connect(directory) as kvspace:
        if load_counter(kvspace, "/control/admitted") == number:
            return
    watch(directory, "/control/paused", lambda paused: not paused)
    with connect(directory) as kvspace:
        store_counter(kvspace, "/control/admitted", number)


def inputs(directory, number, partition, device, step):
    with connect(directory) as kvspace:
        trajectory = read_ring(kvspace, "reinforcement_learning", number,
                               ("action", "reward", "behavior_log_probability", "policy_step"))
        data = read_ring(kvspace, "dataloader", number, ("image",))
    if trajectory["policy_step"].item() != step:
        raise ValueError("stale behavior policy")
    return [value[partition].to(device) for value in (
        data["image"], trajectory["action"], trajectory["reward"], trajectory["behavior_log_probability"])]


def grpo_loss(current, action, reward, previous):
    advantages = (reward - reward.mean(1, keepdim=True)) / (reward.std(1, keepdim=True) + 1e-6)
    chosen = current.gather(3, action.unsqueeze(-1)).squeeze(-1)
    ratio = (chosen - previous).exp()
    unclipped = ratio * advantages
    clipped = ratio.clamp(0.8, 1.2) * advantages
    return -torch.minimum(unclipped, clipped).mean()


def train(directory, device, rank, settings):
    with torch.cuda.device(0):
        torch.cuda.synchronize()
    with torch.cuda.device(0), connect(directory) as kvspace:
        architecture = scalars(kvspace, "/model/")
        begin = published_number(kvspace, "training")
        state = read_training_state(kvspace) if rank else read_state(kvspace, "training")
    torch.manual_seed(settings["seed"])
    scaler = torch.amp.GradScaler("cuda", enabled=settings["mixed_precision"])
    if rank == 0:
        with torch.device("meta"):
            model = VisionTransformer(**architecture)
        optimizer = RegisteredAdamW(model, scaler, state, directory)
    else:
        with torch.device(device):
            model = VisionTransformer(**architecture)
        optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], foreach=False)
        restore_adamw(model, optimizer, scaler, state)
    step = state["step"].item()
    del state
    if settings["compiled"]:
        model.compile()
    network = DistributedDataParallel(model, device_ids=[device.index], init_sync=False)
    batch = settings["local_batch"]
    partition = slice(rank * batch, (rank + 1) * batch)
    multi = "pods" in settings
    if multi:
        ready(directory, rank, network, begin, architecture["image_size"])
    total = settings["epochs"] * settings["batches_per_epoch"]
    print(f"rank={rank} resume={begin} learning_rate={optimizer.param_groups[0]['lr']}", flush=True)
    for number in range(begin + 1, total + 1):
        if multi:
            watch_reach(Path(directory).parent, "/control/requested", (number - 1) // settings["accumulation"] + 1)
        admit(directory, number, rank)
        images, action, reward, previous = inputs(directory, number, partition, device, step)
        torch.manual_seed(settings["seed"] + number * distributed.get_world_size() + distributed.get_rank())
        accumulated = number % settings["accumulation"]
        with ExitStack() as release:
            pending = [(parameter, parameter.grad) for parameter in model.parameters() if parameter.grad is not None]
            optimizer.zero_grad(set_to_none=True)
            if rank == 0:
                optimizer.prepare(release, number, step, not accumulated)
            with torch.autocast("cuda", enabled=settings["mixed_precision"]):
                logits = network(images)
            current = logits.float().log_softmax(1)[:, None, None, :].expand(
                -1, action.shape[1], action.shape[2], -1)
            loss = grpo_loss(current, action, reward, previous)
            scaler.scale(loss / settings["accumulation"]).backward()
            for parameter, gradient in pending:
                parameter.grad.add_(gradient)
            del pending
            if not accumulated:
                scaler.step(optimizer)
                scaler.update()
                step = int(optimizer.state[next(model.parameters())]["step"].item())
            metrics = optimizer.batch_metrics(number, scaler) if rank == 0 else torch.empty(2, device=device)
            torch.stack((reward.mean(), loss.detach()), out=metrics)
            if multi:
                vision_report(directory, rank, number, partition, loss, "dataloader")
            distributed.all_reduce(metrics)
            metrics /= distributed.get_world_size()
            if rank == 0:
                torch.cuda.current_stream().synchronize()
                fields = training_progress(model, optimizer, scaler, step=step, accumulated=accumulated,
                                           epoch=number // settings["batches_per_epoch"], consumed=number)
                commit_state(directory, "training", number, fields)
                del fields
                if multi:
                    print(f"pod={settings['pod']} published={number} step={step} loss={metrics[-1].item():.8g}", flush=True)
            if not accumulated:
                optimizer.zero_grad(set_to_none=True)


def main(directory):
    rank = int(os.environ["LOCAL_RANK"])
    with connect(directory) as kvspace:
        settings = scalars(kvspace, "/configuration/")
    workers = settings["processes"]
    if (int(os.environ["LOCAL_WORLD_SIZE"]) != workers or
            int(os.environ["WORLD_SIZE"]) != workers * settings.get("pods", 1) or
            int(os.environ["RANK"]) != settings.get("pod", 0) * workers + rank):
        raise ValueError("rank and configured topology disagree")
    device = torch.device("cuda", 0 if settings["shared_device"] else int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    with exclusive(directory, f"training-{rank}"):
        distributed.init_process_group("gloo" if settings["shared_device"] else "nccl", timeout=timedelta(seconds=180))
        try:
            train(directory, device, rank, settings)
            if "pods" in settings:
                print(f"rank={distributed.get_rank()} device={device} complete", flush=True)
        finally:
            distributed.destroy_process_group()


if __name__ == "__main__":
    main(sys.argv[1])
