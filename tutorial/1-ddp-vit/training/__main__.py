import os
import sys
from contextlib import ExitStack
from datetime import timedelta

import torch
import torch.distributed as distributed
from torch.nn.parallel import DistributedDataParallel
from torchvision.models.vision_transformer import VisionTransformer

from kvtorch.host_tensor_mapping import scalars
from kvtorch.published_record import commit_state, published_number, read_state
from kvtorch.shared_ring_buffer import read_ring
from kvtorch.shared_space import connect, exclusive
from kvtorch.shared_watch import load_counter, store_counter, watch, watch_reach
from kvtorch.training_state_binding import RegisteredAdamW, live_training_fields, restore_adamw


def admit(directory, number, rank):
    if rank:
        watch_reach(directory, "/control/admitted", number)
        return
    watch_reach(directory, "/reinforcement_learning/written", number)
    with connect(directory) as space:
        if load_counter(space, "/control/admitted") == number:
            return
    watch(directory, "/control/paused", lambda paused: not paused)
    with connect(directory) as space:
        store_counter(space, "/control/admitted", number)


def inputs(directory, number, partition, device, step):
    with connect(directory) as space:
        trajectory = read_ring(space, "reinforcement_learning", number,
                               ("action", "reward", "behavior_log_probability", "policy_step"))
        data = read_ring(space, "dataloader", number, ("image",))
    if trajectory["policy_step"].item() != step:
        raise ValueError("stale behavior policy")
    return [value[partition].to(device) for value in (
        data["image"], trajectory["action"], trajectory["reward"], trajectory["behavior_log_probability"])]


def train(directory, device, rank, settings):
    with connect(directory) as space:
        architecture = scalars(space, "/model/")
        begin = published_number(space, "training")
        state = read_state(space, "training")
    torch.manual_seed(settings["seed"])
    registered = settings["device_mapping"] and rank == 0
    scaler = torch.amp.GradScaler("cuda", enabled=settings["mixed_precision"])
    if registered:
        torch.cuda.synchronize()
        with torch.device("meta"):
            model = VisionTransformer(**architecture)
        optimizer = RegisteredAdamW(model, scaler, state, directory)
    else:
        model = VisionTransformer(**architecture).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], foreach=False)
        restore_adamw(model, optimizer, scaler, state)
    step = state["step"].item()
    del state
    if settings["compiled"]:
        model.compile()
    network = DistributedDataParallel(model, device_ids=[device.index], init_sync=not settings["device_mapping"])
    batch = settings["local_batch"]
    partition = slice(rank * batch, (rank + 1) * batch)
    total = settings["epochs"] * settings["batches_per_epoch"]
    print(f"rank={rank} resume={begin} learning_rate={optimizer.param_groups[0]['lr']}", flush=True)
    for number in range(begin + 1, total + 1):
        admit(directory, number, rank)
        images, action, reward, previous = inputs(directory, number, partition, device, step)
        torch.manual_seed(settings["seed"] + number * settings["processes"] + rank)
        accumulated = number % settings["accumulation"]
        with ExitStack() as release:
            pending = []
            if settings["device_mapping"]:
                pending = [(parameter, parameter.grad) for parameter in model.parameters() if parameter.grad is not None]
                optimizer.zero_grad(set_to_none=True)
            if registered:
                optimizer.prepare(release, number, step, not accumulated)
            with torch.autocast("cuda", enabled=settings["mixed_precision"]):
                logits = network(images)
            current = logits.float().log_softmax(1)
            ratio = (current.gather(1, action[:, None])[:, 0] - previous).exp()
            loss = -(ratio * reward).mean()
            scaler.scale(loss / settings["accumulation"]).backward()
            for parameter, gradient in pending:
                parameter.grad.add_(gradient)
            del pending
            if not accumulated:
                scaler.step(optimizer)
                scaler.update()
                step = int(optimizer.state[next(model.parameters())]["step"].item())
            metrics = torch.stack((reward.mean(), loss.detach()))
            distributed.all_reduce(metrics)
            metrics /= settings["processes"]
            if rank == 0:
                fields = live_training_fields(model, optimizer, scaler, step=step, accumulated=accumulated,
                                              epoch=number // settings["batches_per_epoch"], consumed=number,
                                              reward=metrics[0], loss=metrics[1])
                commit_state(directory, "training", number, fields)
                del fields
            if not accumulated:
                optimizer.zero_grad(set_to_none=True)


def main(directory):
    rank = int(os.environ["RANK"])
    with connect(directory) as space:
        settings = scalars(space, "/configuration/")
    if any(int(os.environ[key]) != settings["processes"] for key in ("WORLD_SIZE", "LOCAL_WORLD_SIZE")):
        raise ValueError("training requires the configured group on a single host")
    device = torch.device("cuda", 0 if settings["shared_device"] else int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    with exclusive(directory, f"training-{rank}"):
        distributed.init_process_group("gloo" if settings["shared_device"] else "nccl", timeout=timedelta(seconds=180))
        try:
            train(directory, device, rank, settings)
        finally:
            distributed.destroy_process_group()


if __name__ == "__main__":
    main(sys.argv[1])
