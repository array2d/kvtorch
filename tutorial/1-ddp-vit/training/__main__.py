import os
import sys
import time
from datetime import timedelta

import torch
import torch.distributed as distributed
from torch.nn.parallel import DistributedDataParallel

from kvtorch.host_tensor_mapping import borrowed_tensor
from kvtorch.published_record import commit_record, published_number, snapshot_record
from kvtorch.shared_space import connect, exclusive
from kvtorch.training_state_binding import training_fields
from model_loader import load_model_builder

CONFIGURATION = ("channels", "patch", "image", "tokens", "features", "heads", "hidden", "layers",
                 "actions", "processes", "local_batch", "accumulation", "batches_per_epoch",
                 "epochs", "learning_rate", "seed")


def configuration(space):
    return {name: int(borrowed_tensor(space, "/configuration/" + name).item()) for name in CONFIGURATION}


def wait(directory, role, number, names):
    while True:
        with connect(directory) as space:
            if published_number(space, role) >= number:
                return snapshot_record(space, role, number, names)
        time.sleep(0.02)


def wait_while_paused(directory):
    while True:
        with connect(directory) as space:
            if not int(borrowed_tensor(space, "/control/paused").item()):
                return
        time.sleep(0.05)


def restore(model, optimizer, state, device):
    for name, parameter in model.named_parameters():
        parameter.data.copy_(state[f"parameter.{name}"].to(device))
    for parameter, name in zip(model.parameters(), [name for name, _ in model.named_parameters()]):
        optimizer.state[parameter] = dict(
            step=state[f"optimizer.{name}.step"], exp_avg=state[f"optimizer.{name}.exp_avg"].to(device),
            exp_avg_sq=state[f"optimizer.{name}.exp_avg_sq"].to(device))


def main():
    directory = sys.argv[1]
    backend = sys.argv[2] if len(sys.argv) > 2 else "nccl"
    rank = int(os.environ["RANK"])
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]) if backend == "nccl" else 0)
    torch.cuda.set_device(device)
    distributed.init_process_group(backend, timeout=timedelta(seconds=90))
    with connect(directory) as space:
        settings = configuration(space)
        begin = published_number(space, "training")
    model = load_model_builder()(settings).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], foreach=False)
    with connect(directory) as space:
        names = sorted(space.list("/training/0/"))
        state = snapshot_record(space, "training", begin, names)
    restore(model, optimizer, state, device)
    for name, parameter in model.named_parameters():
        if state[f"gradient_present.{name}"].item():
            parameter.grad = state[f"gradient.{name}"].to(device)
    network = DistributedDataParallel(model, device_ids=[device.index])
    batch = settings["local_batch"]
    partition = slice(rank * batch, (rank + 1) * batch)
    distributed.barrier()
    for number in range(begin + 1, settings["epochs"] * settings["batches_per_epoch"] + 1):
        wait_while_paused(directory)
        trajectory = wait(directory, "reinforcement_learning", number,
                          ("action", "reward", "behavior_log_probability", "policy_step"))
        data = wait(directory, "dataloader", number, ("image",))
        statistics = optimizer.state[next(model.parameters())]
        if trajectory["policy_step"].item() != float(statistics["step"]):
            raise ValueError("stale behavior policy")
        action = trajectory["action"][partition].to(device)
        reward = trajectory["reward"][partition].to(device)
        previous = trajectory["behavior_log_probability"][partition].to(device)
        current = network(data["image"][partition].to(device)).log_softmax(1)
        ratio = (current.gather(1, action[:, None])[:, 0] - previous).exp()
        loss = -(ratio * reward).mean()
        (loss / settings["accumulation"]).backward()
        accumulated = number % settings["accumulation"]
        if not accumulated:
            optimizer.step()
        metrics = torch.stack((reward.mean(), loss.detach()))
        distributed.all_reduce(metrics)
        metrics /= settings["processes"]
        extra = dict(step=torch.tensor(float(statistics["step"])),
                     accumulated=torch.tensor(accumulated, dtype=torch.int64),
                     epoch=torch.tensor(number // settings["batches_per_epoch"], dtype=torch.int64),
                     consumed=torch.tensor(number, dtype=torch.int64),
                     reward=torch.tensor(float(metrics[0])), loss=torch.tensor(float(metrics[1])))
        fields = training_fields(model, optimizer, extra)
        if rank == 0:
            with connect(directory) as space:
                commit_record(space, "training", number, fields)
        if not accumulated:
            optimizer.zero_grad(set_to_none=True)
    distributed.barrier()
    distributed.destroy_process_group()


if __name__ == "__main__":
    main()
