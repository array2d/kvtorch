import argparse
import os
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as distributed
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, TensorDataset

from kvtorch.storage import allocate, commit, connect, exclusive, progress, reserve, snapshot, tensor

CONFIGURATION = dict(features=32, actions=4, local_batch=32, accumulation=2, batches_per_epoch=8,
                     epochs=4, learning_rate=0.04, seed=117)
STATE = ("weight", "gradient", "first_moment", "second_moment", "step", "accumulated",
         "epoch", "consumed", "reward", "loss")
TRAJECTORY = ("action", "reward", "behavior_log_probability", "policy_step")


def configuration(space):
    return {key: tensor(space, "/configuration/" + key).item() for key in (*CONFIGURATION, "processes")}


def policy(settings):
    return torch.nn.Linear(settings["features"], settings["actions"], bias=False)


def total(settings):
    return settings["epochs"] * settings["batches_per_epoch"]


def initialize(directory, processes):
    settings = dict(CONFIGURATION, processes=processes)
    torch.manual_seed(settings["seed"])
    weight = policy(settings).weight.detach()
    batch = settings["local_batch"] * processes
    with connect(directory, create=True) as space:
        for key, value in settings.items():
            allocate(space, "/configuration/" + key, torch.tensor(value))
        reserve(space, "loader", total(settings), dict(
            context=torch.zeros(batch, settings["features"]), sample=torch.zeros(batch, dtype=torch.int64),
            target=torch.zeros(batch, dtype=torch.int64)))
        reserve(space, "actor", total(settings), dict(
            action=torch.zeros(batch, dtype=torch.int64), reward=torch.zeros(batch),
            behavior_log_probability=torch.zeros(batch), policy_step=torch.tensor(0)))
        reserve(space, "training", total(settings), dict(
            weight=weight, gradient=torch.zeros_like(weight), first_moment=torch.zeros_like(weight),
            second_moment=torch.zeros_like(weight), step=torch.tensor(0.), accumulated=torch.tensor(0),
            epoch=torch.tensor(0), consumed=torch.tensor(0), reward=torch.tensor(0.), loss=torch.tensor(0.)))

    with connect(directory) as source, connect(directory / "checkpoint", create=True) as target:
        for key in settings:
            allocate(target, "/configuration/" + key, tensor(source, "/configuration/" + key))
        reserve(target, "training", total(settings), snapshot(source, "training", 0, STATE))


def load(directory, settings, begin):
    batch = settings["local_batch"] * settings["processes"]
    size = batch * settings["batches_per_epoch"]
    generator = torch.Generator().manual_seed(settings["seed"])
    inputs = torch.randn(size, settings["features"], generator=generator)
    teacher = torch.randn(settings["features"], settings["actions"], generator=generator)
    dataset = TensorDataset(torch.arange(size), inputs, (inputs @ teacher).argmax(1))
    for epoch in range(begin // settings["batches_per_epoch"], settings["epochs"]):
        generator.manual_seed(settings["seed"] + epoch)
        loader = DataLoader(dataset, batch_size=batch, shuffle=True, generator=generator)
        for index, (sample, context, target) in enumerate(loader, 1):
            number = epoch * len(loader) + index
            if number > begin:
                with connect(directory) as space:
                    commit(space, "loader", number, dict(sample=sample, context=context, target=target))


def wait(directory, role, number, names):
    while True:
        with connect(directory) as space:
            if progress(space, role) >= number:
                return snapshot(space, role, number, names)
        time.sleep(0.02)


def sample(directory, settings, begin):
    for number in range(begin + 1, total(settings) + 1):
        batch = wait(directory, "loader", number, ("context", "target"))
        state = wait(directory, "training", number - 1, ("weight", "step"))
        probabilities = torch.nn.functional.linear(batch["context"], state["weight"]).log_softmax(1)
        generator = torch.Generator().manual_seed(settings["seed"] + number)
        chosen = torch.multinomial(probabilities.exp(), 1, generator=generator)
        action = chosen[:, 0]
        with connect(directory) as space:
            commit(space, "actor", number, dict(
                action=action, reward=(action == batch["target"]).float() * 2 - 1,
                behavior_log_probability=probabilities.gather(1, chosen)[:, 0],
                policy_step=state["step"].long()))


def checkpoint(directory, settings):
    archive = directory / "checkpoint"
    with connect(archive) as target:
        begin = progress(target, "training")
    for number in range(begin + 1, total(settings) + 1):
        fields = wait(directory, "training", number, STATE)
        with connect(archive) as target:
            commit(target, "training", number, fields)


def restore(settings, state, device):
    model = policy(settings).to(device)
    model.load_state_dict({"weight": state["weight"]})
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], foreach=False)
    optimizer.state[model.weight] = dict(step=state["step"], exp_avg=state["first_moment"].to(device),
                                        exp_avg_sq=state["second_moment"].to(device))
    if state["accumulated"].item():
        model.weight.grad = state["gradient"].to(device)
    return model, optimizer


def train(directory, settings, backend):
    rank = int(os.environ["RANK"])
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]) if backend == "nccl" else 0)
    torch.cuda.set_device(device)
    distributed.init_process_group(backend, timeout=timedelta(seconds=90))
    if distributed.get_world_size() != settings["processes"]:
        raise ValueError("world size differs from the configured batch partition")
    with connect(directory) as space:
        begin = progress(space, "training")
        state = snapshot(space, "training", begin, STATE)
    model, optimizer = restore(settings, state, device)
    network = DistributedDataParallel(model, device_ids=[device.index])
    batch = settings["local_batch"]
    partition = slice(rank * batch, (rank + 1) * batch)
    print(f"rank={rank} host={os.uname().nodename} device={torch.cuda.get_device_properties(device).uuid} "
          f"backend={backend} resume={begin} partition={partition}", flush=True)
    distributed.barrier()
    for number in range(begin + 1, total(settings) + 1):
        trajectory = wait(directory, "actor", number, TRAJECTORY)
        data = wait(directory, "loader", number, ("context",))
        statistics = optimizer.state[model.weight]
        if trajectory["policy_step"].item() != statistics["step"].item():
            raise ValueError("stale behavior policy")
        action = trajectory["action"][partition].to(device)
        reward = trajectory["reward"][partition].to(device)
        previous = trajectory["behavior_log_probability"][partition].to(device)
        current = network(data["context"][partition].to(device)).log_softmax(1)
        ratio = (current.gather(1, action[:, None])[:, 0] - previous).exp()
        loss = -(ratio * reward).mean()
        (loss / settings["accumulation"]).backward()
        accumulated = number % settings["accumulation"]
        if not accumulated:
            optimizer.step()
        metrics = torch.stack((reward.mean(), loss.detach()))
        distributed.all_reduce(metrics)
        metrics /= settings["processes"]
        values = dict(weight=model.weight.detach(), gradient=model.weight.grad,
                      first_moment=statistics["exp_avg"], second_moment=statistics["exp_avg_sq"],
                      step=statistics["step"], accumulated=torch.tensor(accumulated),
                      epoch=torch.tensor(number // settings["batches_per_epoch"]), consumed=torch.tensor(number),
                      reward=metrics[0], loss=metrics[1])
        verify_replicas(values, device)
        if rank == 0:
            with connect(directory) as space:
                commit(space, "training", number, values)
        if not accumulated:
            optimizer.zero_grad(set_to_none=True)
    distributed.barrier()
    print(f"rank={rank} batches={total(settings)} steps={int(statistics['step'])} "
          f"reward={metrics[0].item():.5f} replicas=identical", flush=True)
    distributed.destroy_process_group()


def verify_replicas(values, device):
    flattened = torch.cat([value.detach().to(device).reshape(-1).view(torch.uint8) for value in values.values()])
    primary = flattened.clone()
    distributed.broadcast(primary, src=0)
    mismatch = torch.ne(flattened, primary).any().int()
    distributed.all_reduce(mismatch)
    if mismatch.item():
        raise RuntimeError("replicas differ before commit")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("role", choices=["initialize", "loader", "actor", "training", "checkpoint"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--processes", type=int, default=2)
    parser.add_argument("--backend", choices=["gloo", "nccl"], default="nccl")
    arguments = parser.parse_args()
    directory, role = arguments.directory, arguments.role
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    if role == "initialize":
        initialize(directory, arguments.processes)
        return
    writer = role + os.environ["RANK"] if role == "training" else role
    with exclusive(directory / (writer + ".lock")):
        with connect(directory) as space:
            settings = configuration(space)
            begin = progress(space, role) if role != "checkpoint" else 0
        if role == "training" and begin < total(settings):
            train(directory, settings, arguments.backend)
        if role == "loader":
            load(directory, settings, begin)
        if role == "actor":
            sample(directory, settings, begin)
        if role == "checkpoint":
            checkpoint(directory, settings)


if __name__ == "__main__":
    main()
