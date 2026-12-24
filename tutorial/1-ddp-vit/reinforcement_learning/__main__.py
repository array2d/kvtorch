import sys
import time

import torch

from kvtorch.host_tensor_mapping import borrowed_tensor
from kvtorch.published_record import published_number
from kvtorch.shared_ring_buffer import read_ring, write_ring
from kvtorch.shared_space import connect, exclusive
from kvtorch.shared_watch import watch_reach
from model_loader import load_model_builder

CONFIGURATION = ("channels", "patch", "image", "tokens", "features", "heads", "hidden", "layers",
                 "actions", "processes", "local_batch", "accumulation", "batches_per_epoch",
                 "epochs", "learning_rate", "seed")
RING_CAPACITY = 4


def configuration(space):
    return {name: int(borrowed_tensor(space, "/configuration/" + name).item()) for name in CONFIGURATION}


def wait_published(directory, role, number):
    watch_reach(directory, f"/{role}/published", number)


def wait_ring(directory, name, number):
    watch_reach(directory, f"/{name}/written", number)


def wait_for_ring_space(directory, name, number):
    watch_reach(directory, f"/{name}/consumed", number - RING_CAPACITY)


def sample(directory, settings, begin, builder):
    model = builder(settings)
    names = [name for name, _ in model.named_parameters()]
    total = settings["epochs"] * settings["batches_per_epoch"]
    for number in range(begin + 1, total + 1):
        wait_ring(directory, "dataloader", number)
        wait_published(directory, "training", number - 1)
        with connect(directory) as space:
            batch = read_ring(space, "dataloader", RING_CAPACITY, number, ("image", "target"))
            state = {key: borrowed_tensor(space, f"/training/{key}")
                     for key in [f"parameter.{name}" for name in names] + ["step"]}
            with torch.no_grad():
                for name, parameter in model.named_parameters():
                    parameter.copy_(state[f"parameter.{name}"])
                probabilities = model(batch["image"]).log_softmax(1)
                generator = torch.Generator().manual_seed(settings["seed"] + number)
                chosen = torch.multinomial(probabilities.exp(), 1, generator=generator)
                action = chosen[:, 0]
                reward = (action == batch["target"]).float() * 2 - 1
                behavior_log_probability = probabilities.gather(1, chosen)[:, 0]
                policy_step = state["step"].long()
        wait_for_ring_space(directory, "reinforcement_learning", number)
        with connect(directory) as space:
            write_ring(space, "reinforcement_learning", RING_CAPACITY, number, dict(
                action=action, reward=reward,
                behavior_log_probability=behavior_log_probability,
                policy_step=policy_step))


def main():
    directory = sys.argv[1]
    builder = load_model_builder()
    with exclusive(directory, "reinforcement_learning"):
        with connect(directory) as space:
            settings = configuration(space)
            begin = int(borrowed_tensor(space, "/reinforcement_learning/written").item())
        sample(directory, settings, begin, builder)


if __name__ == "__main__":
    main()
