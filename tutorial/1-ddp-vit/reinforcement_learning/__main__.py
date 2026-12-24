import sys
import time

import torch

from kvtorch.host_tensor_mapping import borrowed_tensor
from kvtorch.published_record import commit_record, published_number, snapshot_record
from kvtorch.shared_space import connect, exclusive
from model_loader import load_model_builder

CONFIGURATION = ("channels", "patch", "image", "tokens", "features", "heads", "hidden", "layers",
                 "actions", "processes", "local_batch", "accumulation", "batches_per_epoch",
                 "epochs", "learning_rate", "seed")
STATE_NAMES = ("step", "accumulated", "epoch", "consumed", "reward", "loss")


def configuration(space):
    return {name: int(borrowed_tensor(space, "/configuration/" + name).item()) for name in CONFIGURATION}


def wait(directory, role, number, names):
    while True:
        with connect(directory) as space:
            if published_number(space, role) >= number:
                return snapshot_record(space, role, number, names)
        time.sleep(0.02)


def sample(directory, settings, begin, builder):
    model = builder(settings)
    names = [name for name, _ in model.named_parameters()]
    total = settings["epochs"] * settings["batches_per_epoch"]
    for number in range(begin + 1, total + 1):
        batch = wait(directory, "dataloader", number, ("image", "target"))
        state = wait(directory, "training", number - 1,
                     [f"parameter.{name}" for name in names] + ["step"])
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                parameter.copy_(state[f"parameter.{name}"])
            probabilities = model(batch["image"]).log_softmax(1)
        generator = torch.Generator().manual_seed(settings["seed"] + number)
        chosen = torch.multinomial(probabilities.exp(), 1, generator=generator)
        action = chosen[:, 0]
        with connect(directory) as space:
            commit_record(space, "reinforcement_learning", number, dict(
                action=action, reward=(action == batch["target"]).float() * 2 - 1,
                behavior_log_probability=probabilities.gather(1, chosen)[:, 0],
                policy_step=state["step"].long()))


def main():
    directory = sys.argv[1]
    builder = load_model_builder()
    with exclusive(directory, "reinforcement_learning"):
        with connect(directory) as space:
            settings = configuration(space)
            begin = published_number(space, "reinforcement_learning")
        sample(directory, settings, begin, builder)


if __name__ == "__main__":
    main()
