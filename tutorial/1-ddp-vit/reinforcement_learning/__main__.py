import sys

import torch
from torchvision.models.vision_transformer import VisionTransformer

from kvtorch.host_tensor_mapping import scalars
from kvtorch.published_record import snapshot_state
from kvtorch.shared_ring_buffer import read_ring, write_ring
from kvtorch.shared_space import connect, exclusive
from kvtorch.shared_watch import load_counter, notify, watch_reach


@torch.no_grad()
def sample(directory):
    with connect(directory) as space:
        settings = scalars(space, "/configuration/")
        architecture = scalars(space, "/model/")
        begin = load_counter(space, "/reinforcement_learning/written")
        notify(space, "/reinforcement_learning/written")
    model = VisionTransformer(**architecture)
    capacity = settings["ring_capacity"]
    total = settings["epochs"] * settings["batches_per_epoch"]
    for number in range(begin + 1, total + 1):
        watch_reach(directory, "/dataloader/written", number)
        consumed = watch_reach(directory, "/training/published", number - 1)
        with connect(directory) as space:
            batch = read_ring(space, "dataloader", capacity, number, ("image", "target"))
            state = snapshot_state(space, "training")
            parameters = {name: state[f"parameter.{name}"] for name, _ in model.named_parameters()}
            probabilities = torch.func.functional_call(model, parameters, batch["image"]).log_softmax(1)
            generator = torch.Generator().manual_seed(settings["seed"] + number)
            chosen = torch.multinomial(probabilities.exp(), 1, generator=generator)
            action = chosen[:, 0]
            write_ring(space, "reinforcement_learning", capacity, number, dict(
                action=action, reward=(action == batch["target"]).float() * 2 - 1,
                behavior_log_probability=probabilities.gather(1, chosen)[:, 0],
                policy_step=state["step"]), consumed)


if __name__ == "__main__":
    with exclusive(sys.argv[1], "reinforcement_learning"):
        sample(sys.argv[1])
