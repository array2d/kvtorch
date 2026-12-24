import sys

import torch
from torchvision.models.vision_transformer import VisionTransformer

from kvtorch.host_tensor_mapping import scalars
from kvtorch.published_record import read_state
from kvtorch.shared_ring_buffer import read_ring, write_ring
from kvtorch.shared_space import connect, exclusive
from kvtorch.shared_watch import load_counter, watch_reach


@torch.no_grad()
def sample(directory):
    with connect(directory) as space:
        settings = scalars(space, "/configuration/")
        architecture = scalars(space, "/model/")
        begin = load_counter(space, "/reinforcement_learning/written")
    if settings["device_mapping"]:
        from kvtorch.device_tensor_mapping import read_device_state
        torch.cuda.synchronize()
    with torch.device("meta"):
        model = VisionTransformer(**architecture)
    names = tuple("parameter." + name for name, _ in model.named_parameters())
    total = settings["epochs"] * settings["batches_per_epoch"]
    for number in range(begin + 1, total + 1):
        watch_reach(directory, "/dataloader/written", number)
        watch_reach(directory, "/training/published", number - 1)
        with connect(directory) as space:
            batch = read_ring(space, "dataloader", number, ("image", "target"))
            state = read_state(space, "training")
            weights = read_device_state(space, "model", names) if settings["device_mapping"] else state
        parameters = {name.removeprefix("parameter."): weights[name] for name in names}
        images = batch["image"].to(next(iter(parameters.values())).device)
        probabilities = torch.func.functional_call(model, parameters, images, strict=True).log_softmax(1).cpu()
        generator = torch.Generator().manual_seed(settings["seed"] + number)
        chosen = torch.multinomial(probabilities.exp(), 1, generator=generator)
        action = chosen[:, 0]
        write_ring(directory, "reinforcement_learning", number, dict(
            action=action, reward=(action == batch["target"]).float() * 2 - 1,
            behavior_log_probability=probabilities.gather(1, chosen)[:, 0], policy_step=state["step"]))
        del batch, state, parameters, weights, images


if __name__ == "__main__":
    with exclusive(sys.argv[1], "reinforcement_learning"):
        sample(sys.argv[1])
