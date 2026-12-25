import sys

import torch
from torchvision.models.vision_transformer import VisionTransformer

from kvtorch.kvspace import connect, exclusive, load_counter, watch_reach
from kvtorch.kvtorch import read_device_state, read_ring, read_state, scalars, write_ring


@torch.no_grad()
def sample(directory):
    with connect(directory) as kvspace:
        settings = scalars(kvspace, "/configuration/")
        architecture = scalars(kvspace, "/model/")
        begin = load_counter(kvspace, "/reinforcement_learning/written")
    group_size = settings["group_size"]
    steps = settings["steps"]
    tool_count = settings["tool_count"]
    torch.cuda.synchronize()
    with torch.device("meta"):
        model = VisionTransformer(**architecture)
    names = tuple("parameter." + name for name, _ in model.named_parameters())
    total = settings["epochs"] * settings["batches_per_epoch"]
    for number in range(begin + 1, total + 1):
        watch_reach(directory, "/dataloader/written", number)
        watch_reach(directory, "/training/published", number - 1)
        with connect(directory) as kvspace:
            batch = read_ring(kvspace, "dataloader", number, ("image", "target"))
            state = read_state(kvspace, "training")
            weights = read_device_state(kvspace, "model", names)
        parameters = {name.removeprefix("parameter."): weights[name] for name in names}
        images = batch["image"].to(next(iter(parameters.values())).device)
        logits = torch.func.functional_call(model, parameters, images, strict=True)
        log_probabilities_all = logits.log_softmax(1).cpu()
        probabilities = log_probabilities_all.exp()
        generator = torch.Generator().manual_seed(settings["seed"] + number)
        expanded = probabilities[:, None, :].expand(-1, group_size, -1).reshape(-1, probabilities.shape[-1])
        chosen = torch.multinomial(expanded, 1, generator=generator).reshape(len(images), group_size)
        expanded_log = log_probabilities_all[:, None, :].expand(-1, group_size, -1).reshape(-1, log_probabilities_all.shape[-1])
        log_probabilities = expanded_log.gather(1, chosen.reshape(-1)[:, None])[:, 0].reshape(len(images), group_size)
        observation = torch.zeros(len(images), group_size, steps, tool_count)
        for step in range(steps):
            observation[:, :, step, :] = torch.nn.functional.one_hot(
                chosen % tool_count, num_classes=tool_count).float()
        rewards = (chosen == batch["target"][:, None]).float() * 2 - 1
        actions = chosen.unsqueeze(2).expand(-1, -1, steps)
        reward_factors = torch.stack([rewards * (0.5 ** step) for step in range(steps)], dim=2)
        write_ring(directory, "reinforcement_learning", number, dict(
            action=actions, reward=reward_factors,
            behavior_log_probability=log_probabilities.unsqueeze(2).expand(-1, -1, steps),
            observation=observation, policy_step=state["step"]))
        del batch, state, parameters, weights, images, logits, probabilities, chosen, rewards


if __name__ == "__main__":
    with exclusive(sys.argv[1], "reinforcement_learning"):
        sample(sys.argv[1])
