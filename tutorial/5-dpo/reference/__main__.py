import sys

import torch
from torchvision.models.vision_transformer import VisionTransformer

from kvtorch.kvspace import connect, exclusive, load_counter, watch_reach
from kvtorch.kvtorch import _value, read_ring, read_state, scalars, write_ring


def frozen_weights(directory, architecture):
    with connect(directory) as kvspace:
        names = [name for name in kvspace.list("/frozen/") if name.startswith("parameter.")]
        state = {name: _value(kvspace, "/frozen/" + name).clone() for name in names}
    model = VisionTransformer(**architecture)
    model.load_state_dict({name.removeprefix("parameter."): value for name, value in state.items()})
    return model


@torch.no_grad()
def score(directory):
    with connect(directory) as kvspace:
        settings = scalars(kvspace, "/configuration/")
        architecture = scalars(kvspace, "/model/")
        begin = load_counter(kvspace, "/reference/written")
    model = frozen_weights(directory, architecture)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.cuda()
    total = settings["epochs"] * settings["batches_per_epoch"]
    for number in range(begin + 1, total + 1):
        watch_reach(directory, "/dataloader/written", number)
        with connect(directory) as kvspace:
            batch = read_ring(kvspace, "dataloader", number, ("image", "chosen_label", "rejected_label"))
            step = read_state(kvspace, "training")["step"]
        images = batch["image"].cuda()
        logits = model(images).log_softmax(1)
        chosen = logits.gather(1, batch["chosen_label"][:, None].cuda())[:, 0].cpu()
        rejected = logits.gather(1, batch["rejected_label"][:, None].cuda())[:, 0].cpu()
        write_ring(directory, "reference", number, dict(
            chosen_log_probability=chosen, rejected_log_probability=rejected, policy_step=step))
        del batch, images, logits, chosen, rejected


if __name__ == "__main__":
    with exclusive(sys.argv[1], "reference"):
        score(sys.argv[1])
