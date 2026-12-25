import sys

import torch
from torchvision.models.vision_transformer import VisionTransformer

from kvtorch.kvspace import connect, exclusive, load_counter, watch_reach
from kvtorch.kvtorch import _value, read_ring, scalars, write_ring


def teacher_weights(directory, architecture):
    with connect(directory) as kvspace:
        names = [name for name in kvspace.list("/frozen/") if name.startswith("parameter.")]
        state = {name: _value(kvspace, "/frozen/" + name).clone() for name in names}
    model = VisionTransformer(**architecture)
    model.load_state_dict({name.removeprefix("parameter."): value for name, value in state.items()})
    return model


@torch.no_grad()
def teach(directory):
    with connect(directory) as kvspace:
        settings = scalars(kvspace, "/configuration/")
        architecture = scalars(kvspace, "/model/")
        begin = load_counter(kvspace, "/teacher/written")
    model = teacher_weights(directory, architecture)
    model.cuda()
    total = settings["epochs"] * settings["batches_per_epoch"]
    for number in range(begin + 1, total + 1):
        watch_reach(directory, "/dataloader/written", number)
        with connect(directory) as kvspace:
            batch = read_ring(kvspace, "dataloader", number, ("image",))
        logits = model(batch["image"].cuda()).cpu()
        write_ring(directory, "teacher", number, dict(logits=logits, policy_step=torch.tensor(number, dtype=torch.int64)))
        del batch, logits


if __name__ == "__main__":
    with exclusive(sys.argv[1], "teacher"):
        teach(sys.argv[1])
