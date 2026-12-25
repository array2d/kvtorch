import os
import sys

import torch

from tutorial.common import cluster
from kvtorch.kvspace import connect, exclusive, load_counter
from kvtorch.kvtorch import scalars, write_ring


def synthesize(directory):
    if os.environ.get("KVTORCH_CLUSTER"):
        return cluster.vision_input(directory, "synthesizer", "augment")
    with connect(directory) as kvspace:
        settings = scalars(kvspace, "/configuration/")
        model = scalars(kvspace, "/model/")
        begin = load_counter(kvspace, "/synthesizer/written")
    batch = settings["local_batch"] * settings["processes"]
    total = settings["epochs"] * settings["batches_per_epoch"]
    for number in range(begin + 1, total + 1):
        generator = torch.Generator().manual_seed(settings["seed"] + number)
        image = torch.randn(batch, 3, model["image_size"], model["image_size"], generator=generator)
        image = image + torch.randn(image.shape, generator=generator) * settings["noise_scale"]
        features = torch.nn.functional.adaptive_avg_pool2d(image, model["patch_size"]).flatten(1)
        teacher = torch.randn(features.shape[1], model["num_classes"], generator=generator)
        target = (features @ teacher).argmax(1)
        write_ring(directory, "synthesizer", number, dict(
            image=image, target=target, sample=torch.arange(batch, dtype=torch.int64) + number * batch))


if __name__ == "__main__":
    with exclusive(sys.argv[1], "synthesizer"):
        synthesize(sys.argv[1])
