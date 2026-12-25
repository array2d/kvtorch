import os
import sys

import torch
from torch.utils.data import DataLoader, TensorDataset

from tutorial.common import cluster
from kvtorch.kvspace import connect, exclusive, load_counter
from kvtorch.kvtorch import scalars, write_ring


def load(directory):
    if os.environ.get("KVTORCH_CLUSTER"):
        return cluster.vision_input(directory, "dataloader", "preference")
    with connect(directory) as kvspace:
        settings = scalars(kvspace, "/configuration/")
        model = scalars(kvspace, "/model/")
        begin = load_counter(kvspace, "/dataloader/written")
    batch = settings["local_batch"] * settings["processes"]
    size = batch * settings["batches_per_epoch"]
    generator = torch.Generator().manual_seed(settings["seed"])
    images = torch.randn(size, 3, model["image_size"], model["image_size"], generator=generator)
    features = torch.nn.functional.adaptive_avg_pool2d(images, model["patch_size"]).flatten(1)
    teacher = torch.randn(features.shape[1], model["num_classes"], generator=generator)
    chosen = (features @ teacher).argmax(1)
    rejected = (chosen + 1) % model["num_classes"]
    dataset = TensorDataset(torch.arange(size), images, chosen, rejected)
    for epoch in range(begin // settings["batches_per_epoch"], settings["epochs"]):
        generator.manual_seed(settings["seed"] + epoch)
        batches = DataLoader(dataset, batch_size=batch, shuffle=True, generator=generator)
        for index, (sample, image, chosen_label, rejected_label) in enumerate(batches, 1):
            number = epoch * len(batches) + index
            if number <= begin:
                continue
            write_ring(directory, "dataloader", number, dict(
                sample=sample, image=image, chosen_label=chosen_label, rejected_label=rejected_label))


if __name__ == "__main__":
    with exclusive(sys.argv[1], "dataloader"):
        load(sys.argv[1])
