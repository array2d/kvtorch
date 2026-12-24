import sys

import torch
from torch.utils.data import DataLoader, TensorDataset

from kvtorch.host_tensor_mapping import scalars
from kvtorch.shared_ring_buffer import write_ring
from kvtorch.shared_space import connect, exclusive
from kvtorch.shared_watch import load_counter, notify, watch_reach


def load(directory):
    with connect(directory) as space:
        settings = scalars(space, "/configuration/")
        model = scalars(space, "/model/")
        begin = load_counter(space, "/dataloader/written")
        notify(space, "/dataloader/written")
    capacity = settings["ring_capacity"]
    batch = settings["local_batch"] * settings["processes"]
    size = batch * settings["batches_per_epoch"]
    generator = torch.Generator().manual_seed(settings["seed"])
    images = torch.randn(size, 3, model["image_size"], model["image_size"], generator=generator)
    features = torch.nn.functional.adaptive_avg_pool2d(images, model["patch_size"]).flatten(1)
    teacher = torch.randn(features.shape[1], model["num_classes"], generator=generator)
    targets = (features @ teacher).argmax(1)
    dataset = TensorDataset(torch.arange(size), images, targets)
    for epoch in range(begin // settings["batches_per_epoch"], settings["epochs"]):
        generator.manual_seed(settings["seed"] + epoch)
        batches = DataLoader(dataset, batch_size=batch, shuffle=True, generator=generator)
        for index, (sample, image, target) in enumerate(batches, 1):
            number = epoch * len(batches) + index
            if number <= begin:
                continue
            consumed = watch_reach(directory, "/training/published", number - capacity)
            with connect(directory) as space:
                write_ring(space, "dataloader", capacity, number,
                           dict(sample=sample, image=image, target=target), consumed)


if __name__ == "__main__":
    with exclusive(sys.argv[1], "dataloader"):
        load(sys.argv[1])
