import sys

import torch
from torch.utils.data import DataLoader, TensorDataset

from kvtorch.host_tensor_mapping import borrowed_tensor
from kvtorch.published_record import commit_record, published_number
from kvtorch.shared_space import connect, exclusive

CONFIGURATION = ("channels", "patch", "image", "tokens", "features", "heads", "hidden", "layers",
                 "actions", "processes", "local_batch", "accumulation", "batches_per_epoch",
                 "epochs", "learning_rate", "seed")


def configuration(space):
    return {name: int(borrowed_tensor(space, "/configuration/" + name).item()) for name in CONFIGURATION}


def load(directory, settings, begin):
    batch = settings["local_batch"] * settings["processes"]
    size = batch * settings["batches_per_epoch"]
    generator = torch.Generator().manual_seed(settings["seed"])
    images = torch.randn(size, settings["channels"], settings["image"], settings["image"], generator=generator)
    features = torch.nn.functional.adaptive_avg_pool2d(images, settings["tokens"]).flatten(1)
    teacher = torch.randn(features.shape[1], settings["actions"], generator=generator)
    targets = (features @ teacher).argmax(1)
    dataset = TensorDataset(torch.arange(size), images, targets)
    for epoch in range(begin // settings["batches_per_epoch"], settings["epochs"]):
        generator.manual_seed(settings["seed"] + epoch)
        loader = DataLoader(dataset, batch_size=batch, shuffle=True, generator=generator)
        for index, (sample, image, target) in enumerate(loader, 1):
            number = epoch * len(loader) + index
            if number > begin:
                with connect(directory) as space:
                    commit_record(space, "dataloader", number, dict(sample=sample, image=image, target=target))


def main():
    directory = sys.argv[1]
    with exclusive(directory, "dataloader"):
        with connect(directory) as space:
            settings = configuration(space)
            begin = published_number(space, "dataloader")
        load(directory, settings, begin)


if __name__ == "__main__":
    main()
