import sys
import time

from kvtorch.host_tensor_mapping import borrowed_tensor
from kvtorch.published_record import commit_state, published_number
from kvtorch.shared_space import connect, exclusive
from kvtorch.shared_watch import watch_reach

CONFIGURATION = ("channels", "patch", "image", "tokens", "features", "heads", "hidden", "layers",
                 "actions", "processes", "local_batch", "accumulation", "batches_per_epoch",
                 "epochs", "learning_rate", "seed")


def configuration(space):
    return {name: int(borrowed_tensor(space, "/configuration/" + name).item()) for name in CONFIGURATION}


def wait_training(directory, number):
    watch_reach(directory, "/training/published", number)


def main():
    directory = sys.argv[1]
    archive = directory + "/checkpoint"
    with exclusive(directory, "checkpoint"):
        with connect(directory) as source:
            settings = configuration(source)
            names = sorted(name for name in source.list("/training/") if name != "published")
            total = settings["epochs"] * settings["batches_per_epoch"]
        with connect(archive, create=True) as target:
            begin = published_number(target, "training")
        for number in range(begin + 1, total + 1):
            wait_training(directory, number)
            with connect(directory) as source:
                fields = {name: borrowed_tensor(source, f"/training/{name}").clone() for name in names}
            with connect(archive) as target:
                commit_state(target, "training", number, fields)


if __name__ == "__main__":
    main()
