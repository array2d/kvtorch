import sys
import time

from kvtorch.host_tensor_mapping import borrowed_tensor
from kvtorch.published_record import commit_record, published_number, reserve_records, snapshot_record
from kvtorch.shared_space import connect, exclusive

CONFIGURATION = ("features", "actions", "processes", "local_batch", "accumulation",
                 "batches_per_epoch", "epochs", "learning_rate", "seed")


def configuration(space):
    return {name: int(borrowed_tensor(space, "/configuration/" + name).item()) for name in CONFIGURATION}


def wait(directory, role, number, names):
    while True:
        with connect(directory) as space:
            if published_number(space, role) >= number:
                return snapshot_record(space, role, number, names)
        time.sleep(0.02)


def main():
    directory = sys.argv[1]
    archive = directory + "/checkpoint"
    with exclusive(directory, "checkpoint"):
        with connect(directory) as source:
            settings = configuration(source)
            names = sorted(source.list("/training/0/"))
            total = settings["epochs"] * settings["batches_per_epoch"]
        with connect(archive, create=True) as target:
            if not target.list("/configuration/"):
                with connect(directory) as source:
                    for key in CONFIGURATION:
                        target.set("/configuration/" + key, source.get("/configuration/" + key))
                    fields = snapshot_record(source, "training", 0, names)
                reserve_records(target, "training", total, fields)
            begin = published_number(target, "training")
        for number in range(begin + 1, total + 1):
            fields = wait(directory, "training", number, names)
            with connect(archive) as target:
                commit_record(target, "training", number, fields)


if __name__ == "__main__":
    main()
