import sys
from pathlib import Path

from kvtorch.host_tensor_mapping import scalars
from kvtorch.published_record import commit_state, published_number, snapshot_state
from kvtorch.shared_space import connect, exclusive
from kvtorch.shared_watch import watch_reach


def checkpoint(directory):
    archive = directory / "checkpoint"
    with connect(archive) as target:
        settings = scalars(target, "/configuration/")
        consumed = snapshot_state(target, "training")["consumed"].item()
    while consumed < settings["epochs"] * settings["batches_per_epoch"]:
        watch_reach(directory, "/training/published", consumed + 1)
        with connect(directory) as source, connect(archive) as target:
            fields = snapshot_state(source, "training")
            commit_state(target, "training", published_number(target, "training") + 1, fields)
            consumed = fields["consumed"].item()


if __name__ == "__main__":
    with exclusive(sys.argv[1], "checkpoint"):
        checkpoint(Path(sys.argv[1]))
