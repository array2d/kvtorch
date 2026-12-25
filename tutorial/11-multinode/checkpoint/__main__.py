"""Archive locally. Only acknowledge a closed snapshot at the exact requested step."""
import sys
from pathlib import Path

from kvtorch.config import read_config, write_config
from kvtorch.kvspace import connect, exclusive, published_number, store_counter, watch_reach
from kvtorch.kvtorch import read_state, reserve_state


def save(run, archive):
    with connect(run) as space:
        job = read_config(space, "/job/")
        config = read_config(space, "/configuration/")
    step = job["restore"]["step"]
    watch_reach(run, "/control/ready", 1)
    while step < config["steps"]:
        step = watch_reach(run, "/control/requested", step + 1)
        watch_reach(run / "live", "/training/published", step)
        with connect(run / "live") as space:
            fields = read_state(space, "training")
            if (published_number(space, "training") != step or fields["consumed"].item() != step
                    or fields["step"].item() != step):
                raise ValueError("checkpoint boundary missed")
        snapshot = f"{job['session']}-{step}"
        with connect(archive / snapshot, create=True) as saved:
            write_config(saved, "/checkpoint/", dict(job=job["job"], pod=job["pod"],
                         pods=job["pods"], config=config, snapshot=snapshot, step=step))
            reserve_state(saved, "training", fields, step, indexed=True)
        del fields
        with connect(run) as space:
            store_counter(space, "/control/saved", step)


if __name__ == "__main__":
    run, archive = map(Path, sys.argv[1:])
    archive.mkdir(parents=True, exist_ok=True)
    with exclusive(archive, "checkpoint"):
        save(run, archive)
