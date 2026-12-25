"""Accept a closed local replica, then acknowledge this exact step."""

from kvtorch.config import read_config
from kvtorch.kvspace import connect, published_number, store_counter, watch_reach
from kvtorch.kvtorch import read_state


def finish(run, archive, job, cfg, step):
    pod, workers = job["pod"], cfg["workers_per_pod"]
    for rank in range(pod * workers, (pod + 1) * workers):
        watch_reach(run, f"/pod/@uint32:{pod}/rank/@uint32:{rank}/published", step)
    snapshot = f"{job['session']}-{step}"
    pending = archive / (snapshot + ".pending")
    with connect(pending) as saved:
        expected = dict(job=job["job"], pod=pod, pods=job["pods"], config=cfg, snapshot=snapshot, step=step)
        if read_config(saved, "/checkpoint/") != expected or published_number(saved, "training") != step:
            raise ValueError("snapshot identity mismatch")
        state = read_state(saved, "training", ["step", "consumed"])
        if state["step"].item() != step or state["consumed"].item() != step * cfg["accumulation"]:
            raise ValueError("snapshot cursor mismatch")
        del state
    pending.rename(archive / snapshot)
    with connect(run) as space:
        store_counter(space, "/control/saved", step)


if __name__ == "__main__":
    import sys
    from pathlib import Path

    run, archive = map(Path, sys.argv[1:])
    with connect(run) as space:
        job = read_config(space, "/job/")
        cfg = read_config(space, "/configuration/")
    step = job["restore"]["step"]
    while step < cfg["steps"]:
        step = watch_reach(run, "/control/requested", step + 1)
        finish(run, archive, job, cfg, step)
