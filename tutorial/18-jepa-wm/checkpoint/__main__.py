import hashlib
import signal
import sys
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import deepx_heap_cuda
import torch

from kvtorch.config import read_config, write_config
from kvtorch.keys import field_path
from kvtorch.kvspace import checkpointing, connect, exclusive, load_counter, published_number, store_counter, watch_reach
from kvtorch.kvtorch import (
    _value, copy_tensor, read_state, replica_fields, replica_layout, replica_views, reserve_live_tensors, write_tensor,
)


def identity(job, config, token):
    return dict(job=job["job"], pod=job["pod"], pods=job["pods"], config=config, **token)


def source(run, config):
    if "decoder" in config:
        with connect(run / "model") as kvspace:
            return dict(sha256=bytes(_value(kvspace, "/source").tolist()).hex())


def verified_state(archive, metadata, digest):
    step = metadata["step"]
    with connect(archive / metadata["snapshot"]) as saved:
        if read_config(saved, "/checkpoint/") != metadata or published_number(saved, "training") != step:
            raise ValueError("snapshot identity mismatch")
        if digest is not None and read_config(saved, "/source/") != digest:
            raise ValueError("video source changed")
        fields = read_state(saved, "training")
    if fields["step"].item() != step or fields["consumed"].item() != step * metadata["config"]["accumulation"]:
        raise ValueError("snapshot cursor mismatch")
    return fields


def prepare(run, archive, config, job, layout, digest, stack):
    restore = job["restore"]
    state = verified_state(archive, identity(job, config, restore), digest) if restore["step"] else None
    specification = {"/live/" + field_path(name): (shape, torch.float32)
                     for name, (shape, _) in replica_fields(layout).items()}
    for local in range(config["workers_per_pod"]):
        stack.enter_context(torch.cuda.device(local))
        torch.empty(1, device="cuda")
        exchange = stack.enter_context(deepx_heap_cuda.Exchange())
        with connect(run / f"replica-{local}", create=True) as kvspace:
            reserve_live_tensors(kvspace, specification, exchange)
        if state is not None:
            for name, target in replica_views(run, layout, local, True).items():
                copy_tensor(name, target, state[name])
            torch.cuda.synchronize()
    with connect(run / "model") as kvspace:
        store_counter(kvspace, "/device/ready", 1)


def save(archive, metadata, digest, fields):
    step = metadata["step"]
    config = metadata["config"]
    with TemporaryDirectory(dir=archive) as temporary:
        pending = Path(temporary) / "snapshot"
        with connect(pending, create=True) as saved:
            write_config(saved, "/checkpoint/", metadata)
            if digest is not None:
                write_config(saved, "/source/", digest)
            root = f"/training/slot/@uint8:{step % 2}/"
            for key, tensor in fields.items():
                write_tensor(saved, root + field_path(key), tensor)
                if key.startswith("parameter."):
                    write_tensor(saved, root + field_path("gradient_present." + key.removeprefix("parameter.")), torch.tensor(True))
            write_tensor(saved, root + field_path("learning_rate.0"), torch.tensor(config["lr"], dtype=torch.float64))
            write_tensor(saved, root + "step", torch.tensor(step))
            write_tensor(saved, root + "consumed", torch.tensor(step * config["accumulation"]))
            write_tensor(saved, root + "accumulated", torch.tensor(0))
            write_tensor(saved, "/training/published", torch.tensor(step, dtype=torch.uint64))
        pending.rename(archive / metadata["snapshot"])


def state_digest(fields):
    digest = hashlib.sha256()
    for key, value in sorted(fields.items()):
        digest.update(str((key, tuple(value.shape), value.dtype)).encode())
        digest.update(value.cpu().contiguous().numpy())
    return digest.digest()


def checkpoint(run, archive, config, job, layout, digest):
    workers = config["workers_per_pod"]
    pod = job["pod"]
    archive.mkdir(parents=True, exist_ok=True)
    with exclusive(archive, "checkpoint"):
        with connect(run) as kvspace:
            step = load_counter(kvspace, "/control/saved")
        while step < config["steps"]:
            step = watch_reach(run, "/control/requested", step + 1)
            for rank in range(pod * workers, (pod + 1) * workers):
                if watch_reach(run, f"/pod/@uint32:{pod}/rank/@uint32:{rank}/published", step) != step:
                    raise ValueError("rank missed checkpoint boundary")
            with connect(run) as kvspace:
                if not checkpointing(kvspace):
                    raise ValueError("live replica is writable")
            snapshot = f"{job['session']}-{step}"
            metadata = identity(job, config, dict(snapshot=snapshot, step=step))
            if not (archive / snapshot).exists():
                save(archive, metadata, digest, replica_views(run, layout, 0, False))
            state = verified_state(archive, metadata, digest)
            if digest is not None and step == config["steps"]:
                expected = state_digest(state)
                for local in range(1, workers):
                    if state_digest(state | replica_views(run, layout, local, False)) != expected:
                        raise ValueError("local replicas differ")
                with connect(run / "model") as kvspace:
                    _value(kvspace, "/state_sha256").copy_(torch.tensor(list(expected), dtype=torch.uint8))
            del state
            with connect(run) as kvspace:
                store_counter(kvspace, "/control/saved", step)


if __name__ == "__main__":
    run, archive = map(Path, sys.argv[1:3])
    watch_reach(run, "/control/ready", 1)
    with connect(run) as kvspace:
        config = read_config(kvspace, "/configuration/")
        job = read_config(kvspace, "/job/")
    layout = replica_layout(run)
    digest = source(run, config)
    if sys.argv[3:] == ["--hold"]:
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
        with ExitStack() as stack:
            prepare(run, archive, config, job, layout, digest, stack)
            signal.pause()
    else:
        checkpoint(run, archive, config, job, layout, digest)
