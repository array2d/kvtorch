"""Preprocess the Wall observations once and publish per-rank batches through KVSpace rings."""

import argparse
import os
import sys
from pathlib import Path

import torch

from kvtorch.config import read_config
from kvtorch.kvspace import connect
from kvtorch.kvtorch import reserve_ring, write_ring, write_tensor


def dataset_path(cfg):
    return Path(os.environ["JEPAWM_DSET"]) / cfg["dataset"]


def cache_file(cfg):
    root = Path(os.environ.get("JEPAWM_CACHE", os.environ["JEPAWM_DSET"]))
    return root / (cfg["dataset"] + "_bf16_frames.bin")


def make_transform(cfg):
    from app.plan_common.datasets.transforms import make_transforms

    return make_transforms(
        img_size=cfg["img_size"],
        random_horizontal_flip=False,
        random_resize_scale=(1.777, 1.777),
        random_resize_aspect_ratio=(1.0, 1.0),
        reprob=0.0,
        auto_augment=False,
        motion_shift=False,
        normalize=(cfg["normalize_mean"], cfg["normalize_std"]),
    )


def make_dataset(cfg, transform):
    from app.plan_common.datasets.wall_dset import load_wall_slice_train_val

    datasets, trajectories = load_wall_slice_train_val(
        transform,
        n_rollout=None,
        data_path=str(dataset_path(cfg)),
        normalize_action=True,
        split_ratio=cfg["split_ratio"],
        num_hist=cfg["num_hist"],
        num_pred=cfg["num_pred"],
        num_frames_val=None,
        frameskip=cfg["frameskip"],
        action_skip=cfg["action_skip"],
        traj_subset=True,
        random_seed=cfg["seed"],
        process_actions="concat",
    )
    return datasets["train"], trajectories["train"]


def prepare_episodes(cfg):
    source = dataset_path(cfg)
    actions = torch.load(source / "actions.pth", map_location="cpu")
    trajectory_count, trajectory_length = actions.shape[:2]
    height = width = cfg["img_size"]
    target = cache_file(cfg)
    total_bytes = 2 * trajectory_count * trajectory_length * 3 * height * width
    if target.exists() and target.stat().st_size == total_bytes:
        print(f"cache={target} trajectories={trajectory_count} frames={trajectory_length}", flush=True)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    transform = make_transform(cfg)
    with target.open("wb") as handle:
        handle.truncate(total_bytes)
    mapping = torch.from_file(str(target), shared=True, size=total_bytes // 2, dtype=torch.bfloat16)
    mapping = mapping.view(trajectory_count, trajectory_length, 3, height, width)
    observations = source / "obses"
    for index in range(trajectory_count):
        raw = torch.load(observations / f"episode_{index:03d}.pth", map_location="cpu")[:trajectory_length]
        normalized = transform(raw / 255.0)
        mapping[index].copy_(normalized.to(torch.bfloat16))
        if index % 200 == 0:
            print(f"prepared {index}/{trajectory_count}", flush=True)
    del mapping
    print(f"cache={target} trajectories={trajectory_count} frames={trajectory_length}", flush=True)


def sampler_indices(count, world, rank, epoch):
    generator = torch.Generator()
    generator.manual_seed(epoch)
    indices = torch.randperm(count, generator=generator).tolist()
    total = (count + world - 1) // world * world
    padding = total - count
    if padding:
        if padding <= count:
            indices += indices[:padding]
        else:
            indices += (indices * ((padding + count - 1) // count))[:padding]
    return indices[rank:total:world]


def build_batch(slicer, wall, mapping, sample_indices, cfg):
    frameskip = cfg["frameskip"]
    action_skip = cfg["action_skip"]
    num_frames = cfg["num_frames"]
    trajectory_indices = slicer.dataset.indices
    visual, action, proprio, state, sample = [], [], [], [], []
    for slice_index in sample_indices:
        subset_index, start, end = slicer.slices[slice_index]
        trajectory = trajectory_indices[subset_index]
        frames = torch.arange(start, end, frameskip)
        visual.append(mapping[trajectory][frames])
        chunk = wall.actions[trajectory, start:end:action_skip]
        action.append(chunk.reshape(num_frames, -1))
        proprio.append(wall.proprios[trajectory, start:end:frameskip])
        state.append(wall.states[trajectory, start:end:frameskip])
        sample.append(slice_index)
    return {
        "image": torch.stack(visual),
        "action": torch.stack(action),
        "proprio": torch.stack(proprio),
        "state": torch.stack(state),
        "sample": torch.tensor(sample, dtype=torch.int64),
    }


def ring_template(cfg):
    batch = cfg["batch"]
    frames = cfg["num_frames"]
    size = cfg["img_size"]
    action_size = cfg["action_dim"] * cfg["frameskip"] // cfg["action_skip"]
    return {
        "image": torch.empty(batch, frames, 3, size, size, dtype=torch.bfloat16),
        "action": torch.empty(batch, frames, action_size, dtype=torch.float32),
        "proprio": torch.empty(batch, frames, cfg["proprio_dim"], dtype=torch.float32),
        "state": torch.empty(batch, frames, cfg["state_dim"], dtype=torch.float32),
        "sample": torch.empty(batch, dtype=torch.int64),
    }


def publish_batches(run, cfg, job, local):
    workers = cfg["workers_per_pod"]
    world = workers * job["pods"]
    rank = job["pod"] * workers + local
    start = job["restore"]["step"]
    total = cfg["steps"]
    batch = cfg["batch"]
    transform = make_transform(cfg)
    slicer, wall = make_dataset(cfg, transform)
    source = cache_file(cfg)
    mapping = torch.from_file(str(source), shared=True, size=source.stat().st_size // 2, dtype=torch.bfloat16)
    mapping = mapping.view(-1, wall.traj_len, 3, cfg["img_size"], cfg["img_size"])
    count = len(slicer)
    rank_list = sampler_indices(count, world, rank, 0)
    batches_per_epoch = len(rank_list) // batch
    if batches_per_epoch != cfg["batches_per_epoch"] or total != cfg["epochs"] * batches_per_epoch:
        raise ValueError("schedule disagrees with distributed sampler")
    space_directory = run / f"input-{local}"
    with connect(space_directory, create=True) as space:
        write_tensor(space, "/configuration/ring_capacity", torch.tensor(cfg["ring_capacity"], dtype=torch.int64))
        write_tensor(space, "/training/published", torch.tensor(start, dtype=torch.uint64))
        reserve_ring(space, "dataloader", ring_template(cfg), consumed=start)
    (run / f"input-{local}-ready").touch()
    current_epoch = 0
    for number in range(start + 1, total + 1):
        index = number - 1
        epoch = index // batches_per_epoch
        position = index % batches_per_epoch
        if epoch != current_epoch:
            rank_list = sampler_indices(count, world, rank, epoch)
            current_epoch = epoch
        sample_indices = rank_list[position * batch:(position + 1) * batch]
        fields = build_batch(slicer, wall, mapping, sample_indices, cfg)
        write_ring(space_directory, "dataloader", number, fields)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path, nargs="?")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "config.json")
    arguments = parser.parse_args()
    if arguments.prepare:
        import json

        prepare_episodes(json.loads(arguments.config.read_text()))
        return
    run = arguments.run
    with connect(run) as space:
        cfg = read_config(space, "/configuration/")
        job = read_config(space, "/job/")
    local = int(os.environ["LOCAL_RANK"])
    publish_batches(run, cfg, job, local)


if __name__ == "__main__":
    main()
