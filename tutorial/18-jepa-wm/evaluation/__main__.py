"""Export archived JEPA-WM snapshots and run the official Wall planning evaluation."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

from kvtorch.config import read_config
from kvtorch.keys import fields
from kvtorch.kvspace import connect
from kvtorch.kvtorch import _value


OFFICIAL_TRAINING_CONFIG = "configs/vjepa_wm/wall_sweep/wall_4f_fsk5_ask1_r224_vjtranoaug_predAdaLN_ftprop_depth6_repro_2roll_save_2n.yaml"
OFFICIAL_EVAL_TEMPLATE = "configs/online_plan_evals/wall/wall_L2_cem_sourcerandstate_H6_nas6_ctxt2.yaml"


def official_root():
    return Path(os.environ["JEPAWM_HOME"])


def configure_dinov2_cache():
    import torch.hub as hub

    local = Path(hub.get_dir()) / "facebookresearch_dinov2_main"
    if not (local / "hubconf.py").is_file():
        raise FileNotFoundError(local)
    original = hub.load

    def load(repo_or_directory, model, *args, **kwargs):
        if repo_or_directory == "facebookresearch/dinov2":
            return original(str(local), model, *args, source="local", **kwargs)
        return original(repo_or_directory, model, *args, **kwargs)

    hub.load = load


def enable_bfloat16_autocast():
    from app.plan_common.models.AdaLN_vit import VisionTransformerAdaLN
    from app.plan_common.models.dino import DinoEncoder
    from app.plan_common.models.prop_embedding import ProprioceptiveEmbedding

    def cast(value):
        if isinstance(value, torch.Tensor):
            return value.float()
        if isinstance(value, tuple):
            return tuple(cast(item) for item in value)
        return value

    def wrap(cls):
        original = cls.forward

        def forward(self, *args, **kwargs):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return cast(original(self, *args, **kwargs))

        cls.forward = forward

    for cls in (VisionTransformerAdaLN, DinoEncoder, ProprioceptiveEmbedding):
        wrap(cls)


def export_checkpoint(snapshot, output):
    with connect(snapshot) as saved:
        metadata = read_config(saved, "/checkpoint/")
        step = metadata["step"]
        root = f"/training/slot/@uint8:{step % 2}/"
        predictor = {}
        proprio_encoder = {}
        for name, path in fields(saved, root):
            if not name.startswith("parameter."):
                continue
            parameter = name[len("parameter."):]
            if parameter.startswith("predictor."):
                predictor[parameter[len("predictor."):]] = _value(saved, path).clone()
            elif parameter.startswith("proprio_encoder."):
                proprio_encoder[parameter[len("proprio_encoder."):]] = _value(saved, path).clone()
            else:
                raise ValueError(parameter)
    batches_per_epoch = metadata["config"]["batches_per_epoch"]
    epoch = step // batches_per_epoch
    output.mkdir(parents=True, exist_ok=True)
    target = output / "jepa-latest.pth.tar"
    torch.save(
        {"predictor": predictor, "proprio_encoder": proprio_encoder, "epoch": epoch,
         "step": step, "config": metadata["config"]},
        target,
    )
    print(f"checkpoint={target} step={step} epoch={epoch} "
          f"predictor_tensors={len(predictor)} proprio_tensors={len(proprio_encoder)}", flush=True)
    return target, step, epoch, metadata["config"]


def build_eval_config(output, epoch, episodes, seed):
    from app.vjepa_wm.utils import build_plan_eval_args
    from src.utils.yaml_utils import load_yaml

    root = official_root()
    training = load_yaml(str(root / OFFICIAL_TRAINING_CONFIG))
    eval_configs = build_plan_eval_args(
        app_name="vjepa_wm",
        folder=str(output),
        checkpoint="jepa-latest.pth.tar",
        eval_cfg_paths=[str(root / OFFICIAL_EVAL_TEMPLATE)],
        cfgs_model=training["model"],
        cfgs_data=training["data"],
        cfgs_data_aug=training["data_aug"],
        tag=f"epoch-{epoch}",
        evals_decode=False,
        evals_obs="rgb_state",
        evals_alpha=0.1,
        eval_episodes=episodes,
        wrapper_kwargs={"ctxt_window": 2},
        checkpoint_folder=str(output),
    )[2]
    config = eval_configs[0]
    config["meta"]["seed"] = seed
    return config


def worker(config_path, rank, world, local, master):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(local)
    configure_dinov2_cache()
    torch.cuda.set_device(0)
    import torch.distributed as dist

    dist.init_process_group(
        backend="cpu:gloo,cuda:nccl",
        init_method=f"tcp://{master}",
        rank=rank,
        world_size=world,
    )
    try:
        if os.environ.get("JEPAWM_EVAL_BFLOAT16") == "1":
            enable_bfloat16_autocast()
        config = json.loads(Path(config_path).read_text())
        from evals.simu_env_planning.eval import main as official_eval_main

        official_eval_main(config)
    finally:
        dist.destroy_process_group()


def evaluate_snapshot(snapshot, output, episodes, seed, pod, pods, workers, master_host, master_port,
                      bfloat16=False):
    _, step, epoch, _ = export_checkpoint(snapshot, output)
    config = build_eval_config(output, epoch, episodes, seed)
    result_path = output / "simu_env_planning" / config["tag"] / "eval.csv"
    if result_path.exists():
        print(f"skip epoch={epoch} step={step} existing={result_path}", flush=True)
        return
    config_path = output / f"eval-{epoch}.json"
    config_path.write_text(json.dumps(config, indent=2))
    world = pods * workers
    port = master_port + epoch % 1000
    env = dict(os.environ)
    if bfloat16:
        env["JEPAWM_EVAL_BFLOAT16"] = "1"
    started = time.monotonic()
    children = []
    for local in range(workers):
        rank = pod * workers + local
        command = [
            sys.executable, "-u", str(Path(__file__).resolve()), "--worker",
            str(config_path), str(rank), str(world), str(local), f"{master_host}:{port}",
        ]
        children.append(subprocess.Popen(command, env=env))
    failed = False
    for child in children:
        if child.wait() != 0:
            failed = True
    if failed:
        raise SystemExit("evaluation worker failed")
    print(f"evaluation epoch={epoch} step={step} seconds={time.monotonic() - started:.1f}", flush=True)


def archive_snapshots(archive):
    entries = []
    for entry in archive.iterdir():
        if not entry.is_dir():
            continue
        suffix = entry.name.rsplit("-", 1)[-1]
        if suffix.isdigit():
            entries.append((int(suffix), entry))
    return [entry for _, entry in sorted(entries)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("snapshot", type=Path, nargs="?")
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--worker", nargs=5, metavar=("CONFIG", "RANK", "WORLD", "LOCAL", "MASTER"))
    parser.add_argument("--archive", action="store_true")
    parser.add_argument("--bfloat16", action="store_true")
    parser.add_argument("--episodes", type=int, default=96)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--pod", type=int, default=0)
    parser.add_argument("--pods", type=int, default=1)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--master-host", default="127.0.0.1")
    parser.add_argument("--master-port", type=int, default=29521)
    arguments = parser.parse_args()
    if arguments.worker:
        config_path, rank, world, local, master = arguments.worker
        worker(Path(config_path), int(rank), int(world), int(local), master)
    elif arguments.snapshot and arguments.output:
        configure_dinov2_cache()
        targets = archive_snapshots(arguments.snapshot) if arguments.archive else [arguments.snapshot]
        for snapshot in targets:
            evaluate_snapshot(snapshot, arguments.output, arguments.episodes, arguments.seed,
                              arguments.pod, arguments.pods, arguments.workers,
                              arguments.master_host, arguments.master_port, arguments.bfloat16)
    else:
        parser.error("snapshot and output are required")
