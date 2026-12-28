"""Train the JEPA-WM transition model with the official architecture and KVSpace state."""

import math
import os
import sys
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from kvtorch.config import read_config
from kvtorch.kvspace import connect, next_step, store_counter
from kvtorch.kvtorch import publish_rank_step, read_ring, register_replica


def model_dimensions(cfg):
    action_dim = cfg["action_dim"] * cfg["tubelet_size_enc"] * cfg["frameskip"] // cfg["action_skip"]
    proprio_dim = cfg["proprio_dim"] * cfg["tubelet_size_enc"] // cfg["state_skip"]
    return action_dim, proprio_dim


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


def build_world(cfg, device):
    configure_dinov2_cache()
    from app.vjepa_wm.utils import init_video_model
    from app.vjepa_wm.video_wm import VideoWM

    action_dim, proprio_dim = model_dimensions(cfg)
    predictor, encoder, action_encoder, proprio_encoder = init_video_model(
        device=device,
        img_size=cfg["img_size"],
        action_dim=action_dim,
        proprio_dim=proprio_dim,
        cfgs_attn_pattern={
            "local_window_time": cfg["local_window_time"],
            "local_window_h": cfg["local_window_h"],
            "local_window_w": cfg["local_window_w"],
        },
        use_proprio=True,
        use_action=True,
        enc_type="dino",
        enc_version=cfg["enc_version"],
        embed_dim=cfg["embed_dim"],
        uniform_power=True,
        action_conditioning=cfg["action_conditioning"],
        action_tokens=cfg["action_tokens"],
        action_emb_dim=0,
        action_encoder_inpred=True,
        act_mlp=False,
        proprio_encoding=cfg["proprio_encoding"],
        proprio_tokens=cfg["proprio_tokens"],
        proprio_emb_dim=cfg["proprio_emb_dim"],
        proprio_encoder_inpred=False,
        prop_mlp=False,
        pred_type=cfg["pred_type"],
        pred_depth=cfg["pred_depth"],
        pred_embed_dim=cfg["pred_embed_dim"],
        pred_num_heads=cfg["pred_num_heads"],
        tubelet_size=1,
        use_rope=True,
        use_SiLU=False,
        pred_use_extrinsics=False,
        use_activation_checkpointing=False,
        num_frames_pred=cfg["num_frames_pred"],
        grid_size=cfg["grid_size"],
    )
    assert action_encoder is None
    return VideoWM(
        device=device,
        encoder=encoder,
        predictor=predictor,
        action_encoder=action_encoder,
        proprio_encoder=proprio_encoder,
        action_dim=action_dim,
        proprio_dim=proprio_dim,
        use_proprio=True,
        use_action=True,
        action_tokens=cfg["action_tokens"],
        proprio_tokens=cfg["proprio_tokens"],
        grid_size=cfg["grid_size"],
        tubelet_size_enc=cfg["tubelet_size_enc"],
        action_conditioning=cfg["action_conditioning"],
        proprio_encoding=cfg["proprio_encoding"],
        enc_type="dino",
        pred_type=cfg["pred_type"],
        action_encoder_inpred=True,
        proprio_encoder_inpred=False,
        batchify_video=True,
        dup_image=False,
        normalize_reps=False,
        action_skip=1,
        frameskip=1,
        img_size=cfg["img_size"],
        heads={},
        scaler=None,
        optimizer=None,
        clip_grad=cfg["clip_grad"],
        mixed_precision=cfg["mixed_precision"],
        use_radamw=False,
        cfgs_loss={
            "cos_loss_weight": 0.0,
            "l1_loss_weight": 0.0,
            "l2_loss_weight": cfg["l2_loss_weight"],
            "smooth_l1_loss_weight": 0.0,
        },
    )


class TransitionModel(torch.nn.Module):
    def __init__(self, world, cfg):
        super().__init__()
        self.predictor = world.predictor
        self.proprio_encoder = world.proprio_encoder
        self.components = [world]
        self.cfg = cfg
        self.losses = {}

    def forward(self, visual, action, proprio):
        world = self.components[0]
        cfg = self.cfg
        autocast = dict(dtype=torch.bfloat16, enabled=cfg["mixed_precision"])
        with torch.amp.autocast("cuda", **autocast):
            video_features, proprio_features, action_features = world.encode(
                {"visual": visual, "proprio": proprio}, action
            )
            pred_video_features, _, pred_proprio_features = world.forward_pred(
                video_features, action_features, proprio_features
            )
            first_losses = world.compute_loss(
                pred_video_features,
                pred_proprio_features,
                video_features,
                proprio_features,
                shift=1,
            )
            total = first_losses["loss"] / (cfg["rollout_steps"] + 1)
            if cfg["rollout_steps"] > 1:
                prefix = torch.randint(video_features.shape[1] - cfg["rollout_steps"], size=(1,))
                rollout_losses, rollout_total, _, _ = world.rollout(
                    video_features=video_features,
                    pred_video_features=pred_video_features,
                    proprio_features=proprio_features,
                    pred_proprio_features=pred_proprio_features,
                    action_features=action_features,
                    action_noise=0.0,
                    loss_weight=1.0,
                    rollout_steps=cfg["rollout_steps"] - 1,
                    rollout_stop_gradient=cfg["rollout_stop_gradient"],
                    ctxt_window=cfg["ctxt_window_train_rollout"],
                    mode="sequential",
                    t=prefix[0],
                )
                total = total + rollout_total
                rollout_value = rollout_total.detach()
            else:
                rollout_value = torch.zeros((), device=visual.device)
        self.losses = {
            "loss": total.detach(),
            "first_loss": first_losses["loss"].detach(),
            "rollout_loss": rollout_value,
            "video_features": video_features.detach(),
            "pred_video_features": pred_video_features.detach(),
            "pred_proprio_features": pred_proprio_features.detach(),
        }
        return total


def backward_and_step(model, optimizer, scaler, loss, clip_grad):
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=False)


def build_transition(cfg, device):
    return TransitionModel(build_world(cfg, device), cfg)


def configure_optimizer(optimizer, model, cfg):
    base = dict(optimizer.param_groups[0])
    groups = []
    for module in (model.predictor, model.proprio_encoder):
        decay, no_decay = [], []
        for name, parameter in module.named_parameters():
            if "bias" not in name and len(parameter.shape) != 1:
                decay.append(parameter)
            else:
                no_decay.append(parameter)
        groups.append(dict(base, params=decay, betas=tuple(cfg["betas"]), eps=cfg["eps"], lr=cfg["lr"]))
        groups.append(dict(base, params=no_decay, betas=tuple(cfg["betas"]), eps=cfg["eps"], lr=cfg["lr"],
                           weight_decay=0.0, WD_exclude=True))
    optimizer.param_groups[:] = groups
    return optimizer


def scheduled_values(cfg, step):
    t_max = int(cfg["ipe_scale"] * cfg["epochs"] * cfg["batches_per_epoch"])
    progress = step / t_max
    final_weight_decay = cfg["final_weight_decay"]
    weight_decay = final_weight_decay + (cfg["weight_decay"] - final_weight_decay) * 0.5 * (
        1.0 + math.cos(math.pi * progress)
    )
    if final_weight_decay <= cfg["weight_decay"]:
        weight_decay = max(final_weight_decay, weight_decay)
    else:
        weight_decay = min(final_weight_decay, weight_decay)
    return cfg["lr"], weight_decay


def apply_schedule(optimizer, cfg, step):
    learning_rate, weight_decay = scheduled_values(cfg, step)
    for group in optimizer.param_groups:
        group["lr"] = learning_rate
        if not group.get("WD_exclude", False):
            group["weight_decay"] = weight_decay


def train(run, local, rank, world, cfg, job):
    pod = job["pod"]
    start = job["restore"]["step"]
    total = cfg["steps"]
    if world != cfg["workers_per_pod"] * job["pods"] or rank != pod * cfg["workers_per_pod"] + local:
        raise ValueError("rank topology mismatch")
    if total != cfg["epochs"] * cfg["batches_per_epoch"] or cfg["accumulation"] != 1:
        raise ValueError("schedule mismatch")
    device = torch.device("cuda", local)
    torch.cuda.set_device(local)
    torch.manual_seed(cfg["seed"])
    model = build_transition(cfg, device)
    optimizer = register_replica(run, model, local, cfg["lr"], start)
    configure_optimizer(optimizer, model, cfg)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg["mixed_precision"])
    network = DistributedDataParallel(model, device_ids=[local], broadcast_buffers=False)
    if start == total:
        return
    losses_path = Path(os.environ.get("JEPAWM_METRICS", str(run.parent / "losses.csv")))
    handle = losses_path.open("a", encoding="utf-8") if rank == 0 else None
    if handle is not None and losses_path.stat().st_size == 0:
        handle.write("epoch,step,loss,fetch_s,compute_s,pause_s\n")
    batches_per_epoch = cfg["batches_per_epoch"]
    epoch_total = 0.0
    epoch_count = 0
    epoch_fetch = 0.0
    epoch_compute = 0.0
    epoch_pause = 0.0
    for number in range(start, total):
        stamp = time.perf_counter()
        next_step(run)
        after_pause = time.perf_counter()
        pause_s = after_pause - stamp
        step_number = number + 1
        apply_schedule(optimizer, cfg, step_number)
        with connect(run / f"input-{local}") as space:
            fields = read_ring(space, "dataloader", step_number,
                               ("image", "action", "proprio", "state", "sample"))
            visual = fields["image"].to(device=device, dtype=torch.bfloat16)
            action = fields["action"].to(device=device, dtype=torch.bfloat16)
            proprio = fields["proprio"].to(device=device, dtype=torch.bfloat16)
            sample = fields["sample"].clone()
        del fields
        after_fetch = time.perf_counter()
        fetch_s = after_fetch - after_pause
        torch.manual_seed(cfg["seed"] + number * world + rank)
        optimizer.zero_grad(set_to_none=False)
        loss = network(visual, action, proprio)
        backward_and_step(model, optimizer, scaler, loss, cfg["clip_grad"])
        torch.cuda.synchronize()
        compute_s = time.perf_counter() - after_fetch
        with connect(run / f"input-{local}") as space:
            store_counter(space, "/training/published", step_number)
        publish_rank_step(run, local, step_number, sample, loss, pod)
        value = loss.detach().item()
        epoch_total += value
        epoch_count += 1
        epoch_fetch += fetch_s
        epoch_compute += compute_s
        epoch_pause += pause_s
        epoch = number // batches_per_epoch
        if handle is not None:
            handle.write(f"{epoch},{step_number},{value:.9g},{fetch_s:.6f},{compute_s:.6f},{pause_s:.6f}\n")
            handle.flush()
        if step_number % batches_per_epoch == 0:
            print(f"epoch={epoch + 1} step={step_number} loss={epoch_total / epoch_count:.6f} "
                  f"fetch_ms={1000 * epoch_fetch / epoch_count:.3f} "
                  f"compute_ms={1000 * epoch_compute / epoch_count:.3f} "
                  f"pause_ms={1000 * epoch_pause / epoch_count:.3f}", flush=True)
            epoch_total = 0.0
            epoch_count = 0
            epoch_fetch = 0.0
            epoch_compute = 0.0
            epoch_pause = 0.0
        elif step_number % 50 == 0:
            print(f"step={step_number} loss={value:.6f} fetch_ms={1000 * fetch_s:.3f} "
                  f"compute_ms={1000 * compute_s:.3f}", flush=True)
    if rank == 0:
        print(f"SUMMARY peak_allocated_mib={torch.cuda.max_memory_allocated() / 2**20:.1f} "
              f"peak_reserved_mib={torch.cuda.max_memory_reserved() / 2**20:.1f}", flush=True)
    if handle is not None:
        handle.close()


def main(run):
    local, rank, world = (int(os.environ[key]) for key in ("LOCAL_RANK", "RANK", "WORLD_SIZE"))
    torch.cuda.set_device(local)
    with connect(run) as space:
        cfg = read_config(space, "/configuration/")
        job = read_config(space, "/job/")
    dist.init_process_group("nccl", timeout=timedelta(seconds=1800))
    try:
        train(run, local, rank, world, cfg, job)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
