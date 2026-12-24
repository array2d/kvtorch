import os
import sys
from datetime import timedelta

import torch
import torch.distributed as distributed
from torch.nn.parallel import DistributedDataParallel
from torchvision.models.vision_transformer import VisionTransformer

from kvtorch.host_tensor_mapping import scalars
from kvtorch.published_record import commit_state, published_number, snapshot_state
from kvtorch.shared_ring_buffer import read_ring
from kvtorch.shared_space import connect, exclusive
from kvtorch.shared_watch import notify, watch, watch_reach
from kvtorch.training_state_binding import restore_adamw, state_fields


def train(directory, device, rank):
    with connect(directory) as space:
        settings = scalars(space, "/configuration/")
        architecture = scalars(space, "/model/")
        begin = published_number(space, "training")
        notify(space, "/training/published")
    if distributed.get_world_size() != settings["processes"]:
        raise ValueError("training group size differs from the sample partition")
    torch.manual_seed(settings["seed"])
    model = VisionTransformer(**architecture).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], foreach=False)
    with connect(directory) as space:
        restore_adamw(model, optimizer, snapshot_state(space, "training"))
    network = DistributedDataParallel(model, device_ids=[device.index])
    batch = settings["local_batch"]
    partition = slice(rank * batch, (rank + 1) * batch)
    capacity = settings["ring_capacity"]
    total = settings["epochs"] * settings["batches_per_epoch"]
    print(f"rank={rank} resume={begin} learning_rate={optimizer.param_groups[0]['lr']}", flush=True)
    distributed.barrier()
    for number in range(begin + 1, total + 1):
        watch(directory, "/control/paused", lambda paused: not paused)
        watch_reach(directory, "/reinforcement_learning/written", number)
        with connect(directory) as space:
            trajectory = read_ring(space, "reinforcement_learning", capacity, number,
                                   ("action", "reward", "behavior_log_probability", "policy_step"))
            data = read_ring(space, "dataloader", capacity, number, ("image",))
            if trajectory["policy_step"].item() != (number - 1) // settings["accumulation"]:
                raise ValueError("stale behavior policy")
            action = trajectory["action"][partition].to(device)
            reward = trajectory["reward"][partition].to(device)
            previous = trajectory["behavior_log_probability"][partition].to(device)
            images = data["image"][partition].to(device)
        current = network(images).log_softmax(1)
        ratio = (current.gather(1, action[:, None])[:, 0] - previous).exp()
        loss = -(ratio * reward).mean()
        (loss / settings["accumulation"]).backward()
        step, accumulated = divmod(number, settings["accumulation"])
        if not accumulated:
            optimizer.step()
        metrics = torch.stack((reward.mean(), loss.detach()))
        distributed.all_reduce(metrics)
        metrics /= settings["processes"]
        if rank == 0:
            fields = state_fields(model, optimizer, step=step, accumulated=accumulated,
                                  epoch=number // settings["batches_per_epoch"], consumed=number,
                                  reward=metrics[0], loss=metrics[1])
            with connect(directory) as space:
                commit_state(space, "training", number, fields)
        if not accumulated:
            optimizer.zero_grad(set_to_none=True)
    distributed.barrier()


def main(directory, backend):
    rank = int(os.environ["RANK"])
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]) if backend == "nccl" else 0)
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    with exclusive(directory, f"training-{rank}"):
        distributed.init_process_group(backend, timeout=timedelta(seconds=90))
        try:
            train(directory, device, rank)
        finally:
            distributed.destroy_process_group()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
