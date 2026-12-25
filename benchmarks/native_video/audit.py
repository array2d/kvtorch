"""Match the 380-clip byte digest printed by tests/video_ring.py independently."""

import hashlib
import os
from pathlib import Path

import torch
from loader import Clips
from torch.utils.data import DataLoader


def audit(device):
    ids = ((torch.arange(375) + 117) * 73 % 375).reshape(-1, 5)
    ids = torch.cat([ids, torch.arange(375, 380)[None]])
    clips = Clips(Path(os.environ["VIDEO_DATA"]) / "native-xiph-v1", ids, device)
    loader = DataLoader(
        clips,
        batch_size=None,
        num_workers=4,
        prefetch_factor=1,
        multiprocessing_context="spawn",
        persistent_workers=True,
        pin_memory=device.type == "cpu",
    )
    digest = hashlib.sha256()
    for n, (index, batch) in enumerate(loader):
        assert index == n
        digest.update(batch.cpu().numpy())
        del batch
    assert n + 1 == len(ids)
    return digest.hexdigest()


if __name__ == "__main__":
    cpu = audit(torch.device("cpu"))
    gpu = audit(torch.device("cuda:0"))
    assert cpu == gpu
    print("CPU and NVDEC, 380 clips", cpu)
