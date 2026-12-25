"""Recompute the training digest from one native pod's state.pt."""

import hashlib
import sys

import torch


def check(path, expected):
    snapshot = torch.load(path, map_location="cpu", weights_only=True)
    state = snapshot["training"]
    if state["step"].item() != snapshot["config"]["steps"]:
        raise ValueError("snapshot is incomplete")
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        if not torch.isfinite(tensor).all():
            raise ValueError(name)
        digest.update(str((name, tuple(tensor.shape), tensor.dtype)).encode())
        digest.update(tensor.contiguous().numpy())
    if digest.hexdigest() != expected:
        raise ValueError(f"snapshot digest mismatch: {digest.hexdigest()}")
    print(len(state), "fields", digest.hexdigest())


if __name__ == "__main__":
    check(sys.argv[1], sys.argv[2])
