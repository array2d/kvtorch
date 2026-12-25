"""Fixed-layout, per-step autograd storage for KVSpace host slots."""

from contextlib import contextmanager, nullcontext

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

from .kvtorch import copy_tensor


class _Trace(TorchDispatchMode):
    """Optional snapshots of eager operator results, never substitute outputs."""

    def __init__(self, record):
        super().__init__()
        self.record = record
        self.index = 0
        self.paused = False

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        if self.paused:
            return result
        # Allocation-only results may contain uninitialized bytes.
        op = str(func)
        if op.startswith(("aten.empty", "aten.new_empty", "aten.resize_")):
            return result
        for value in tree_leaves(result):
            if isinstance(value, torch.Tensor) and value.numel():
                self.record(f"op.{self.index}.{op}", value)
                self.index += 1
        return result


@contextmanager
def saved_tensors(fields, *, planning=False, trace=False):
    """Run forward AND backward inside this context, without retaining the graph.

    During a dry run, append zero-filled field templates to an ordinary dict.
    During training, pass the writable slot from publishing_state. Each pack
    snapshots a value, including views that may later be modified in place.
    Only the field name and original device are held by the autograd graph.
    """
    expected = {key for key in fields if key.startswith(("saved.", "op."))}
    if planning and expected:
        raise ValueError("tensor layout already exists")
    count = 0

    def record(name, value):
        if value.layout != torch.strided or value.is_quantized or not value.numel():
            raise ValueError("expected nonempty, dense, nonquantized tensors")
        if planning:
            fields[name] = torch.zeros(value.shape, dtype=value.dtype, device="cpu")
            return
        if name not in expected:
            raise ValueError(f"unexpected tensor {name}")
        expected.remove(name)
        copy_tensor(name, fields[name], value)

    mode = _Trace(record) if trace else None

    def pack(value):
        nonlocal count
        name = f"saved.{count}"
        count += 1
        if mode:
            mode.paused = True
        try:
            record(name, value)
            return value.detach() if planning else (name, value.device)
        finally:
            if mode:
                mode.paused = False

    def unpack(token):
        if fields is None:
            raise RuntimeError("backward outlived the training slot")
        if planning:
            return token
        name, device = token
        return fields[name].to(device)

    try:
        with mode or nullcontext(), torch.autograd.graph.saved_tensors_hooks(pack, unpack):
            yield
        if expected:
            raise ValueError(f"unused tensors: {sorted(expected)}")
    finally:
        # A retained graph must neither pin nor read a recycled writable slot.
        fields = None
