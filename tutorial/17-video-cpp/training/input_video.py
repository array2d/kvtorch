"""Map the producer allocation once. Acknowledge only completed GPU reads."""

import ctypes as C
import mmap
import time
from contextlib import contextmanager

import deepx_heap_cuda as heap
import torch

from kvtorch.config import read_config
from kvtorch.kvspace import TENSOR_TYPE, connect
from kvtorch.kvtorch import _device_views, _value

VARIANT = "cpp"


def batches(run, cache, ids, cfg, rank, local, occupancy=None):
    root = f"/input/rank/@uint32:{rank}/"
    with connect(run / "input") as space:
        if not torch.equal(_value(space, root + "ids"), ids):
            raise ValueError("unexpected sample order")
        value = space.xvalue(root + "frames")
        handle = heap.Handle.from_buffer_copy(value.body)
        kind = value.get_attr(TENSOR_TYPE).decode()
        mapping = heap.open_read_only(handle)
        frames = _device_views(mapping, {"frames": (handle, kind)})["frames"]
        slots = int(cfg.get("ring_slots", 16)) if "source_height" in cfg else 2
        if (
            frames.data_ptr() != mapping.address
            or frames.shape != (slots, cfg["batch"], 9, 180, 320)
            or frames.dtype != torch.uint8
        ):
            raise ValueError("invalid mapped CUDA ring")
        mapped = space.map_bodies(
            {k: space.xvalue(root + k) for k in ("published", "consumed")}, mmap.ACCESS_WRITE
        )

    atomic = C.CDLL("libatomic.so.1")
    load = atomic.__atomic_load_8
    load.argtypes = [C.c_void_p, C.c_int]
    load.restype = C.c_uint64
    store = atomic.__atomic_store_8
    store.argtypes = [C.c_void_p, C.c_uint64, C.c_int]
    store.restype = None
    ready = C.c_uint64.from_buffer(mapped["published"])
    done = C.c_uint64.from_buffer(mapped["consumed"])

    @contextmanager
    def borrow(n):
        published = load(C.byref(ready), 2)
        if occupancy is not None:
            occupancy.append(published - n)
        while published <= n:
            time.sleep(0.0001)
            published = load(C.byref(ready), 2)
        yield frames[n % slots]
        # The current stream includes backward reads of the borrowed slot.
        event = torch.cuda.current_stream().record_event()
        event.synchronize()
        store(C.byref(done), n + 1, 3)

    for n in range(len(ids)):
        yield borrow(n)


def load_cache(run, cfg):
    with connect(run / "input") as space:
        return read_config(space, "/input/source/")["sha256"], None
