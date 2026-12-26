"""Map typed storage once. The native workers own demuxed packet decode and ring publication."""

import ctypes as C
import hashlib
import mmap
import os
import sys
from contextlib import ExitStack
from pathlib import Path

import deepx_heap_cuda as heap
import kvspace
import torch

from kvtorch.config import read_config, write_config
from kvtorch.kvspace import HANDLE_TYPE, LANGTYPE, TENSOR_TYPE, connect
from kvtorch.kvtorch import _value, encode_langtype, write_tensor


class Queue(C.Structure):
    _fields_ = [(name, C.c_void_p) for name in ("ids", "frames", "targets", "published", "consumed")]


def run_decoder(run, stack, producer=None):
    with connect(run) as space:
        cfg = read_config(space, "/configuration/")
        job = read_config(space, "/job/")
    workers, batch = cfg["workers_per_pod"], cfg["batch"]
    rows = cfg["steps"] - job["restore"]["step"] + 1
    world = workers * job["pods"]
    valid = cfg.get("eval_batch", batch)
    if (
        world * batch > 375
        or not 0 < valid <= batch
        or world * valid > 75
        or rows < 1
        or batch < 1
        or cfg["decoder"] != "h264"
    ):
        raise ValueError("invalid video schedule")
    roots = [f"/input/rank/@uint32:{job['pod'] * workers + i}/" for i in range(workers)]
    devices = []
    slots = int(cfg.get("ring_slots", 16)) if "source_height" in cfg else 2
    if not 2 <= slots <= 32:
        raise ValueError("expected 2 to 32 ring slots")
    shape = (slots, batch, 9, 180, 320)
    with connect(Path(os.environ["KVTORCH_DATA"]) / cfg["dataset"]) as cache:
        targets = _value(cache, "/video/target")
        if targets.shape != (450, 180, 320) or targets.dtype != torch.uint8:
            raise ValueError("bad reference shape")
        check = hashlib.sha256()
        for key in ("packets", "offsets", "target"):
            check.update(_value(cache, "/video/" + key).numpy())
        digest = read_config(cache, "/metadata/")["sha256"]
        if digest != check.hexdigest():
            raise ValueError("changed video cache")
        targets = targets.clone()
    with connect(run / "input", create=True) as space:
        write_config(space, "/input/source/", dict(sha256=digest))
        if rows == 1:
            (run / "input-ready").touch()
            return
        for i, root in enumerate(roots):
            offset = (workers * job["pod"] + i) * batch + torch.arange(batch)
            steps = torch.arange(job["restore"]["step"], cfg["steps"])[:, None]
            ids = (cfg["seed"] + steps * world * batch + offset) * 73 % 375
            evaluation = 375 + (workers * job["pod"] + i) * valid + torch.arange(batch) % valid
            write_tensor(space, root + "ids", torch.cat([ids, evaluation[None]]))
            # Unwind each exchange and mapping in the same CUDA context that created it.
            stack.enter_context(torch.cuda.device(i))
            labels = targets.cuda()
            allocation = stack.enter_context(heap.allocate(slots * batch * 9 * 180 * 320))
            exchange = stack.enter_context(heap.Exchange())
            handle = exchange.export(allocation)
            handle.offset, handle.length = 0, allocation.length
            value = space.allocate(
                root + "frames",
                heap.HANDLE_SIZE,
                {LANGTYPE: HANDLE_TYPE, TENSOR_TYPE: encode_langtype(shape, torch.uint8)},
                kvspace.KVSPACE_STORAGE_DEVICE_MEMORY,
            )
            value.body[:] = handle.buffer
            devices.append((allocation, labels))
            for key in ("published", "consumed"):
                write_tensor(space, root + key, torch.zeros((), dtype=torch.uint64))
    extra = []
    if "source_height" in cfg:
        height, length = cfg["source_height"], cfg["source_frames"]
        if height not in (1080, 2160) or length not in (32, 64) or cfg["dataset"] != f"hd-{height}-{length}":
            raise ValueError("invalid HD profile")
        extra = [height, length, cfg.get("decode_threads", 1), slots]
    if producer is None:
        library = os.environ["HD_DECODER_LIBRARY"] if extra else Path(__file__).resolve().parent / "build/decode.so"
        producer = C.CDLL(str(library)).decode
        producer.argtypes = [C.c_char_p, C.c_void_p, C.c_void_p, C.POINTER(Queue)] + [C.c_int] * (3 + len(extra))
        producer.restype = C.c_int
    with connect(run / "input") as space, connect(Path(os.environ["KVTORCH_DATA"]) / cfg["dataset"]) as cache:
        packets, offsets = (_value(cache, "/video/" + key) for key in ("packets", "offsets"))
        if (
            offsets.dtype != torch.int64
            or packets.dtype != torch.uint8
            or packets.ndim != 1
            or offsets.shape != (641 if extra else 3601,)
            or offsets[0] != 0
            or offsets[-1] != packets.numel()
            or not (offsets.diff() > 0).all()
        ):
            raise ValueError("invalid packet index")
        # Keep only independent mappings alive while the producer waits for acknowledgments.
        source = cache.map_bodies(
            {k: cache.xvalue("/video/" + k) for k in ("packets", "offsets")}, mmap.ACCESS_COPY
        )
        shared = space.map_bodies(
            {root + k: space.xvalue(root + k) for root in roots for k in ("ids", "published", "consumed")},
            mmap.ACCESS_WRITE,
        )

    def pointer(buf):
        return C.addressof(C.c_char.from_buffer(buf))

    queues = (Queue * workers)()
    for i, root in enumerate(roots):
        allocation, labels = devices[i]
        queues[i] = Queue(
            pointer(shared[root + "ids"]),
            allocation.address,
            labels.data_ptr(),
            pointer(shared[root + "published"]),
            pointer(shared[root + "consumed"]),
        )
    (run / "input-ready").touch()
    if producer(
        cfg["decoder"].encode(),
        pointer(source["packets"]),
        pointer(source["offsets"]),
        queues,
        workers,
        rows,
        batch,
        *extra,
    ):
        raise RuntimeError("native video decode failed")


if __name__ == "__main__":
    with ExitStack() as stack:
        run_decoder(Path(sys.argv[1]), stack)
