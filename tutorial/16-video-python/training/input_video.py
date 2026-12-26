"""In-process Python/PyAV decode with delayed frame draining across GOP boundaries."""

import hashlib
import os
from contextlib import contextmanager
from pathlib import Path

import torch

from kvtorch.config import read_config
from kvtorch.kvspace import connect
from kvtorch.kvtorch import _value

VARIANT = "python"


def decode(cache, ids, cfg, local):
    import av

    torch.cuda.set_device(local)
    targets = cache["target"].cuda()
    hw = av.codec.hwaccel.HWAccel(
        "cuda",
        device=str(local),
        is_hw_owned=True,
        allow_software_fallback=False,
        options={"primary_ctx": "0", "current_ctx": "1"},
    )
    decoder = av.CodecContext.create("h264", "r", hwaccel=hw)
    decoder.thread_count = 1
    decoder.open()
    offsets = cache["offsets"].tolist()
    packets = memoryview(cache["packets"].numpy())

    def frames():
        for clip in ids.flatten().tolist():
            for i in range(clip * 8, clip * 8 + 8):
                yield from decoder.decode(av.Packet(packets[offsets[i] : offsets[i + 1]]))
        yield from decoder.decode(None)

    decoded = frames()
    buffers = torch.empty((2, cfg["batch"], 9, 180, 320), dtype=torch.uint8, device="cuda")

    @contextmanager
    def borrow(x):
        yield x
        torch.cuda.current_stream().record_event().synchronize()

    for index, row in enumerate(ids.tolist()):
        buffer = buffers[index % 2]
        refs = []
        for dst, clip in zip(buffer, row):
            for channel in range(8):
                frame = next(decoded)
                if (frame.width, frame.height) != (320, 180) or frame.format.name != "cuda":
                    raise ValueError("expected GPU output")
                plane = frame.planes[0]
                refs.append(frame)
                dst[channel].copy_(torch.from_dlpack(plane.__dlpack__()).view(180, 320))
            dst[8].copy_(targets[clip])
            # Bound the number of live NVDEC surfaces for large batches.
            if len(refs) == 32:
                torch.cuda.current_stream().synchronize()
                refs.clear()
        torch.cuda.current_stream().synchronize()
        yield borrow(buffer)
    if next(decoded, None) is not None:
        raise RuntimeError("extra frames")


def batches(run, cache, ids, cfg, rank, local, occupancy=None):
    from concurrent.futures import ThreadPoolExecutor

    stream = decode(cache, ids, cfg, local)
    if not cfg.get("python_prefetch", False):
        yield from stream
        return
    # One future in flight. The previous buffer is free before the next submission.
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(next, stream, None)
        while (current := pending.result()) is not None:
            pending = pool.submit(next, stream, None)
            yield current


def load_cache(run, cfg):
    with connect(Path(os.environ["KVTORCH_DATA"]) / cfg["dataset"]) as space:
        cache = {k: _value(space, "/video/" + k).clone() for k in ("offsets", "packets", "target")}
        digest = read_config(space, "/metadata/")["sha256"]
    h = hashlib.sha256()
    for key in ("packets", "offsets", "target"):
        h.update(cache[key].numpy())
    if h.hexdigest() != digest:
        raise ValueError("changed video cache")
    return digest, cache
