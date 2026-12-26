"""Run PyAV threads against the same slot ring as tutorial 17's C++ producer."""

import ctypes as C
import os
import runpy
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from pathlib import Path

import av
import torch


def decode(
    codec, packets, offsets, queues, workers, rows, batch, height, length, lanes, slots
):
    if lanes < 1 or batch % lanes:
        raise ValueError("one disjoint stripe per lane required")
    ptr, num = C.c_void_p, C.c_int
    lib = C.CDLL(os.environ["HD_DECODER_LIBRARY"])
    lib.pack.argtypes = [ptr, num, num, ptr, num, ptr, num, ptr]
    atomic = C.CDLL("libatomic.so.1")
    load, store = atomic.__atomic_load_8, atomic.__atomic_store_8
    load.argtypes, load.restype = [ptr, num], C.c_uint64
    store.argtypes, store.restype = [ptr, C.c_uint64, num], None
    cuda = C.CDLL("libcudart.so")
    cuda.cudaMemcpy.argtypes = [ptr, ptr, C.c_size_t, num]
    index = (C.c_int64 * 641).from_address(offsets)
    data = memoryview((C.c_ubyte * index[-1]).from_address(packets)).cast("B")
    stop = threading.Event()
    gates = [threading.Barrier(lanes, timeout=120) for _ in range(workers)]
    pixels = 180 * 320

    def worker(device, lane):
        torch.cuda.set_device(device)
        torch.empty(1, device="cuda")
        hw = av.codec.hwaccel.HWAccel(
            "cuda",
            device=str(device),
            is_hw_owned=True,
            allow_software_fallback=False,
            options={"primary_ctx": "0", "current_ctx": "1"},
        )
        decoder = av.CodecContext.create(codec.decode(), "r", hwaccel=hw)
        decoder.thread_count = 1
        decoder.open()
        q = queues[device]
        ids = (C.c_int64 * (rows * batch)).from_address(q.ids)
        for row in range(rows):
            while load(q.consumed, 2) + slots <= row:
                if stop.wait(0.0001):
                    return
            for sample in range(lane, batch, lanes):
                clip = ids[row * batch + sample]
                start = (320 if clip >= 375 else 0) + (
                    clip % 375 % (320 // length)
                ) * length
                dst = q.frames + ((row % slots) * batch + sample) * 9 * pixels
                for t in range(length):
                    if stop.is_set():
                        return
                    i = start + t
                    (frame,) = decoder.decode(av.Packet(data[index[i] : index[i + 1]]))
                    if t % (length // 8):
                        continue
                    if (frame.width, frame.height, frame.format.name) != (
                        height * 16 // 9,
                        height,
                        "cuda",
                    ):
                        raise ValueError("unexpected NVDEC surface")
                    y, uv = frame.planes
                    if lib.pack(
                        dst + t // (length // 8) * pixels,
                        clip,
                        height,
                        y.buffer_ptr,
                        y.line_size,
                        uv.buffer_ptr,
                        uv.line_size,
                        None,
                    ):
                        raise RuntimeError("pack failed")
                if cuda.cudaMemcpy(
                    dst + 8 * pixels, q.targets + clip * pixels, pixels, 3
                ):
                    raise RuntimeError("target copy failed")
            torch.cuda.current_stream().synchronize()
            gates[device].wait()
            if lane == 0:
                store(q.published, row + 1, 3)
        while load(q.consumed, 2) < rows:
            if stop.wait(0.0001):
                return

    with ThreadPoolExecutor(max_workers=workers * lanes) as pool:
        tasks = [
            pool.submit(worker, d, l) for d in range(workers) for l in range(lanes)
        ]
        try:
            for task in as_completed(tasks):
                task.result()
        finally:
            stop.set()
            for gate in gates:
                gate.abort()


if __name__ == "__main__":
    decoder = runpy.run_path(os.environ["RING_DECODER"])
    with ExitStack() as stack:
        decoder["run_decoder"](Path(sys.argv[1]), stack, producer=decode)
