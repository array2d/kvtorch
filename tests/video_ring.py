"""One-GPU audit of the two independent decoders against FFmpeg software decode.

Run after preparing Xiph data and building the native decoder. Host reads here
are confined to the audit. The training process borrows CUDA views directly.
"""

import hashlib
import json
import os
import runpy
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import av
import torch

from kvtorch.config import write_config
from kvtorch.kvspace import connect, load_counter

ROOT = Path(__file__).resolve().parents[1] / "tutorial"
A = ROOT / "16-video-python"
B = ROOT / "17-video-cpp"


def audit(run):
    py, cpp = [runpy.run_path(str(p / "training/input_video.py")) for p in (A, B)]
    cfg = json.loads((A / "config.json").read_text())
    cfg.update(workers_per_pod=1, steps=75, batch=5, eval_batch=5)
    with connect(run, create=True) as space:
        write_config(space, "/configuration/", cfg)
        write_config(space, "/job/", dict(pods=1, pod=0, restore=dict(step=0)))
    digest, cache = py["load_cache"](run, cfg)
    ids = ((torch.arange(375) + cfg["seed"]) * 73 % 375).reshape(-1, 5)
    ids = torch.cat([ids, torch.arange(375, 380)[None]])
    assert len(ids.flatten().unique()) == 380
    worker = subprocess.Popen([sys.executable, B / "decoder", run])
    try:
        deadline = time.monotonic() + 60
        while not (run / "input-ready").exists():
            if worker.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError("decoder startup failed")
            time.sleep(0.05)
        assert cpp["load_cache"](run, cfg)[0] == digest
        streams = [m["batches"](run, cache, ids, cfg, 0, 0) for m in (py, cpp)]
        addresses = set()
        packet = memoryview(cache["packets"].numpy())
        offsets = cache["offsets"].tolist()
        software = av.CodecContext.create("h264", "r")
        software.thread_count = 1
        result = hashlib.sha256()
        for n, (a, b) in enumerate(zip(*streams, strict=True)):
            with a as left, b as right:
                assert right.is_cuda and torch.equal(left, right)
                addresses.add(right.data_ptr())
                if n == 0:
                    time.sleep(0.1)
                    with connect(run / "input") as space:
                        root = "/input/rank/@uint32:0/"
                        assert load_counter(space, root + "consumed") == 0
                        assert load_counter(space, root + "published") <= 2
                cpu = right.cpu()
                result.update(cpu.numpy())
                for clip, frames in zip(ids[n].tolist(), cpu, strict=True):
                    for j in range(8):
                        i = clip * 8 + j
                        (frame,) = software.decode(av.Packet(packet[offsets[i] : offsets[i + 1]]))
                        assert torch.equal(frames[j], torch.from_numpy(frame.to_ndarray()[:180]))
                    assert torch.equal(frames[8], cache["target"][clip])
        assert len(addresses) == 2 and n + 1 == len(ids)
        assert worker.wait(timeout=30) == 0
        with connect(run / "input") as space:
            assert (
                load_counter(space, root + "published") == load_counter(space, root + "consumed") == len(ids)
            )
        print("PASS 380 clips, two CUDA slot addresses, Python/C++/software agreement", result.hexdigest())
    finally:
        if worker.poll() is None:
            worker.kill()
            worker.wait()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=os.environ["KVTORCH_DATA"]) as directory:
        audit(Path(directory) / "run")
