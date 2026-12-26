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
from contextlib import nullcontext

import torch

from kvtorch.config import write_config
from kvtorch.kvspace import connect, load_counter

ROOT = Path(__file__).resolve().parents[1] / "tutorial"
A = ROOT / "16-video-python"
B = ROOT / "17-video-cpp"


def audit(run):
    import av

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


def produce(run, slots, steps, ready):
    import ctypes
    from contextlib import ExitStack
    from kvtorch.kvtorch import write_tensor

    os.environ["KVTORCH_DATA"] = str(run)
    configuration = dict(dataset="hd-1080-32", source_height=1080, source_frames=32,
                         decoder="h264", decode_threads=1, ring_slots=slots, seed=0,
                         batch=1, workers_per_pod=1, steps=steps - 1)
    with connect(run, create=True) as kvspace:
        write_config(kvspace, "/configuration/", configuration)
        write_config(kvspace, "/job/", dict(pods=1, pod=0, restore=dict(step=0)))
    with connect(run / configuration["dataset"], create=True) as cache:
        digest = hashlib.sha256()
        for key, tensor in dict(packets=torch.zeros(640, dtype=torch.uint8), offsets=torch.arange(641),
                                target=torch.zeros((450, 180, 320), dtype=torch.uint8)).items():
            write_tensor(cache, "/video/" + key, tensor)
            digest.update(tensor.numpy())
        write_config(cache, "/metadata/", dict(sha256=digest.hexdigest()))

    def synthetic(codec, packets, offsets, queues, workers, rows, batch, height, length, lanes, depth):
        assert (codec, workers, rows, batch, height, length, lanes, depth) == (b"h264", 1, steps, 1, 1080, 32, 1, slots)
        queue = queues[0]
        atomic = ctypes.CDLL("libatomic.so.1")
        load = atomic.__atomic_load_8
        load.argtypes, load.restype = [ctypes.c_void_p, ctypes.c_int], ctypes.c_uint64
        store = atomic.__atomic_store_8
        store.argtypes, store.restype = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int], None
        fill = ctypes.CDLL("libcuda.so.1").cuMemsetD32_v2
        fill.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_size_t]
        size = 9 * 180 * 320
        for index in range(rows):
            while load(queue.consumed, 2) + depth <= index:
                time.sleep(0.0001)
            if fill(queue.frames + index % depth * size, index, size // 4):
                raise RuntimeError("device fill failed")
            torch.cuda.synchronize()
            store(queue.published, index + 1, 3)
            if index + 1 == depth:
                ready.set()
        while load(queue.consumed, 2) < rows:
            time.sleep(0.0001)

    with ExitStack() as stack:
        runpy.run_path(str(B / "decoder/__main__.py"))["run_decoder"](run, stack, producer=synthetic)


def compare(run, variant, source, steps):
    from kvtorch.kvtorch import live_training_fields, reserve_state, restore_adamw, read_state

    def build():
        model = torch.nn.Sequential(torch.nn.Linear(256, 256), torch.nn.ReLU(), torch.nn.Linear(256, 1)).cuda()
        return model, torch.optim.AdamW(model.parameters(), foreach=False)

    torch.manual_seed(117)
    model, optimizer = build()
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    if source is None:
        run.mkdir(exist_ok=True)
        native = torch.empty((1, 9, 180, 320), device="cuda", dtype=torch.uint8)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    free, total = torch.cuda.mem_get_info()
    start = time.perf_counter()
    recovery = 0
    for index in range(steps):
        if source is None:
            native.view(torch.int32).fill_(index)
        with next(source) if source is not None else nullcontext(native) as slot:
            inputs = slot.flatten()[:32768].view(128, 256).float() / 255
            optimizer.zero_grad(set_to_none=True)
            loss = model(inputs).square().mean()
            loss.backward()
            optimizer.step()
        if (index + 1) % 200:
            continue
        torch.cuda.synchronize()
        begin = time.perf_counter()
        free = min(free, torch.cuda.mem_get_info()[0])
        if variant == "kvtorch":
            path = run / f"save-{index + 1}"
            fields = live_training_fields(model, optimizer, scaler, step=index + 1, accumulated=0)
            with connect(path, create=True) as kvspace:
                reserve_state(kvspace, "training", fields, number=index + 1)
            del fields, model, optimizer
            model, optimizer = build()
            with connect(path) as kvspace:
                state = read_state(kvspace, "training")
                assert state["step"].item() == index + 1
                restore_adamw(model, optimizer, scaler, state)
                del state
        else:
            path = run / f"save-{index + 1}.pt"
            torch.save((model.state_dict(), optimizer.state_dict(), index + 1), path)
            del model, optimizer
            weights, state, step = torch.load(path, weights_only=True)
            assert step == index + 1
            model, optimizer = build()
            model.load_state_dict(weights)
            optimizer.load_state_dict(state)
            del weights, state
        torch.cuda.synchronize()
        recovery += time.perf_counter() - begin
    elapsed = time.perf_counter() - start
    digest = hashlib.sha256()
    for tensor in live_training_fields(model, optimizer, scaler, accumulated=0).values():
        digest.update(tensor.cpu().numpy().tobytes())
    print(json.dumps(dict(variant=variant, steps_s=steps / elapsed, save_restore_s=recovery,
                          device_used_bytes=total - free, peak_bytes=torch.cuda.max_memory_allocated(), digest=digest.hexdigest())), flush=True)
    return digest.digest()


def stress(run, slots, steps, variant=None):
    torch.empty(1, device="cuda:0")
    context = torch.multiprocessing.get_context("spawn")
    ready = context.Event()
    worker = context.Process(target=produce, args=(run, slots, steps, ready))
    worker.start()
    try:
        assert ready.wait(30)
        batches = runpy.run_path(str(B / "training/input_video.py"))["batches"]
        occupancy = []
        config = dict(source_height=1080, ring_slots=slots, batch=1)
        sequence = torch.cat((torch.arange(steps - 1) * 73 % 375, torch.tensor([375])))[:, None]
        source = batches(run, None, sequence, config, 0, 0, occupancy)
        if variant:
            result = compare(run, variant, source, steps)
            worker.join(30)
            assert worker.exitcode == 0
            return result
        addresses = set()
        for index, batch in enumerate(source):
            with batch as frames:
                if index % 127 == 0:
                    time.sleep(0.002)
                addresses.add(frames.data_ptr())
                assert (frames.view(torch.int32) == index).all().item()
        worker.join(30)
        assert worker.exitcode == 0 and len(addresses) == slots
        assert len(occupancy) == steps and 0 <= min(occupancy) <= max(occupancy) == slots
        print(f"PASS steps={steps} slots={slots} reused={steps-slots} empty={occupancy.count(0)} full={occupancy.count(slots)}")
    finally:
        if worker.is_alive():
            worker.kill()
            worker.join()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=os.environ.get("KVTORCH_DATA")) as directory:
        if sys.argv[1:] == ["--compare"]:
            torch.cuda.set_device(0)
            compare(Path(directory), "native", None, 200)
            variants = ["native", "ring", "kvtorch"]
            results = set()
            for trial in range(3):
                for variant in variants[trial:] + variants[:trial]:
                    run = Path(directory) / f"{trial}-{variant}"
                    result = compare(run, variant, None, 2000) if variant == "native" else stress(run, 16, 2000, variant)
                    results.add(result)
            assert len(results) == 1
        elif sys.argv[1:] == ["--synthetic"]:
            stress(Path(directory) / "run", 16, 2000)
        else:
            audit(Path(directory) / "run")
