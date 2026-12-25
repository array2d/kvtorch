"""Check both independent deployments and recompute throughput and MFU from raw trials."""

import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
a, b = ROOT / "tutorial/16-video-python", ROOT / "tutorial/17-video-cpp"
for name in ("config.json", "config-light.json", "training/__main__.py"):
    assert (a / name).read_bytes() == (b / name).read_bytes(), name
assert (a / "training/prepare.py").read_bytes() == (b / "encoder/__main__.py").read_bytes()


def check(config_name, record_name, high):
    config = json.loads((a / config_name).read_text())
    results = json.loads((ROOT / "benchmarks" / record_name).read_text())
    assert len(results) == 9
    for key in (
        "cache",
        "sample_ids_sha256",
        "loss_sha256",
        "state_sha256",
        "baseline_psnr",
        "restored_psnr",
    ):
        assert len({r[key] for r in results}) == 1, key
    for row in results:
        expected = dict(config)
        if row["variant"] == "prefetch":
            expected.update(python_prefetch=True)
        assert row["config"] == expected
        assert row["world"] == 16 and row["start"] == 0 and row["graphs"] == 1
        assert row["measured"] == config["steps"] - config["warmup"]
        assert row["restored_psnr"] > row["baseline_psnr"]
        assert 0 <= row["decoder_busy_pct"] <= 100 and 0 < row["gpu_busy_pct"] <= 100
        assert math.isclose(row["clips_s"] * row["train_s"], row["measured"] * 16 * config["batch"])
        if high:
            assert row["compile_backend"] == "inductor" and row["validation_clips"] == 64
            channels = [8] + [config["width"]] * 7 + [1]
            weights = [9 * x * y for x, y in zip(channels, channels[1:])]
            flops = 180 * 320 * (6 * sum(weights) - 2 * weights[0])
            assert row["model_flops_per_clip"] == flops
            assert math.isclose(row["mfu"], row["clips_s"] * flops / (16 * config["peak_tflops"] * 1e12))
    for mode in ("python", "prefetch", "cpp"):
        group = [r for r in results if r["variant"] == mode]
        assert len(group) == 3
        keys = ["clips_s", "train_s", "fetch_s", "gpu_busy_pct", "decoder_busy_pct", "launch_s", "peak_mib"]
        if high:
            keys.append("mfu")
        print(config_name, mode, {k: round(median(r[k] for r in group), 5) for k in keys})


check("config-light.json", "video-a800.json", False)
check("config.json", "video-high-a800.json", True)
