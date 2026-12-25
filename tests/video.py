"""CPU contract and result checks for the independent video deployments."""

import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
a, b = ROOT / "tutorial/16-video-python", ROOT / "tutorial/17-video-cpp"
for name in ("config.json", "training/__main__.py"):
    assert (a / name).read_bytes() == (b / name).read_bytes(), name
assert (a / "training/prepare.py").read_bytes() == (b / "encoder/__main__.py").read_bytes()
config = json.loads((a / "config.json").read_text())
results = json.loads((ROOT / "benchmarks/video-a800.json").read_text())
assert len(results) == 9
for key in ("cache", "sample_ids_sha256", "loss_sha256", "state_sha256", "baseline_psnr", "restored_psnr"):
    assert len({r[key] for r in results}) == 1, key
for row in results:
    expected = dict(config)
    if row["variant"] == "prefetch":
        expected.update(python_prefetch=True)
    assert row["config"] == expected
    assert row["world"] == 16 and row["start"] == 0 and row["graphs"] == 1
    assert row["measured"] == config["steps"] - config["warmup"]
    assert row["restored_psnr"] > row["baseline_psnr"]
    assert 0 < row["decoder_busy_pct"] <= 100 and 0 < row["gpu_busy_pct"] <= 100
    assert math.isclose(row["clips_s"] * row["train_s"], row["measured"] * 16 * config["batch"])
for mode in ("python", "prefetch", "cpp"):
    group = [r for r in results if r["variant"] == mode]
    assert len(group) == 3
    print(
        mode,
        {
            k: round(median(r[k] for r in group), 3)
            for k in ("clips_s", "train_s", "fetch_s", "gpu_busy_pct", "decoder_busy_pct", "launch_s")
        },
    )
