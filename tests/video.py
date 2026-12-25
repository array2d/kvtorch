"""Check both independent deployments and recompute throughput and MFU from raw trials."""

import itertools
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
            weights = [9 * x * y for x, y in itertools.pairwise(channels)]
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


def check_native():
    import ast
    from collections import Counter

    root = ROOT / "benchmarks"
    native = root / "native_video"
    assert (native / "config.json").read_bytes() == (b / "config.json").read_bytes()

    def model(path):
        tree = ast.parse(path.read_text())
        return ast.dump(next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Restore"))

    assert model(native / "train.py") == model(b / "training/__main__.py")
    for path in native.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                modules = [node.module or ""]
            elif isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            else:
                continue
            assert not {m.split(".")[0] for m in modules} & {"kvtorch", "kvspace", "deepx_heap_cuda"}, path

    reference = json.loads((root / "video-high-a800.json").read_text())[0]
    rows = json.loads((root / "video-native-a800.json").read_text())
    assert len(rows) == 11
    for trial in (1, 2, 3, None):
        modes = [row["variant"] for row in rows if row["round"] == trial]
        assert Counter(modes) == Counter(["cpu", "nvdec"] + (["cpp"] if trial else []))
    for row in rows:
        for field in (
            "cache", "sample_ids_sha256", "loss_sha256", "state_sha256", "restored_psnr",
            "baseline_psnr", "world", "measured", "compile_backend", "graphs", "model_flops_per_clip",
            "validation_clips",
        ):
            assert row[field] == reference[field], field
        cfg = json.loads((native / "config.json").read_text())
        assert row["config"] == cfg
        if row["variant"] != "cpp":
            assert (row["workers"], row["prefetch"]) == ((4, 1) if row["round"] else (2, 2))
        assert len(row["max_rank_step_ms"]) == row["measured"]
        assert all(0 < ms < row["train_s"] * 1000 for ms in row["max_rank_step_ms"])
        assert len(row["pod_metrics"]) == 2
        for pod in row["pod_metrics"]:
            assert pod["wall_s"] > row["train_s"]
            assert min(pod[k] for k in ("cpu_s", "rss_mib", "device_mib", "samples")) > 0
        rate = row["measured"] * row["world"] * cfg["batch"] / row["train_s"]
        assert math.isclose(rate, row["clips_s"])
        assert math.isclose(row["mfu"], rate * row["model_flops_per_clip"] / (16 * 312e12))
    for mode in ("cpu", "nvdec", "cpp"):
        group = [row for row in rows if row["variant"] == mode and row["round"]]
        print(mode, "median clips/s", median(row["clips_s"] for row in group))


check_native()
