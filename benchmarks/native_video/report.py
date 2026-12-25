"""Print medians for the native video comparison using only the standard library."""

import json
import sys
from pathlib import Path
from statistics import median, quantiles


def metrics(row):
    pods = row["pod_metrics"]
    steps = row["max_rank_step_ms"]
    return {
        "clips/s": row["clips_s"],
        "MFU %": 100 * row["mfu"],
        "loop s": row["train_s"],
        "fetch ms": 1000 * row["fetch_s"],
        "step p50 ms": median(steps),
        "step p99 ms": quantiles(steps, n=100, method="inclusive")[-1],
        "checkpoint ms": 1000 * row["checkpoint_s"],
        "wall s": max(p["wall_s"] for p in pods),
        "CPU s": sum(p["cpu_s"] for p in pods),
        "RSS GiB": max(p["rss_mib"] for p in pods) / 1024,
        "GPU GiB": max(p["device_mib"] for p in pods) / 1024,
    }


if __name__ == "__main__":
    rows = json.loads(Path(sys.argv[1]).read_text())
    for mode in ("cpu", "nvdec", "cpp"):
        trials = [
            metrics(row) for row in rows if row["round"] and row["variant"] == mode
        ]
        print(
            mode, {key: round(median(t[key] for t in trials), 3) for key in trials[0]}
        )
