"""Compare rank-zero BENCH lines from matched, fresh runs of tutorials 14 and 15."""

import argparse
import json
import math
from pathlib import Path
from statistics import median


def records(path):
    current = None
    for line in path.read_text().splitlines():
        if line.startswith("BENCH "):
            if current is not None:
                yield current
            current = json.loads(line[6:])
        elif current is not None and line.startswith("pod="):
            pod, _, detail = line.partition(" ")
            if detail.startswith("launch_s="):
                current.setdefault("launches", {})[pod] = float(detail.split("=", 1)[1])
            elif detail.startswith("state="):
                current.setdefault("states", {})[pod] = json.loads(detail.split("=", 1)[1])
    if current is None:
        raise ValueError(f"no BENCH record in {path}")
    yield current


def compare(rows, loss_atol=0.0):
    if not math.isfinite(loss_atol) or loss_atol < 0:
        raise ValueError("expected finite nonnegative loss tolerance")
    groups = {"integrated": [], "split": []}
    reference = None
    for row in rows:
        signature = {
            k: row[k]
            for k in (
                "config",
                "world",
                "gpu",
                "torch_version",
                "compile_backend",
                "parameters",
                "flops_per_token",
                "targets",
            )
        }
        if reference is None:
            reference = signature
        for key, value in reference.items():
            if signature[key] != value:
                raise ValueError(f"mismatched {key}")
        c = row["config"]
        measured = c["steps"] - c["warmup"]
        if (
            row["start"]
            or measured <= 0
            or row["measured"] != measured
            or row["targets"][-1] != c["steps"]
            or len(row["losses"]) != c["steps"]
            or not all(map(math.isfinite, row["losses"]))
            or row["graphs_max"] != 1
            or row["compile_backend"] != "inductor"
        ):
            raise ValueError("expected a complete fresh run with one compiled graph")
        tokens = c["batch"] * c["length"] * c["accumulation"] * row["world"]
        rate = tokens * measured / row["train_s"]
        expected = dict(
            tokens_per_step=tokens,
            tokens_s=rate,
            step_ms=1000 * row["train_s"] / measured,
            mfu=rate * row["flops_per_token"] / (row["world"] * c["peak_tflops"] * 1e12),
        )
        for key, value in expected.items():
            if not math.isfinite(value) or value <= 0 or not math.isclose(value, row[key]):
                raise ValueError(f"invalid {key}")
        if "states" in row:
            states = row["states"]
            if len(states) * c["workers_per_pod"] != row["world"] or any(
                state != states["pod=0"] for state in states.values()
            ):
                raise ValueError("incomplete or divergent pod snapshots")
        groups[row["variant"]].append(row)
    if not groups["split"] or len(groups["split"]) != len(groups["integrated"]):
        raise ValueError("supply equal numbers of integrated and split runs")
    traces = [r["losses"] for runs in groups.values() for r in runs]
    spread = max(max(step) - min(step) for step in zip(*traces))
    if spread > loss_atol:
        raise ValueError(f"loss spread {spread} exceeds {loss_atol}")
    summary = {"max_loss_spread": spread, "loss_atol": loss_atol}
    all_runs = groups["integrated"] + groups["split"]
    if all("states" in row for row in all_runs):
        summary["distinct_state_digests"] = len({row["states"]["pod=0"]["sha256"] for row in all_runs})
    for variant, runs in groups.items():
        stats = {
            key: median(r[key] for r in runs)
            for key in ("mfu", "tokens_s", "step_ms", "peak_allocated_gib", "checkpoint_s", "loop_s")
        }
        if all(len(r.get("launches", {})) * r["config"]["workers_per_pod"] == r["world"] for r in runs):
            stats["launch_s"] = median(max(r["launches"].values()) for r in runs)
        stats.update(runs=len(runs), mfu_range=[min(r["mfu"] for r in runs), max(r["mfu"] for r in runs)])
        summary[variant] = stats
    summary["split_minus_integrated_pp"] = 100 * (summary["split"]["mfu"] - summary["integrated"]["mfu"])
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path, nargs="+")
    parser.add_argument(
        "--loss-atol", type=float, default=0.0, help="maximum absolute loss spread at any step"
    )
    args = parser.parse_args()
    print(json.dumps(compare((row for path in args.logs for row in records(path)), args.loss_atol), indent=2))
