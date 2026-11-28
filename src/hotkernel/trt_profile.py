"""Read timing and layer exports from NVIDIA trtexec."""

import json
import math
import statistics
from pathlib import Path
from typing import Any


def _rows(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as source:
        rows = json.load(source)
    if not isinstance(rows, list) or not rows or not all(isinstance(row, dict) for row in rows):
        msg = f"{path}: expected a non-empty JSON array of trtexec records"
        raise ValueError(msg)
    return rows


def _milliseconds(row: dict[str, Any], key: str) -> float:
    value = row.get(key)
    # JSON numbers only: bool is an int subclass but not a time.
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        msg = f"invalid or missing {key} in trtexec export"
        raise ValueError(msg)
    return value


def summarize(times: Path, layers: Path, top: int) -> dict[str, Any]:
    """Summarize end-to-end timings and rank the top layers by mean time."""
    samples = _rows(times)
    timings = {}
    for key, label in (
        ("computeMs", "gpu_compute"),
        ("latencyMs", "inference_latency"),
        ("h2dMs", "host_to_device"),
        ("d2hMs", "device_to_host"),
    ):
        if key != "computeMs" and all(key not in row for row in samples):
            continue
        values = [_milliseconds(row, key) for row in samples]
        p95 = (
            statistics.quantiles(values, n=100, method="inclusive")[94]
            if len(values) > 1
            else values[0]
        )
        timings[label] = {
            "mean_ms": round(statistics.fmean(values), 6),
            "p50_ms": round(statistics.median(values), 6),
            "p95_ms": round(p95, 6),
        }

    ranked = []
    iterations = None
    for row in _rows(layers):
        if "name" not in row and type(row.get("count")) is int:
            iterations = row["count"]
            continue
        if not isinstance(row.get("name"), str) or not row["name"]:
            msg = "missing layer name in trtexec export"
            raise ValueError(msg)
        ranked.append({"name": row["name"], "mean_ms": _milliseconds(row, "averageMs")})
    total = sum(row["mean_ms"] for row in ranked)
    if not ranked or total <= 0:
        msg = "trtexec exported no measured layer time"
        raise ValueError(msg)
    ranked.sort(key=lambda row: row["mean_ms"], reverse=True)
    return {
        "samples": len(samples),
        "timings": timings,
        "layer_iterations": iterations,
        "layer_count": len(ranked),
        "sum_layer_mean_ms": round(total, 6),
        "top_layers": [
            {**row, "share_pct": round(100 * row["mean_ms"] / total, 2)} for row in ranked[:top]
        ],
        "times_file": str(times.resolve()),
        "layers_file": str(layers.resolve()),
    }
