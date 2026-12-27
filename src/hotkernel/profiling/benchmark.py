"""Validate and summarize paired CUDA Graph timings without loading PyTorch."""

from __future__ import annotations

import sys
from statistics import median
from typing import Any

_PAIRS = 21


def _count(value: object) -> bool:
    return type(value) is int and value > 0


def _positive(value: object, field: str) -> float:
    if not isinstance(value, int | float) or isinstance(value, bool):
        msg = f"{field} must be a number."
        raise TypeError(msg)
    if not 0 < value <= sys.float_info.max:
        msg = f"{field} must be positive and finite."
        raise ValueError(msg)
    return float(value)


def _validate(data: dict[str, Any]) -> None:
    if not isinstance(data, dict):
        msg = "Expected a CUDA Graph benchmark object."
        raise TypeError(msg)
    if data.get("benchmark") != "cuda_graph" or data.get("mode") != "compare":
        msg = "Expected a CUDA Graph benchmark from --mode compare."
        raise ValueError(msg)
    if not isinstance(data.get("correct"), bool):
        msg = "Expected a boolean correctness result."
        raise TypeError(msg)
    for key in ("checks", "steps_per_sample"):
        if not _count(data.get(key)):
            msg = f"{key} must be a positive integer."
            raise ValueError(msg)
    shape = data.get("shape")
    if not isinstance(shape, list) or not shape or not all(map(_count, shape)):
        msg = "Expected a nonempty shape with positive integer dimensions."
        raise ValueError(msg)
    device = data.get("device")
    if not isinstance(device, str) or not device.strip():
        msg = "Expected a GPU device name."
        raise ValueError(msg)
    caveats = data.get("caveats", [])
    if not isinstance(caveats, list) or not all(isinstance(c, str) for c in caveats):
        msg = "Expected a list of benchmark caveats."
        raise TypeError(msg)


def _times(pairs: object) -> tuple[list[float], list[float], list[float]]:
    if not isinstance(pairs, list) or len(pairs) != _PAIRS:
        msg = f"Expected {_PAIRS} paired CUDA Graph measurements."
        raise ValueError(msg)
    eager: list[float] = []
    graph: list[float] = []
    ratios: list[float] = []
    for i, pair in enumerate(pairs):
        if not isinstance(pair, dict):
            msg = f"Expected a measurement object at pairs[{i}]."
            raise TypeError(msg)
        if "first" in pair and pair["first"] not in ("eager", "graph"):
            msg = f"Expected eager or graph at pairs[{i}].first."
            raise ValueError(msg)
        a = _positive(pair.get("eager_us"), f"pairs[{i}].eager_us")
        b = _positive(pair.get("graph_us"), f"pairs[{i}].graph_us")
        eager.append(a)
        graph.append(b)
        ratios.append(_positive(a / b, f"pairs[{i}] timing ratio"))
    return eager, graph, sorted(ratios)


def summarize_graph(data: dict[str, Any]) -> dict[str, Any]:
    """Recompute the paired effect and its confidence interval from raw time samples."""
    _validate(data)
    eager, graph, ratios = _times(data.get("pairs"))
    eager_us, graph_us, speedup = median(eager), median(graph), median(ratios)
    # For 21 independent pairs the central binomial interval with ranks 6..16
    # covers the median with at least 95% confidence (97.34% due to discreteness).
    low, high = ratios[5], ratios[-6]
    if not data["correct"]:
        verdict, headline = "incorrect", "CUDA Graph replay failed the output check"
    elif low > 1:
        verdict, headline = "faster", "CUDA Graph replay reduced step time"
    elif high < 1:
        verdict, headline = "slower", "CUDA Graph replay increased step time"
    else:
        verdict, headline = "inconclusive", "No clear step-time difference with CUDA Graph replay"
    summary = f"{headline}. "
    if data["correct"]:
        summary += (
            f"Median per step on {data['device']} was {eager_us:.4g} µs eager and "
            f"{graph_us:.4g} µs with replay. Median eager/replay ratio across {_PAIRS} pairs "
            f"was {speedup:.4g} (95% interval {low:.4g} to {high:.4g})."
        )
    else:
        summary += "Resolve the output mismatch before comparing timings."
    return {
        "benchmark": "cuda_graph",
        "mode": "compare",
        "headline": headline,
        "summary": summary,
        "verdict": verdict,
        "speedup": speedup,
        "speedup_ci95": [low, high],
        "pairs_count": _PAIRS,
        "eager_p50_us": eager_us,
        "graph_p50_us": graph_us,
        "caveats": data.get("caveats", []),
        "device": data["device"],
        "correct": data["correct"],
        "checks": data["checks"],
        "shape": data["shape"],
        "steps_per_sample": data["steps_per_sample"],
    }
