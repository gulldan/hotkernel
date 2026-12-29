"""Count requests meeting every supplied latency limit, before aggregation."""

from __future__ import annotations

import math
from typing import Any

from hotkernel.results import nonnegative

Row = dict[str, Any]
Limits = dict[str, float]
_COUNTS = ("on_time", "ttft_misses", "response_misses")


def latency_limits(ttft_ms: float | None, response_ms: float | None) -> Limits | None:
    """No implicit service objectives. Accept either limit independently."""
    limits = {"ttft_ms": ttft_ms, "response_ms": response_ms}
    if any(v is not None and (not nonnegative(v) or v == 0) for v in limits.values()):
        msg = "Latency limits must be positive, finite milliseconds."
        raise ValueError(msg)
    return {k: v for k, v in limits.items() if v is not None} or None


def measure_limits(rows: list[Row], limits: Limits) -> Row:
    """Test the intersection per request. A request can miss both limits."""
    first = limits.get("ttft_ms", math.inf)
    end = limits.get("response_ms", math.inf)
    on_time = late_first = late_end = 0
    for row in rows:
        late_first += row["first"] > first
        late_end += row["elapsed"] > end
        on_time += row["first"] <= first and row["elapsed"] <= end
    return {"on_time": on_time, "ttft_misses": late_first, "response_misses": late_end}


def missed_both(row: Row) -> int:
    """Use the measured union to distinguish overlapping deadline misses."""
    return int(row["ttft_misses"] + row["response_misses"] - (row["total"] - row["on_time"]))


def _consistent(row: Row, limits: Limits, *, timed: bool) -> bool:
    good, first, end = (row[k] for k in _COUNTS)
    if not all(type(n) is int and 0 <= n <= row["total"] for n in (good, first, end)):
        return False
    missed = row["total"] - good
    return bool(
        max(first, end) <= missed <= first + end
        and ("ttft_ms" in limits or not first)
        and ("response_ms" in limits or not end)
        and (limits.get("ttft_ms", 0) < limits.get("response_ms", math.inf) or missed == end)
        and (
            nonnegative(row["goodput_rps"])
            and math.isclose(row["goodput_rps"], good / row["wall_s"])
            if timed
            else "goodput_rps" not in row
        )
    )


def validate_limits(trial: Row, data: Row) -> bool:
    """Check pooled rates and pass/task counts without inferring overlap from percentiles."""
    metrics = trial["metrics"]
    rounds = trial["rounds"]
    groups = trial.get("categories", [])
    if "latency_limits" not in data:
        return not any(
            key in row for row in (metrics, *rounds, *groups) for key in (*_COUNTS, "goodput_rps")
        )
    limits = data["latency_limits"]
    return bool(
        "context" in data
        and isinstance(limits, dict)
        and limits
        and limits == latency_limits(limits.get("ttft_ms"), limits.get("response_ms"))
        and all(_consistent(row, limits, timed=True) for row in (metrics, *rounds))
        and all(_consistent(row, limits, timed=False) for row in groups)
        and all(
            sum(row[k] for row in section) == metrics[k]
            for section in (rounds, groups)
            if section
            for k in _COUNTS
        )
    )


def below_goodput_passes(candidate: Row, baseline: Row, minimum: float) -> list[int]:
    """Keep the raw rate gate and require gains among on-time responses as well."""
    if "goodput_rps" not in baseline["metrics"]:
        return []
    return [
        i
        for i, (after, before) in enumerate(
            zip(candidate["rounds"], baseline["rounds"], strict=True), 1
        )
        if not after["goodput_rps"] or after["goodput_rps"] < before["goodput_rps"] * minimum
    ]


def limits_label(limits: Limits) -> str:
    """Use consistent units in the summary and suggested experiments."""
    labels = {"ttft_ms": "first token", "response_ms": "full response"}
    return " · ".join(f"{label} ≤ {limits[k]:g} ms" for k, label in labels.items() if k in limits)
