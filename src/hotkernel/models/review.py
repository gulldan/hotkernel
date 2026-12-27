"""Connect model suggestions to the measured baseline and any checked variants."""

from __future__ import annotations

import math
import re
from statistics import median
from typing import Any

from hotkernel.measurement.verdict import MAX_INTERVAL_PAIRS, MIN_INTERVAL_PAIRS, median_interval
from hotkernel.models.pipeline import pipeline_checks

Row = dict[str, Any]
_DIRECTIONS = {"HtoD": "CPU → GPU", "DtoH": "GPU → CPU"}
_ROUTE = {"preprocess": "HtoD", "postprocess": "DtoH", "scalar_read": "DtoH"}
_COPY = re.compile(r"\[?(?:CUDA )?memcpy (HtoD|DtoH)\b", re.IGNORECASE)
_GENERIC = {
    "view",
    "contiguous",
    "to",
    "empty",
    "flatten",
    "reshape",
    "copy",
    "clone",
    "GPU to CPU",
    "CPU to GPU",
}
_MIN_PAIRS = 2


def _positive(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and 0 < value < math.inf


def _copy_totals(trace: Row) -> Row:
    rows = trace.get("kernels")
    if isinstance(aggregates := trace.get("host_copies"), dict):
        return aggregates
    # Older reports have no aggregates. An incomplete top-k can hide additional copies.
    if not isinstance(rows, list) or len(rows) != trace.get("n_kernels"):
        return {}
    totals: Row = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("name"), str):
            return {}
        if not (match := _COPY.match(row["name"])):
            continue
        key = "HtoD" if match[1].lower() == "htod" else "DtoH"
        if not (_positive(row.get("device_time_us")) and _positive(row.get("calls"))):
            return {}
        stats = totals.setdefault(key, {"device_time_us": 0.0, "calls": 0})
        stats["device_time_us"] += row["device_time_us"]
        stats["calls"] += row["calls"]
    return totals


def _copies(trace: Row) -> Row:
    calls = trace.get("profiled_calls")
    if type(calls) is not int or calls < 1:
        return {}
    timings = _copy_totals(trace)
    result = {}
    for key, label in _DIRECTIONS.items():
        row = timings.get(key)
        if not isinstance(row, dict):
            continue
        if _positive(row.get("device_time_us")) and _positive(row.get("calls")):
            result[key] = {
                "direction": label,
                "us_per_call": round(row["device_time_us"] / calls, 5),
                "copies_per_call": row["calls"] / calls,
            }
    return result


def _leading_copy(trace: Row) -> str | None:
    rows = trace.get("kernels")
    if not rows or not isinstance(rows[0], dict):
        return None
    name = rows[0].get("name") or rows[0].get("short_name")
    match = _COPY.match(str(name))
    if match is None:
        return None
    return "htod" if match[1].lower() == "htod" else "dtoh"


def _checks(trace: Row) -> list[Row]:
    items = pipeline_checks(trace)
    copies = _copies(trace)
    locations = trace.get("stage_locations")
    for item in items:
        stage = item["measurements"].get("stage")
        if isinstance(locations, dict) and isinstance(source := locations.get(stage), dict):
            item["location"] = source
        if transfer := copies.get(_ROUTE.get(item["kind"])):
            item["model_copy"] = transfer
    if (preferred := _leading_copy(trace)) is not None:
        # Prefer the relevant CPU boundary when the largest CUDA event is a copy.
        start = next(
            (
                i
                for i, item in enumerate(items)
                if item["kind"] == "roundtrip" or _ROUTE.get(item["kind"], "").lower() == preferred
            ),
            None,
        )
        if start is not None:
            items.insert(0, items.pop(start))
    return items


def _paired_samples(pair: Row) -> Row:
    before = (pair.get("baseline") or {}).get("samples_ms")
    after = (pair.get("candidate") or {}).get("samples_ms")
    if not isinstance(before, list) or not isinstance(after, list):
        return {}
    if len(before) != len(after) or len(before) < _MIN_PAIRS:
        return {}
    if not all(map(_positive, before)) or not all(map(_positive, after)):
        return {}
    changes = [a - b for a, b in zip(before, after, strict=True)]
    result: Row = {
        "pairs": len(changes),
        "faster_pairs": sum(x > 0 for x in changes),
        "median_saved_ms": round(median(changes), 6),
    }
    if MIN_INTERVAL_PAIRS <= len(changes) <= MAX_INTERVAL_PAIRS:
        result["median_saved_ci95_ms"] = [round(x, 6) for x in median_interval(changes)]
    return result


def _gpu_matches(ideas: list[Row], trace: Row) -> list[Row]:
    """Report matching operations without claiming the same tensor or identical program."""
    rows = trace.get("cpu_stages") or []
    matches = []
    for item in ideas:
        ops = [op for op in item["operations"] if op.rstrip("_") not in _GENERIC]
        if not ops:
            continue
        for row in rows:
            if not isinstance(row, dict) or not row.get("name"):
                continue
            gpu_ops = row.get("gpu_operations")
            if not isinstance(gpu_ops, list) or not _positive(row.get("device_time_us")):
                continue
            if all(op in gpu_ops for op in ops):
                matches.append(
                    {
                        "kind": item["kind"],
                        "stage": row["name"],
                        "operations": ops,
                        "source_stage": item.get("measurements", {}).get("stage"),
                    }
                )
                break
    return matches


def _next_check(review: Row, trace: Row) -> str:
    if review["verdict"] == "slower":
        return "Keep the baseline. Retest one change at a time with the same inputs."
    if review["verdict"] == "inconclusive":
        events = review.get("cuda_events_per_call")
        caveat = (
            "Fewer CUDA events did not establish a lower mean latency. "
            if events and events["after"] < events["before"]
            else ""
        )
        return caveat + "Collect more alternating pairs on an idle GPU before choosing a variant."
    if actions := review.get("remaining"):
        return str(actions[0]["change"])
    return _follow_up(trace, review)


def _follow_up(trace: Row, review: Row) -> str:
    if (direction := _leading_copy(trace)) is not None:
        if direction == "htod":
            return (
                "The largest CUDA event is now an upload. Test staging the next batch while "
                "the GPU processes this one. Measure throughput and single-batch latency."
            )
        return (
            "Downloads still lead CUDA time. Check which results the CPU actually reads "
            "before changing the output format."
        )
    if any(
        row["before"]["copies_per_call"] > row["after"]["copies_per_call"]
        for row in review["copies"]
    ):
        return (
            "Repeat at the smallest and largest batch sizes. Check that buffering results "
            "does not delay the first response or change output order."
        )
    return "Repeat with representative inputs and compare tail latency before adopting the change."


def trial_error(trial: Row) -> str | None:
    """Reject invalid timings, including partial comparisons in saved reports."""
    if trial.get("error"):
        return str(trial["error"])
    pair = trial.get("comparison") or {}
    if trial.get("correct", True) is not True or pair.get("candidate_all_ok", True) is not True:
        return "Candidate output check failed."
    if (
        pair.get("baseline_all_ok", True) is not True
        or pair.get("stream_escape")
        or pair.get("contract_mismatch")
        or pair.get("verdict") not in ("faster", "slower", "inconclusive")
        or ("speedup" in pair and not _positive(pair["speedup"]))
    ):
        return str(pair.get("reason") or "The comparison failed its validity checks.")
    return None


def _review(baseline: Row, ideas: list[Row], trial: Row) -> Row | None:
    trace = trial.get("profile")
    if (
        trial.get("correct") is not True
        or not isinstance(trace, dict)
        or trial_error(trial) is not None
    ):
        return None
    pair = trial["comparison"]
    before, after = _copies(baseline), _copies(trace)
    changes = [
        {"direction": label, "before": before[key], "after": after[key]}
        for key, label in _DIRECTIONS.items()
        if key in before and key in after
    ]
    review = {
        "verdict": pair["verdict"],
        **_paired_samples(pair),
        "copies": changes,
        "gpu_matches": _gpu_matches(ideas, trace),
        "remaining": _checks(trace),
    }
    means = [(pair.get(key) or {}).get("mean_ms") for key in ("baseline", "candidate")]
    if all(map(_positive, means)):
        review["mean_ms"] = {"before": means[0], "after": means[1]}
    if all(
        _positive(profile.get(key))
        for profile in (baseline, trace)
        for key in ("cuda_events", "profiled_calls")
    ):
        review["cuda_events_per_call"] = {
            "before": baseline["cuda_events"] / baseline["profiled_calls"],
            "after": trace["cuda_events"] / trace["profiled_calls"],
        }
    review["next_check"] = _next_check(review, trace)
    return review


def model_review(report: Row) -> Row:
    """Preserve baseline evidence separately from observed changes in each trial."""
    trace = report["profile"]
    ideas = _checks(trace)
    reviews = {
        key: review
        for key in ("candidate", "compile")
        if isinstance(trial := report.get(key), dict)
        and (review := _review(trace, ideas, trial)) is not None
    }
    result: Row = {}
    if ideas:
        result["pipeline"] = ideas
    if reviews:
        result["trials"] = reviews
    elif ideas:
        result["recommendation"] = ideas[0]
    return result
