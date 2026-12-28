"""Check the measurements and exact output comparisons shown in serving reports."""

from __future__ import annotations

import math
import statistics
from typing import Any

from hotkernel.results import nonnegative
from hotkernel.serving.measurement import verdict

Record = dict[str, Any]


def _count(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _metrics(metrics: Record, total: int) -> bool:
    return bool(
        _count(metrics["total"])
        and metrics["total"] == total
        and _count(metrics["limit_hits"])
        and metrics["limit_hits"] <= total
        and nonnegative(metrics["tokens_per_second"])
        and nonnegative(metrics["requests_per_second"])
        and metrics["requests_per_second"] > 0
        and all(
            nonnegative(metrics[key]) and metrics[key] > 0
            for key in ("ttft_p50_ms", "ttft_p95_ms", "mean_ms", "p50_ms", "p95_ms")
        )
        and metrics["ttft_p50_ms"] <= metrics["ttft_p95_ms"]
        and metrics["p50_ms"] <= metrics["p95_ms"]
        and metrics["ttft_p95_ms"] <= metrics["p95_ms"]
    )


def _stable(quality: Record, data: Record) -> bool:
    if "stable_matches" not in quality and "stable_prompts" not in quality:
        return True
    count = quality["stable_matches"]
    limit = quality["stable_prompts"]
    return bool(
        _count(count)
        and _count(limit)
        and count <= limit == data["trials"][0]["quality"]["repeatable"]
        and count <= quality["repeatable"]
        and count * data["repeats"] <= quality["matches"]
        and limit - count <= quality["total"] - quality["matches"]
    )


def _measurements(trial: Record, data: Record) -> bool:
    requests, repeats = data["requests"], data["repeats"]
    total = requests * repeats
    metrics, quality = trial["metrics"], trial["quality"]
    return bool(
        _metrics(metrics, total)
        and isinstance(trial["rounds"], list)
        and len(trial["rounds"]) == repeats
        and all(_metrics(row, requests) for row in trial["rounds"])
        and math.isclose(
            metrics["requests_per_second"],
            statistics.harmonic_mean(row["requests_per_second"] for row in trial["rounds"]),
            rel_tol=1e-6,
        )
        and metrics["limit_hits"] == sum(row["limit_hits"] for row in trial["rounds"])
        and all(_count(quality[k]) for k in ("total", "matches", "prompts", "repeatable"))
        and quality["matches"] <= quality["total"] == total
        and quality["repeatable"] <= quality["prompts"] == requests
        and _stable(quality, data)
    )


def _trial(trial: Record, data: Record) -> bool:
    if not (
        trial["engine"] in {"vllm", "sglang"}
        and isinstance(trial["name"], str)
        and trial["name"].strip()
        and isinstance(trial["settings"], dict)
        and isinstance(trial["reason"], str)
    ):
        return False
    if trial["status"] == "failed":
        return bool(trial["reason"])
    if not (
        trial["status"] in {"baseline", "confirmed", "rejected"}
        and isinstance(trial["version"], str)
        and nonnegative(trial["speedup"])
        and _measurements(trial, data)
    ):
        return False
    quality = trial["quality"]
    if trial["status"] == "baseline":
        recheck = trial.get("recheck")
        return bool(
            trial["speedup"] == 1
            and quality["matches"] == quality["total"]
            and (
                "recheck" not in trial
                or (
                    isinstance(recheck, dict)
                    and (isinstance(recheck.get("error"), str) or _measurements(recheck, data))
                )
            )
        )
    if trial["status"] == "confirmed" and (
        quality["repeatable"] != data["requests"] or "recheck" not in data["trials"][0]
    ):
        return False
    checked = trial.copy()
    verdict(checked, data["trials"][0], data["min_speedup"])
    return bool(
        trial["status"] == checked["status"]
        and math.isclose(trial["speedup"], checked["speedup"], rel_tol=1e-6)
    )


def _valid(data: Record) -> bool:
    trials = data["trials"]
    if not (
        isinstance(trials, list)
        and trials
        and trials[0]["status"] == "baseline"
        and all(trial["status"] != "baseline" for trial in trials[1:])
        and len({trial["name"] for trial in trials}) == len(trials)
        and all(_count(data[k]) and data[k] > 0 for k in ("requests", "repeats", "concurrency"))
        and data["concurrency"] <= data["requests"]
        and data["repeats"] > 1
        and nonnegative(data["min_speedup"])
        and data["min_speedup"] > 1
        and all(isinstance(data[k], str) for k in ("model", "gpu", "workload_sha256"))
        and all(_trial(row, data) for row in trials)
    ):
        return False
    passed = [row for row in trials if row["status"] == "confirmed"]
    if not passed:
        return bool(data["status"] == "keep_baseline" and data.get("selected") is None)
    best = max(passed, key=lambda row: row["speedup"])
    return bool(data["status"] == "confirmed" and data["selected"] == best["name"])


def validate_serving(data: Record) -> None:
    """Reject incomplete trials and recommendations contradicted by their measurements."""
    msg = "Incomplete or inconsistent optimize_serving result."
    try:
        if _valid(data):
            return
    except (TypeError, ValueError, KeyError, IndexError, ArithmeticError) as exc:
        raise ValueError(msg) from exc
    raise ValueError(msg)
