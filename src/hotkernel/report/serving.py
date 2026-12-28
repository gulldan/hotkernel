"""Check the measurements and exact output comparisons shown in serving reports."""

from __future__ import annotations

import math
import re
import statistics
from typing import Any

from hotkernel.results import nonnegative
from hotkernel.serving.measurement import verdict

Record = dict[str, Any]


def _count(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _stream(metrics: Record, inputs: int) -> bool:
    hits = metrics["cached_tokens"]
    gap = metrics["gap_p99_ms"]
    covered = metrics["measured_gaps"]
    intervals = metrics["intervals"]
    return bool(
        nonnegative(metrics["wall_s"])
        and math.isclose(metrics["wall_s"] * metrics["requests_per_second"], metrics["total"])
        and _count(metrics["input_tokens"])
        and metrics["input_tokens"] == inputs
        and (hits is None or (_count(hits) and hits <= inputs))
        and nonnegative(metrics["first_share"])
        and 0 < metrics["first_share"] <= 1
        and _count(covered)
        and _count(intervals)
        and covered <= intervals
        and (nonnegative(gap) if covered == intervals and intervals else gap is None)
    )


def _cache_totals(trial: Record, data: Record) -> bool:
    metrics = trial["metrics"]
    rounds = trial["rounds"]
    per_pass = data["prefix"]["input_tokens"]
    if not _stream(metrics, per_pass * data["repeats"]) or not all(
        _stream(r, per_pass) for r in rounds
    ):
        return False
    counts = [r["cached_tokens"] for r in rounds]
    duration = math.fsum(r["mean_ms"] for r in rounds)
    first = math.fsum(r["mean_ms"] * r["first_share"] for r in rounds)
    useful = math.fsum(r["wall_s"] * r["tokens_per_second"] for r in rounds)
    return bool(
        math.isclose(metrics["mean_ms"] * len(rounds), duration)
        and math.isclose(metrics["first_share"] * duration, first)
        and math.isclose(metrics["wall_s"] * metrics["tokens_per_second"], useful)
        and metrics["cached_tokens"] == (None if None in counts else sum(counts))
        and all(metrics[k] == sum(r[k] for r in rounds) for k in ("intervals", "measured_gaps"))
    )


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
    if "output_sha256" in quality:
        hashes = quality["output_sha256"]
        if not (
            isinstance(hashes, list)
            and len(hashes) == data["repeats"]
            and all(re.fullmatch(r"[0-9a-f]{64}", h) for h in hashes)
            and (len(set(hashes)) == 1) == (quality["repeatable"] == data["requests"])
            and (hashes == data["trials"][0]["quality"]["output_sha256"])
            == (quality["matches"] == quality["total"])
        ):
            return False
    if "stable_matches" not in quality and "stable_prompts" not in quality:
        return "prefix" not in data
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
        and ("prefix" not in data or _cache_totals(trial, data))
    )


def _trial(trial: Record, data: Record) -> bool:
    observed = data.get("experiment") == "analysis"
    if not (
        isinstance(trial["engine"], str)
        and trial["engine"]
        and (observed or trial["engine"] in {"vllm", "sglang"})
        and isinstance(trial["name"], str)
        and trial["name"].strip()
        and isinstance(trial["settings"], dict)
        and isinstance(trial["reason"], str)
    ):
        return False
    if trial["status"] == "failed":
        return bool(not observed and trial["reason"])
    if not (
        trial["status"] in {"baseline", "confirmed", "rejected", "observed"}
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
    if observed:
        base = data["trials"][0]["metrics"]["requests_per_second"]
        speedup = trial["metrics"]["requests_per_second"] / base
        return bool(trial["status"] == "observed" and math.isclose(trial["speedup"], speedup))
    return _decision(trial, data)


def _decision(trial: Record, data: Record) -> bool:
    if trial["status"] == "confirmed" and (
        trial["quality"]["repeatable"] != data["requests"] or "recheck" not in data["trials"][0]
    ):
        return False
    checked = trial.copy()
    verdict(checked, data["trials"][0], data["min_speedup"])
    return bool(
        trial["status"] == checked["status"]
        and ("prefix" not in data or trial["reason"] == checked["reason"])
        and math.isclose(trial["speedup"], checked["speedup"], rel_tol=1e-6)
    )


def _budget(data: Record) -> bool:
    budget = data["prefix"]
    blocks = budget["blocks"]
    total = budget["input_tokens"]
    if not (
        _count(total)
        and total >= data["requests"]
        and _count(budget["scopes"])
        and 1 <= budget["scopes"] <= data["requests"]
        and isinstance(blocks, list)
        and blocks
        and blocks[0]["size"] == 1
        and _count(budget["max_shared_tokens"])
        and 0 <= budget["max_shared_tokens"] <= blocks[0]["tokens"] < total
    ):
        return False
    last = 0
    for block in blocks:
        size, tokens = block["size"], block["tokens"]
        if not (
            _count(size)
            and size > last
            and _count(tokens)
            and tokens
            <= min(
                blocks[0]["tokens"],
                (data["requests"] - budget["scopes"]) * budget["max_shared_tokens"],
            )
            and tokens % size == 0
            and (tokens > 0) == (size <= budget["max_shared_tokens"])
        ):
            return False
        last = size
    return True


def _valid(data: Record) -> bool:
    trials = data["trials"]
    observed = data.get("experiment") == "analysis"
    if not (
        _count(data["requests"])
        and data["requests"] > 0
        and isinstance(data["workload_sha256"], str)
    ):
        return False
    if (observed or "prefix" in data) and not (
        _budget(data) and re.fullmatch(r"[0-9a-f]{64}", data["workload_sha256"])
    ):
        return False
    if observed:
        return bool(
            data["status"] == "observed"
            and data["selected"] is None
            and (trials == [] or _set_valid(data, observed=True))
        )
    if not _set_valid(data, observed=False):
        return False
    passed = [row for row in trials if row["status"] == "confirmed"]
    if not passed:
        return bool(data["status"] == "keep_baseline" and data.get("selected") is None)
    best = max(passed, key=lambda row: row["speedup"])
    return bool(data["status"] == "confirmed" and data["selected"] == best["name"])


def _categories(trials: list[Record], repeats: int) -> bool:
    reference = trials[0].get("categories")
    if reference is None:
        return not any("categories" in t for t in trials)
    if not isinstance(reference, list) or not reference:
        return False
    labels = [r["label"] for r in reference]
    if not all(isinstance(k, str) and k.strip() for k in labels) or len(set(labels)) != len(labels):
        return False
    fields = ("matches", "total", "prompts", "repeatable", "stable_matches", "stable_prompts")
    for trial in trials:
        groups = trial["categories"]
        for group, base in zip(groups, reference, strict=True):
            if not (
                group["label"] == base["label"]
                and all(_count(group[k]) for k in fields)
                and 0 < group["prompts"] == base["prompts"]
                and group["matches"] <= group["total"] == group["prompts"] * repeats
                and group["stable_matches"] <= group["repeatable"] <= group["prompts"]
                and group["stable_matches"] <= group["stable_prompts"] == base["repeatable"]
                and group["stable_matches"] * repeats <= group["matches"]
                and group["stable_prompts"] - group["stable_matches"]
                <= group["total"] - group["matches"]
            ):
                return False
        if any(sum(g[k] for g in groups) != trial["quality"][k] for k in fields):
            return False
    return True


def _set_valid(data: Record, *, observed: bool) -> bool:
    trials = data["trials"]
    if "prefix" in data and not (
        _count(data["seed"])
        and all(
            isinstance(data[k], str) and data[k].strip() for k in ("precision", "replay", "order")
        )
        and (observed or data["experiment"] in {"control", "tune", "prefix"})
    ):
        return False
    return bool(
        isinstance(trials, list)
        and trials
        and trials[0]["status"] == "baseline"
        and all(trial["status"] != "baseline" for trial in trials[1:])
        and len({trial["name"] for trial in trials}) == len(trials)
        and all(_count(data[k]) and data[k] > 0 for k in ("requests", "repeats", "concurrency"))
        and data["concurrency"] <= data["requests"]
        and data["repeats"] > 1
        and (observed or (nonnegative(data["min_speedup"]) and data["min_speedup"] > 1))
        and all(isinstance(data[k], str) for k in ("model", "gpu", "workload_sha256"))
        and all(_trial(row, data) for row in trials)
        and _categories(trials, data["repeats"])
    )


def validate_serving(data: Record) -> None:
    """Reject incomplete trials and recommendations contradicted by their measurements."""
    msg = "Incomplete or inconsistent optimize_serving result."
    try:
        if _valid(data):
            return
    except (TypeError, ValueError, KeyError, IndexError, ArithmeticError, AttributeError) as exc:
        raise ValueError(msg) from exc
    raise ValueError(msg)
