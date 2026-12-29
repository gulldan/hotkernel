"""Check the measurements and exact output comparisons shown in serving reports."""

from __future__ import annotations

import math
import re
import statistics
from typing import Any

from hotkernel.results import nonnegative
from hotkernel.serving.architecture import validate_architecture
from hotkernel.serving.latency import validate_limits
from hotkernel.serving.measurement import best_confirmed, valid_projections, verdict
from hotkernel.serving.plan import EXPERIMENTS, GPU_EXPERIMENTS
from hotkernel.serving.profile import valid_profile

Record = dict[str, Any]
_MS_PER_SECOND = 1000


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


def _latency(metrics: Record, total: int) -> bool:
    return bool(
        _count(metrics["total"])
        and metrics["total"] == total
        and _count(metrics["limit_hits"])
        and metrics["limit_hits"] <= total
        and all(
            nonnegative(metrics[key]) and metrics[key] > 0
            for key in ("ttft_p50_ms", "ttft_p95_ms", "mean_ms", "p50_ms", "p95_ms")
        )
        and metrics["ttft_p50_ms"] <= metrics["ttft_p95_ms"]
        and metrics["p50_ms"] <= metrics["p95_ms"]
        and metrics["ttft_p95_ms"] <= metrics["p95_ms"]
    )


def _metrics(metrics: Record, total: int) -> bool:
    return bool(
        _latency(metrics, total)
        and nonnegative(metrics["tokens_per_second"])
        and nonnegative(metrics["requests_per_second"])
        and metrics["requests_per_second"] > 0
    )


def _divergence(quality: Record, data: Record) -> bool:
    if "divergence" not in quality:
        return True
    changed = quality["total"] - quality["matches"]
    first = quality["divergence"]["at_first_token"]
    position = quality["divergence"]["median_position"]
    limit = data["context"]["max_requested"] - data["context"]["input_min"]
    if not (changed > 0 and _count(first) and first <= changed and nonnegative(position)):
        return False
    if 2 * first > changed:
        return bool(position == 1)
    if 2 * first == changed:
        return bool(1 < position <= (limit + 1) / 2 and float(2 * position).is_integer())
    minimum = 2
    return bool(
        minimum <= position <= limit and float(position * (1 if changed % 2 else 2)).is_integer()
    )


def _stable(quality: Record, data: Record) -> bool:
    if data.get("experiment") in GPU_EXPERIMENTS and "output_sha256" not in quality:
        return False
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


def _long_prompts(trial: Record, data: Record) -> bool:
    base = data["trials"][0]
    if "long_prompts" not in base:
        return "long_prompts" not in trial
    tail = trial["long_prompts"]
    context = data["context"]
    values = tail["ttft_p95_by_pass_ms"]
    return bool(
        _count(tail["input_min"])
        and context["input_p50"] < tail["input_min"] == math.ceil(context["input_p95"])
        and _count(tail["prompts"])
        and 1 < tail["prompts"] == base["long_prompts"]["prompts"] <= data["requests"] // 2
        and isinstance(values, list)
        and len(values) == data["repeats"]
        and all(
            nonnegative(v) and 0 < v <= run["wall_s"] * _MS_PER_SECOND
            for v, run in zip(values, trial["rounds"], strict=True)
        )
    )


def _measurements(trial: Record, data: Record) -> bool:
    requests, repeats = data["requests"], data["repeats"]
    total = requests * repeats
    metrics, quality = trial["metrics"], trial["quality"]
    return bool(
        _metrics(metrics, total)
        and _long_prompts(trial, data)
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
        and _divergence(quality, data)
        and validate_limits(trial, data)
        and _token_totals(trial, data)
        and ("prefix" not in data or _cache_totals(trial, data))
    )


def _repeat(result: object, data: Record) -> bool:
    if not isinstance(result, dict):
        return False
    if "error" in result:
        return isinstance(result["error"], str)
    return _measurements(result, data)


def _trial(trial: Record, data: Record) -> bool:
    observed = data.get("experiment") == "analysis"
    runtime = trial.get("runtime", {})
    if not (
        isinstance(runtime, dict)
        and ("projections" not in runtime or valid_projections(runtime["projections"]))
        and isinstance(trial["engine"], str)
        and trial["engine"]
        and (observed or trial["engine"] in {"vllm", "sglang"})
        and isinstance(trial["name"], str)
        and trial["name"].strip()
        and isinstance(trial["settings"], dict)
        and isinstance(trial["reason"], str)
        and (
            "verification" not in trial
            or (
                data.get("experiment") in GPU_EXPERIMENTS
                and trial["status"] in {"confirmed", "rejected"}
                and "recheck" in data["trials"][0]
                and _repeat(trial["verification"], data)
            )
        )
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
        return bool(
            trial["speedup"] == 1
            and quality["matches"] == quality["total"]
            and ("recheck" not in trial or _repeat(trial["recheck"], data))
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
    verdict(
        checked,
        data["trials"][0],
        data["min_speedup"],
        require_faster_ttft=data.get("require_faster_ttft", False),
    )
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


def _context(data: Record) -> bool:
    if "context" not in data:
        return True
    c = data["context"]
    return bool(
        all(_count(c[k]) for k in ("input_min", "input_max", "max_requested"))
        and nonnegative(c["input_p50"])
        and nonnegative(c["input_p95"])
        and 0 < c["input_min"] <= c["input_p50"] <= c["input_p95"] <= c["input_max"]
        and c["input_min"] * data["requests"]
        <= data["prefix"]["input_tokens"]
        <= c["input_max"] * data["requests"]
        and c["input_max"] < c["max_requested"]
        and (
            "configured" not in c
            or (_count(c["configured"]) and c["max_requested"] <= c["configured"])
        )
    )


def _lengths(metrics: Record, context: Record) -> bool:
    return bool(
        _count(metrics["output_tokens"])
        and _count(metrics.get("empty_outputs", 0))
        and metrics.get("empty_outputs", 0) + metrics["limit_hits"] <= metrics["total"]
        and nonnegative(metrics["output_p50"])
        and metrics["output_p50"] <= metrics["output_tokens"]
        and _count(metrics["max_used"])
        and context["input_max"] < metrics["max_used"] <= context["max_requested"]
    )


def _empty_totals(metrics: Record, rows: list[Record]) -> bool:
    if "empty_outputs" not in metrics:
        return all("empty_outputs" not in row for row in rows)
    return bool(metrics["empty_outputs"] == sum(row["empty_outputs"] for row in rows))


def _token_totals(trial: Record, data: Record) -> bool:
    if "context" not in data:
        return True
    m = trial["metrics"]
    rounds = trial["rounds"]
    return bool(
        all(
            _lengths(r, data["context"])
            and math.isclose(r["output_tokens"], r["tokens_per_second"] * r["wall_s"])
            for r in [m, *rounds]
        )
        and m["max_used"] == max(r["max_used"] for r in rounds)
        and m["output_tokens"] == sum(r["output_tokens"] for r in rounds)
        and _empty_totals(m, rounds)
    )


def _valid(data: Record) -> bool:
    trials = data["trials"]
    observed = data.get("experiment") == "analysis"
    if not (
        _context(data)
        and _count(data["requests"])
        and data["requests"] > 0
        and isinstance(data["workload_sha256"], str)
        and isinstance(data.get("require_faster_ttft", False), bool)
        and (not observed or "require_faster_ttft" not in data)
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
            and (("latency_limits" not in data and trials == []) or _set_valid(data, observed=True))
        )
    if not _set_valid(data, observed=False):
        return False
    best = best_confirmed(trials)
    if best is None:
        return bool(data["status"] == "keep_baseline" and data.get("selected") is None)
    return bool(data["status"] == "confirmed" and data["selected"] == best["name"])


def _group_totals(trial: Record, reference: list[Record], context: Record) -> bool:
    groups = trial["categories"]
    m = trial["metrics"]
    return bool(
        all(
            _latency(g, g["total"])
            and _count(g["input_tokens"])
            and _count(g["input_max"])
            and nonnegative(g["input_p50"])
            and context["input_min"] <= g["input_p50"] <= g["input_max"]
            and _lengths(g, context | {"input_max": g["input_max"]})
            and all(g[k] == base[k] for k in ("input_tokens", "input_max", "input_p50"))
            for g, base in zip(groups, reference, strict=True)
        )
        and all(
            sum(g[k] for g in groups) == m[k]
            for k in ("input_tokens", "output_tokens", "limit_hits")
        )
        and _empty_totals(m, groups)
        and max(g["max_used"] for g in groups) == m["max_used"]
        and max(g["input_max"] for g in groups) == context["input_max"]
    )


def _categories(data: Record) -> bool:
    repeats = data["repeats"]
    trials = [t for t in data["trials"] if t["status"] != "failed"]
    reference = trials[0].get("categories")
    if reference is None:
        return not any("categories" in t for t in trials)
    labels = [r["label"] for r in reference]
    if not (
        isinstance(reference, list)
        and labels
        and len(set(labels)) == len(labels)
        and all(isinstance(k, str) and k.strip() and k.isprintable() for k in labels)
    ):
        return False
    fields = ("matches", "total", "prompts", "repeatable", "stable_matches", "stable_prompts")
    for trial in trials:
        if "context" in data and not _group_totals(trial, reference, data["context"]):
            return False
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
        and (observed or data["experiment"] in EXPERIMENTS)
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
        and _profiles(data)
        and _categories(data)
    )


def _profiles(data: Record) -> bool:
    engines = set()
    for trial in data["trials"]:
        if data.get("experiment") != "nsight" or trial["status"] == "failed":
            if "nsight" in trial:
                return False
            continue
        required = trial["engine"] not in engines or trial["name"] == data.get("selected")
        if required != ("nsight" in trial) or (required and not valid_profile(trial)):
            return False
        engines.add(trial["engine"])
    return True


def _architecture(data: Record) -> bool:
    if data.get("experiment") not in GPU_EXPERIMENTS:
        return "architecture" not in data
    if (
        not isinstance(data.get("architecture"), dict)
        or "prefix" not in data
        or "context" not in data
    ):
        return False
    validate_architecture(data)
    return True


def validate_serving(data: Record) -> None:
    """Reject incomplete trials and recommendations contradicted by their measurements."""
    msg = "Incomplete or inconsistent optimize_serving result."
    try:
        if _valid(data) and _architecture(data):
            return
    except (TypeError, ValueError, KeyError, IndexError, ArithmeticError, AttributeError) as exc:
        raise ValueError(msg) from exc
    raise ValueError(msg)
