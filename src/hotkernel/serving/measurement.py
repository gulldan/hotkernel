"""Compute load-level rates and compare complete responses, including terminal tokens."""

from __future__ import annotations

import math
import statistics
from typing import TYPE_CHECKING, Any

from hotkernel.results import nonnegative

if TYPE_CHECKING:
    from hotkernel.serving.plan import Search, Workload

Result = dict[str, Any]
Tokens = dict[str, list[int]]
_MS = 1000
_MAX_ID = 2**31 - 1


def _positive(number: object) -> bool:
    return nonnegative(number) and bool(number)


def _check_response(row: Result, limit: int, eos: int, wall: float) -> None:
    ids = row["ids"]
    if (
        not isinstance(ids, list)
        or not 1 <= len(ids) <= limit
        or not all(type(i) is int and 0 <= i <= _MAX_ID for i in ids)
        or eos in ids[:-1]
        or (ids[-1] != eos and len(ids) < limit)
    ):
        msg = "Malformed or incomplete response, including unexpected EOS."
        raise ValueError(msg)
    first, elapsed = row["first"], row["elapsed"]
    if not _positive(first) or not _positive(elapsed) or not first <= elapsed <= wall * _MS:
        msg = "First-token and response times must fit in the measured window."
        raise ValueError(msg)


def _check_run(run: Result, workload: Workload, concurrency: int) -> Tokens:
    wall, samples = run["wall"], run["samples"]
    if not _positive(wall) or not isinstance(samples, list) or len(samples) != len(workload.limits):
        msg = "Expected positive wall time and one answer for every query."
        raise ValueError(msg)
    answers: Tokens = {}
    for row in samples:
        rid = row["id"]
        if rid not in workload.limits or rid in answers:
            msg = "Unknown or duplicate response ID."
            raise ValueError(msg)
        _check_response(row, workload.limits[rid], workload.eos, wall)
        answers[rid] = row["ids"]
    if math.fsum(s["elapsed"] for s in samples) > wall * _MS * concurrency + 1e-6:
        msg = "Response times exceed the available worker time."
        raise ValueError(msg)
    return answers


def _p95(values: list[float]) -> float:
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=20, method="inclusive")[-1]


def _metrics(runs: list[Result], eos: int) -> Result:
    rows = [s for r in runs for s in r["samples"]]
    wall = math.fsum(r["wall"] for r in runs)
    first = [r["first"] for r in rows]
    times = [r["elapsed"] for r in rows]
    stops = sum(r["ids"][-1] == eos for r in rows)
    useful = sum(len(r["ids"]) for r in rows) - stops
    return {
        "requests_per_second": len(rows) / wall,
        "tokens_per_second": useful / wall,
        "ttft_p50_ms": statistics.median(first),
        "ttft_p95_ms": _p95(first),
        "p50_ms": statistics.median(times),
        "p95_ms": _p95(times),
        "mean_ms": statistics.mean(times),
        "limit_hits": len(rows) - stops,
        "total": len(rows),
        "wall_s": wall,
    }


def measure(
    raw: Result, workload: Workload, search: Search, reference: list[Tokens] | None
) -> tuple[Result, list[Tokens]]:
    """Match by request ID within each round, independent of the completion order."""
    runs = raw["runs"]
    if not isinstance(runs, list) or len(runs) != search.repeats:
        msg = "Worker did not complete every repeat."
        raise ValueError(msg)
    responses = [_check_run(r, workload, search.concurrency) for r in runs]
    matches = sum(
        trial[k] == baseline[k]
        for trial, baseline in zip(responses, reference or responses, strict=True)
        for k in workload.limits
    )
    repeatable = sum(all(r[k] == responses[0][k] for r in responses[1:]) for k in workload.limits)
    target = reference or responses
    stable = [k for k in workload.limits if all(r[k] == target[0][k] for r in target[1:])]
    unchanged = sum(all(r[k] == target[0][k] for r in responses) for k in stable)
    return {
        "metrics": _metrics(runs, workload.eos),
        "rounds": [_metrics([r], workload.eos) for r in runs],
        "quality": {
            "matches": matches,
            "total": len(workload.limits) * len(runs),
            "repeatable": repeatable,
            "stable_matches": unchanged,
            "stable_prompts": len(stable),
            "prompts": len(workload.limits),
        },
    }, responses


def _faster(candidate: Result, baseline: Result, minimum: float) -> bool:
    return all(
        after["requests_per_second"] >= minimum * before["requests_per_second"]
        for after, before in zip(candidate["rounds"], baseline["rounds"], strict=True)
    )


def _recheck(candidate: Result, replay: Result, minimum: float) -> str | None:
    if "error" in replay:
        return "Baseline recheck failed"
    q = replay["quality"]
    if q["matches"] != q["total"] or q["repeatable"] != q["prompts"]:
        return "Baseline outputs changed on recheck"
    if not _faster(candidate, replay, minimum):
        return "Below target against the repeated baseline"
    if candidate["metrics"]["p95_ms"] > replay["metrics"]["p95_ms"]:
        return "P95 latency exceeded the repeated baseline"
    return None


def verdict(candidate: Result, baseline: Result, minimum: float) -> None:
    """Check that throughput gains meet response and tail-latency requirements."""
    base, metrics = baseline["metrics"], candidate["metrics"]
    candidate["speedup"] = metrics["requests_per_second"] / base["requests_per_second"]
    gate = []
    observed = baseline["quality"]
    quality = candidate["quality"]
    if observed["repeatable"] != observed["prompts"]:
        gate.append("Baseline outputs varied between runs")
    if quality["matches"] != quality["total"]:
        gate.append(f"{quality['total'] - quality['matches']} responses differed")
    if not _faster(candidate, baseline, minimum):
        gate.append(f"Below {minimum:g}\N{MULTIPLICATION SIGN} in at least one pass")
    if metrics["p95_ms"] > base["p95_ms"]:
        gate.append("P95 latency increased")
    if not gate and "recheck" in baseline:
        issue = _recheck(candidate, baseline["recheck"], minimum)
        if issue is not None:
            gate.append(issue)
    candidate["status"] = "rejected" if gate else "confirmed"
    candidate["reason"] = ". ".join(gate) if gate else "Exact responses and faster in every pass"
