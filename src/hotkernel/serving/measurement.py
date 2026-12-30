"""Compute load-level rates and compare complete responses, including terminal tokens."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from typing import TYPE_CHECKING, Any

from hotkernel.results import nonnegative
from hotkernel.serving.latency import below_goodput_passes, measure_limits

if TYPE_CHECKING:
    from collections.abc import Collection

    from hotkernel.serving.latency import Limits
    from hotkernel.serving.plan import Workload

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


def _check_stream(row: Result, length: int) -> None:
    cached = row.get("cached_tokens")
    if cached is not None and (type(cached) is not int or not 0 <= cached <= length):
        msg = "Cached tokens must be an integer within the prompt length or null."
        raise ValueError(msg)
    gaps = row.get("gaps_ms")
    if gaps is not None and (
        not isinstance(gaps, list)
        or len(gaps) != len(row["ids"]) - 1
        or not all(map(nonnegative, gaps))
        or math.fsum(gaps) > row["elapsed"] - row["first"] + 1e-6
    ):
        msg = "Expected one measured gap per subsequent token, or null for chunked streams."
        raise ValueError(msg)


def _check_run(run: Result, workload: Workload, concurrency: int) -> Tokens:
    wall, samples = run["wall"], run["samples"]
    if not _positive(wall) or not isinstance(samples, list) or len(samples) != len(workload.limits):
        msg = "Expected positive wall time and one answer for every query."
        raise ValueError(msg)
    if "peak" in run and (
        type(run["peak"]) is not int or run["peak"] != min(concurrency, len(samples))
    ):
        msg = "Measured client concurrency did not reach the requested load."
        raise ValueError(msg)
    answers: Tokens = {}
    for row in samples:
        rid = row["id"]
        if rid not in workload.limits or rid in answers:
            msg = "Unknown or duplicate response ID."
            raise ValueError(msg)
        _check_response(row, workload.limits[rid], workload.eos, wall)
        _check_stream(row, workload.lengths[rid])
        answers[rid] = row["ids"]
    if math.fsum(s["elapsed"] for s in samples) > wall * _MS * concurrency + 1e-6:
        msg = "Response times exceed the available worker time."
        raise ValueError(msg)
    return answers


def _p95(values: list[float]) -> float:
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=20, method="inclusive")[-1]


def _stream_metrics(rows: list[Result], workload: Workload) -> Result:
    total = sum(workload.lengths[row["id"]] for row in rows)
    cached = [row["cached_tokens"] for row in rows if row.get("cached_tokens") is not None]
    gaps = [gap for row in rows for gap in row.get("gaps_ms") or ()]
    intervals = sum(len(row["ids"]) - 1 for row in rows)
    # An aggregate millisecond average cannot recover the tail of coalesced chunks.
    p99 = None
    if len(gaps) == intervals and intervals:
        p99 = (
            statistics.quantiles(gaps, n=100, method="inclusive")[-1] if len(gaps) > 1 else gaps[0]
        )
    return {
        "input_tokens": total,
        "cached_tokens": sum(cached) if len(cached) == len(rows) else None,
        "first_share": math.fsum(row["first"] for row in rows)
        / math.fsum(row["elapsed"] for row in rows),
        "gap_p99_ms": p99,
        "intervals": intervals,
        "measured_gaps": len(gaps),
    }


def _latency(rows: list[Result], workload: Workload, limits: Limits | None) -> Result:
    first = [r["first"] for r in rows]
    times = [r["elapsed"] for r in rows]
    outputs = [len(r["ids"]) - (r["ids"][-1] == workload.eos) for r in rows]
    return {
        **(measure_limits(rows, limits) if limits is not None else {}),
        "ttft_p50_ms": statistics.median(first),
        "ttft_p95_ms": _p95(first),
        "p50_ms": statistics.median(times),
        "p95_ms": _p95(times),
        "mean_ms": statistics.mean(times),
        "limit_hits": sum(r["ids"][-1] != workload.eos for r in rows),
        "total": len(rows),
        "output_p50": statistics.median(outputs),
        "output_tokens": sum(outputs),
        "empty_outputs": outputs.count(0),
        "max_used": max(workload.lengths[r["id"]] + len(r["ids"]) for r in rows),
    }


def _metrics(runs: list[Result], workload: Workload, limits: Limits | None) -> Result:
    rows = [s for r in runs for s in r["samples"]]
    wall = math.fsum(r["wall"] for r in runs)
    latency = _latency(rows, workload, limits)
    return {
        **({"goodput_rps": latency["on_time"] / wall} if limits is not None else {}),
        "requests_per_second": len(rows) / wall,
        "tokens_per_second": latency["output_tokens"] / wall,
        "wall_s": wall,
        **latency,
        **_stream_metrics(rows, workload),
    }


def phase_metrics(metrics: Result) -> Result:
    """Split mean client latency using the share of time summed across all responses.

    Time to first token includes queueing and prompt processing. The remaining time
    includes stream completion even when the engine coalesces token updates.
    """
    first = metrics["first_share"]
    mean = metrics["mean_ms"]
    return {
        "requests": metrics["total"],
        "ttft_mean_ms": mean * first,
        "first_share": first,
        "decode_mean_ms": mean * (1 - first),
        "decode_share": 1 - first,
        "intervals": metrics["intervals"],
        "measured_gaps": metrics["measured_gaps"],
    }


def _categories(
    runs: list[Result],
    workload: Workload,
    answers: list[Tokens],
    reference: list[Tokens],
    limits: Limits | None,
) -> list[Result]:
    indexed = [{r["id"]: r for r in run["samples"]} for run in runs]
    groups = []
    for label, ids in workload.groups.items():
        rows = [samples[k] for samples in indexed for k in ids]
        lengths = [workload.lengths[k] for k in ids]
        groups.append(
            {
                "label": label,
                "input_p50": statistics.median(lengths),
                "input_max": max(lengths),
                "input_tokens": sum(lengths) * len(runs),
                **_latency(rows, workload, limits),
                **agreement(ids, answers, reference),
            }
        )
    return groups


def _fingerprint(responses: Tokens) -> str:
    canonical = json.dumps(responses, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()


def agreement(ids: Collection[str], responses: list[Tokens], reference: list[Tokens]) -> Result:
    """Compare corresponding passes and count prompts stable within a configuration."""
    matches = sum(
        trial[k] == baseline[k]
        for trial, baseline in zip(responses, reference, strict=True)
        for k in ids
    )
    repeatable = sum(all(r[k] == responses[0][k] for r in responses[1:]) for k in ids)
    stable = [k for k in ids if all(r[k] == reference[0][k] for r in reference[1:])]
    unchanged = sum(all(r[k] == reference[0][k] for r in responses) for k in stable)
    return {
        "matches": matches,
        "total": len(ids) * len(responses),
        "repeatable": repeatable,
        "stable_matches": unchanged,
        "stable_prompts": len(stable),
        "prompts": len(ids),
    }


def _divergence(responses: list[Tokens], reference: list[Tokens]) -> Result:
    """Locate the first difference in each changed sequence without saving token IDs."""
    positions = []
    for current, base in zip(responses, reference, strict=True):
        for key, tokens in current.items():
            expected = base[key]
            if tokens == expected:
                continue
            pairs = enumerate(zip(tokens, expected, strict=False), 1)
            positions.append(
                next((i for i, (x, y) in pairs if x != y), min(len(tokens), len(expected)) + 1)
            )
    if not positions:
        return {}
    return {
        "divergence": {
            "at_first_token": positions.count(1),
            "median_position": statistics.median(positions),
        }
    }


def _long_prompts(runs: list[Result], workload: Workload) -> Result | None:
    """Track a fixed set of request IDs even when their completion order changes."""
    context = workload.context_stats()
    minimum = math.ceil(context["input_p95"])
    if minimum <= context["input_p50"]:
        return None
    ids = {key for key, length in workload.lengths.items() if length >= minimum}
    if len(ids) <= 1:
        return None
    return {
        "input_min": minimum,
        "prompts": len(ids),
        "ttft_p95_by_pass_ms": [
            _p95([s["first"] for s in run["samples"] if s["id"] in ids]) for run in runs
        ],
    }


def measure(  # noqa: PLR0913 -- explicit replay contract and optional client limits
    raw: Result,
    workload: Workload,
    reference: list[Tokens] | None,
    *,
    repeats: int,
    concurrency: int,
    limits: Limits | None = None,
) -> tuple[Result, list[Tokens]]:
    """Match by request ID within each round, independent of the completion order."""
    runs = raw["runs"]
    if not isinstance(runs, list) or len(runs) != repeats:
        msg = "Worker did not complete every repeat."
        raise ValueError(msg)
    responses = [_check_run(r, workload, concurrency) for r in runs]
    stats: Result = {
        "metrics": _metrics(runs, workload, limits),
        "rounds": [_metrics([r], workload, limits) for r in runs],
        "quality": {
            **agreement(workload.limits, responses, reference or responses),
            **(_divergence(responses, reference) if reference is not None else {}),
            "output_sha256": [_fingerprint(r) for r in responses],
        },
    }
    if workload.groups:
        stats["categories"] = _categories(runs, workload, responses, reference or responses, limits)
    if (tail := _long_prompts(runs, workload)) is not None:
        stats["long_prompts"] = tail
    return stats, responses


def valid_projections(counts: object, *, prefill: bool = False) -> bool:
    """Require evidence of the requested projection path and bound its layout count."""
    if not isinstance(counts, dict):
        return False
    layers, shapes = counts.get("eligible_layers"), counts.get("launched_shapes")
    if not (type(layers) is int and type(shapes) is int and 0 < shapes <= layers):
        return False
    if prefill or "prefill_shapes" in counts:
        larger = counts.get("prefill_shapes")
        return type(larger) is int and 0 < larger <= shapes
    return True


def below_target_passes(candidate: Result, baseline: Result, minimum: float) -> list[int]:
    """Return one-based indices for the paired passes that miss the throughput target."""
    pairs = zip(candidate["rounds"], baseline["rounds"], strict=True)
    return [
        index
        for index, (after, before) in enumerate(pairs, 1)
        if after["requests_per_second"] < minimum * before["requests_per_second"]
    ]


def _long_wait_increased(candidate: Result, control: Result) -> bool:
    """Compare the median first-token p95 for the fixed set of long prompts."""
    queue = candidate["settings"].get("additional_config", {}).get("hotkernel_queue_policy")
    if queue != "tiered" or "long_prompts" not in control:
        return False
    key = "ttft_p95_by_pass_ms"
    before = control["long_prompts"][key]
    after = candidate["long_prompts"][key]
    return bool(statistics.median(after) > statistics.median(before))


def _recheck(
    candidate: Result, replay: Result, minimum: float, *, require_faster_ttft: bool
) -> dict[str, str]:
    if "error" in replay:
        return {"recheck_failed": "Baseline recheck failed"}
    q = replay["quality"]
    if q["matches"] != q["total"] or q["repeatable"] != q["prompts"]:
        return {"recheck_changed": "Baseline outputs changed on recheck"}
    if below_target_passes(candidate, replay, minimum):
        return {"recheck_throughput": "Below target against the repeated baseline"}
    if below_goodput_passes(candidate, replay, minimum):
        return {"recheck_goodput": "On-time request rate missed the repeated baseline target"}
    checks = {}
    if candidate["metrics"]["p95_ms"] > replay["metrics"]["p95_ms"]:
        checks["recheck_latency"] = "P95 latency exceeded the repeated baseline"
    if (
        require_faster_ttft
        and candidate["metrics"]["ttft_p95_ms"] >= replay["metrics"]["ttft_p95_ms"]
    ):
        checks["recheck_ttft"] = "First-token p95 did not beat the repeated baseline"
    if require_faster_ttft and _long_wait_increased(candidate, replay):
        checks["long_ttft"] = (
            "Long-prompt wait for the first token exceeded the repeated baseline "
            "(median of per-pass p95 values)"
        )
    return checks


def _pass_checks(
    candidate: Result, baseline: Result, minimum: float, *, require_faster_ttft: bool
) -> dict[str, str]:
    """Use the same criteria and failure codes for ranking, summaries and reports."""
    checks = {}
    observed = baseline["quality"]
    quality = candidate["quality"]
    if observed["repeatable"] != observed["prompts"]:
        checks["unstable_baseline"] = "Baseline outputs varied between runs"
    if quality["matches"] != quality["total"]:
        checks["outputs"] = f"{quality['total'] - quality['matches']} responses differed"
    if below_target_passes(candidate, baseline, minimum):
        checks["throughput"] = f"Below {minimum:g}\N{MULTIPLICATION SIGN} in at least one pass"
    if below_goodput_passes(candidate, baseline, minimum):
        checks["goodput"] = "On-time request rate missed the target in at least one pass"
    if candidate["metrics"]["p95_ms"] > baseline["metrics"]["p95_ms"]:
        checks["latency"] = "P95 latency increased"
    if (
        require_faster_ttft
        and candidate["metrics"]["ttft_p95_ms"] >= baseline["metrics"]["ttft_p95_ms"]
    ):
        checks["ttft"] = "First-token p95 did not beat the baseline"
    if require_faster_ttft and _long_wait_increased(candidate, baseline):
        checks["long_ttft"] = (
            "Long-prompt wait for the first token exceeded the baseline "
            "(median of per-pass p95 values)"
        )
    settings = candidate["settings"]
    if (settings.get("enable_prefix_caching") or settings.get("disable_radix_cache") is False) and (
        candidate.get("runtime", {}).get("cache_enabled") is not True
        or candidate.get("runtime", {}).get("reset_per_pass") is not True
        or not all(r.get("cached_tokens") for r in candidate["rounds"])
    ):
        checks["cache_hits"] = "Cold-start prefix hits were not verified in every pass"
    if not checks and "recheck" in baseline:
        return _recheck(
            candidate, baseline["recheck"], minimum, require_faster_ttft=require_faster_ttft
        )
    return checks


def failed_checks(
    candidate: Result, baseline: Result, minimum: float, *, require_faster_ttft: bool = False
) -> dict[str, str]:
    """Reapply the same gates to the independent restart of an adaptive winner."""
    checks = _pass_checks(candidate, baseline, minimum, require_faster_ttft=require_faster_ttft)
    if "verification" not in candidate:
        return checks
    restart = candidate["verification"]
    if "error" in restart:
        checks["restart"] = "Could not verify the candidate in a fresh engine"
        return checks
    again = _pass_checks(
        {**restart, "settings": candidate["settings"]},
        baseline,
        minimum,
        require_faster_ttft=require_faster_ttft,
    )
    if again:
        checks["restart"] = "Fresh engine failed. " + ". ".join(again.values())
    elif not checks:
        expected = baseline["quality"].get("output_sha256")
        runs = (candidate, restart, baseline.get("recheck", baseline))
        if not expected or any(r.get("quality", {}).get("output_sha256") != expected for r in runs):
            checks["restart"] = "Fresh engine could not confirm the baseline responses"
    return checks


def verdict(
    candidate: Result, baseline: Result, minimum: float, *, require_faster_ttft: bool = False
) -> None:
    """Check that throughput gains meet response and tail-latency requirements."""
    base, metrics = baseline["metrics"], candidate["metrics"]
    candidate["speedup"] = metrics["requests_per_second"] / base["requests_per_second"]
    checks = failed_checks(candidate, baseline, minimum, require_faster_ttft=require_faster_ttft)
    candidate["status"] = "rejected" if checks else "confirmed"
    candidate["reason"] = (
        ". ".join(checks.values()) if checks else "Exact responses and faster in every pass"
    )


def best_confirmed(trials: list[Result]) -> Result | None:
    """Rank only eligible candidates by on-time throughput when limits were supplied."""
    eligible = (row for row in trials if row["status"] == "confirmed")
    return max(
        eligible, key=lambda r: (r["metrics"].get("goodput_rps", 0), r["speedup"]), default=None
    )
