"""Timing statistics and the verdict rules, free of I/O so they can be unit-tested."""

from __future__ import annotations

import math
import statistics
from typing import Any

MIN_INTERVAL_PAIRS = 6
MAX_INTERVAL_PAIRS = 1000
MIN_RUNS = 2  # timed runs a sample std needs


def median_interval(samples: list[float]) -> tuple[float, float]:
    """Central order statistics for a distribution-free 95% CI on the median."""
    n = len(samples)
    if not MIN_INTERVAL_PAIRS <= n <= MAX_INTERVAL_PAIRS:
        msg = f"Expected between {MIN_INTERVAL_PAIRS} and {MAX_INTERVAL_PAIRS} paired samples."
        raise ValueError(msg)
    ordered = sorted(samples)
    tails = 0
    trim = 0
    term = 1
    for rank in range(n // 2):
        tails += term
        if tails * 40 > 2**n:
            break
        trim = rank
        term = term * (n - rank) // (rank + 1)
    return ordered[trim], ordered[-trim - 1]


def stats(xs: list[float]) -> dict[str, Any]:
    """Summarize timing samples in ms: n, mean, sample std, min, max and the samples."""
    n = len(xs)
    return {
        "n": n,
        "mean_ms": round(statistics.fmean(xs), 5),
        "std_ms": round(statistics.stdev(xs), 5) if n > 1 else 0.0,
        "min_ms": round(min(xs), 5),
        "max_ms": round(max(xs), 5),
        "samples_ms": [round(x, 5) for x in xs],
    }


def tflops(flops: float, mean_ms: float) -> float | None:
    """Return the TFLOPS that `flops` per call reach at `mean_ms` per call."""
    return round(flops / mean_ms / 1e9, 2) if mean_ms > 0 else None


def bandwidth(
    min_bytes: float | None, mean_ms: float, measured_gbs: float | None
) -> dict[str, Any]:
    """Return effective_gbs = min_bytes / mean_ms and its share of the measured reference rate."""
    if min_bytes is None or min_bytes <= 0 or mean_ms <= 0:
        return {}
    gbs = min_bytes / mean_ms / 1e6
    out: dict[str, Any] = {"effective_gbs": round(gbs, 1)}
    if measured_gbs is not None:
        out["share_of_measured_gbs"] = round(gbs / measured_gbs, 3)
    return out


def noise_ms(a: dict[str, Any], b: dict[str, Any]) -> float:
    """Return 2 * sqrt(std_a^2/n_a + std_b^2/n_b): what a gap between two means must exceed."""
    return 2.0 * math.sqrt(
        sum(float(s.get("std_ms") or 0) ** 2 / (s.get("n") or 1) for s in (a, b))
    )


def decide(  # noqa: PLR0913, PLR0917 -- the two sides' samples, checks and contract findings
    b: list[float],
    c: list[float],
    b_ok: list[bool],
    c_ok: list[bool],
    mismatch: list[str],
    escaped: list[str],
) -> dict[str, Any]:
    """Apply the verdict rules, kept free of I/O so they can be unit-tested.

    invalid     the two scripts do not measure the same thing, a side ran work the timer's
                stream did not see (escaped names it), or the baseline fails itself
    incorrect   any candidate run printed ok=false (no speedup is reported)
    faster/slower   |mean_b - mean_c| > 2 * sqrt(std_b^2/n + std_c^2/n)  (sample std)
    inconclusive    otherwise: the difference is inside the noise, run again or change more
    """
    out = {
        "baseline": stats(b),
        "candidate": stats(c),
        "baseline_all_ok": all(b_ok),
        "candidate_all_ok": all(c_ok),
        "contract_mismatch": mismatch,
        "stream_escape": escaped,
    }
    if mismatch:
        out.update(
            verdict="invalid",
            speedup=None,
            reason="the timed runs disagree with the baseline on "
            + ", ".join(mismatch)
            + "; a candidate must hand its function to the baseline's run() and change "
            "nothing the baseline's contract_fields name, on the same GPU",
        )
        return out
    if escaped:
        out.update(
            verdict="invalid",
            speedup=None,
            reason=" and ".join(escaped)
            + " printed stream_escape: the host waited for the timed loop longer than the CUDA "
            "events on the current stream measured, so part of the work ran on another stream "
            "and the time is not the call's; launch every kernel on torch.cuda.current_stream(), "
            "or make it wait for the side stream (current_stream().wait_stream(side)) before "
            "returning",
        )
        return out
    if not all(b_ok):
        out.update(
            verdict="invalid",
            speedup=None,
            reason="the baseline failed its own correctness check; fix the target first",
        )
        return out
    if not all(c_ok):
        out.update(
            verdict="incorrect",
            speedup=None,
            reason=f"candidate printed ok=false in {c_ok.count(False)} of {len(c_ok)} runs; "
            "no speedup is reported for incorrect output",
        )
        return out
    n = min(len(b), len(c))
    delta = out["baseline"]["mean_ms"] - out["candidate"]["mean_ms"]
    threshold = noise_ms(out["baseline"], out["candidate"])
    significant = abs(delta) > threshold
    speedup = out["baseline"]["mean_ms"] / out["candidate"]["mean_ms"]
    verdict = ("faster" if delta > 0 else "slower") if significant else "inconclusive"
    out.update(
        speedup=round(speedup, 4),
        delta_ms=round(delta, 5),
        threshold_ms=round(threshold, 5),
        significant=significant,
        verdict=verdict,
        reason=(
            f"candidate mean {out['candidate']['mean_ms']:.4f} ms vs baseline "
            f"{out['baseline']['mean_ms']:.4f} ms; |delta| {abs(delta):.4f} ms "
            f"{'>' if significant else '<='} 2*SE {threshold:.4f} ms (n={n})"
        ),
    )
    return out
