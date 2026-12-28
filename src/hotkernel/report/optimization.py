"""Validate saved comparisons before rendering them as model recommendations."""

from __future__ import annotations

import math
from typing import Any

from hotkernel.results import nonnegative

Record = dict[str, Any]
_MIN_PAIRS = 6
_STATUSES = {"faster", "rejected", "inconclusive", "slower", "error", "unsupported"}


def _positive(value: float) -> bool:
    return nonnegative(value) and value > 0


def _fraction(value: float) -> bool:
    return nonnegative(value) and value <= 1


def _timing(data: Record) -> bool:
    interval = data["speedup_ci95"]
    return bool(
        isinstance(data["pairs"], int)
        and data["pairs"] >= _MIN_PAIRS
        and data["pairs"] % 2 == 0
        and _positive(data["speedup"])
        and isinstance(interval, list)
        and len(interval) == 2  # noqa: PLR2004
        and all(_positive(bound) for bound in interval)
        and interval[0] <= interval[1]
        and all(
            _positive(data[side][metric])
            for side in ("baseline", "candidate")
            for metric in ("mean_ms", "p95_ms")
        )
        and all(_positive(data[key]) for key in ("speedup_ab", "speedup_ba"))
        and math.isclose(
            data["speedup"],
            data["baseline"]["mean_ms"] / data["candidate"]["mean_ms"],
            rel_tol=1e-6,
        )
    )


def _quality(data: Record, *, max_loss: float, min_agreement: float) -> bool:
    metrics = data["metrics"]
    agreement = data.get("agreement", {})
    if not (
        isinstance(data["samples"], int)
        and _positive(data["samples"])
        and isinstance(data["passed"], bool)
        and isinstance(metrics, dict)
        and bool(metrics)
        and isinstance(agreement, dict)
        and all(_fraction(value) for value in agreement.values())
        and all(
            _fraction(m["baseline"])
            and _fraction(m["candidate"])
            and not isinstance(m["loss"], bool)
            and _fraction(abs(m["loss"]))
            and math.isclose(m["baseline"] - m["candidate"], m["loss"], abs_tol=1e-12)
            for m in metrics.values()
        )
    ):
        return False
    if not data["passed"]:
        return True
    loss: float = max(m["loss"] for m in metrics.values())
    lowest: float = min(agreement.values(), default=0.0)
    return lowest >= min_agreement and (
        loss <= max_loss or math.isclose(loss, max_loss, rel_tol=1e-12)
    )


def _generation(row: Record, tokens: int) -> bool:
    timing = row["timing"]
    quality = row.get("quality")
    if quality is None or quality["samples"] != timing["pairs"]:
        return False
    for side in ("baseline", "candidate"):
        stats = timing[side]
        if tokens == 1 and not (_positive(stats["p50_ms"]) and stats["p50_ms"] <= stats["p95_ms"]):
            return False
        if "tokens_per_second" in stats:
            rate = stats["tokens_per_second"]
            if not _positive(rate) or not math.isclose(
                rate, 1000 * tokens / stats["mean_ms"], rel_tol=1e-6
            ):
                return False
    return True


def _trial(row: Record, data: Record) -> bool:
    optional = row["status"] in {"error", "unsupported", "rejected"}
    timing, quality = row.get("timing"), row.get("quality")
    return (
        isinstance(row["precision"], str)
        and bool(row["precision"])
        and isinstance(row["backend"], str)
        and row["status"] in _STATUSES
        and (optional if timing is None else _timing(timing))
        and (
            timing is None
            or "generated_tokens_per_sample" not in data
            or _generation(row, data["generated_tokens_per_sample"])
        )
        and (
            optional
            if quality is None
            else _quality(
                quality, max_loss=data["max_loss"], min_agreement=data.get("min_agreement", 0)
            )
        )
    )


def _faster(row: Record) -> bool:
    if row["status"] != "faster" or not row["quality"]["passed"]:
        return False
    timing = row["timing"]
    ratios = [timing["speedup"], timing["speedup_ci95"][0]]
    ratios.extend(timing[key] for key in ("speedup_ab", "speedup_ba") if key in timing)
    return bool(min(ratios) > 1)


def _valid(data: Record) -> bool:
    diagnosis = data["diagnosis"]
    reference = data.get("reference_label", "FP32")
    tokens = data.get("generated_tokens_per_sample", 1)
    if not (
        isinstance(data["device"]["name"], str)
        and isinstance(reference, str)
        and reference.strip()
        and isinstance(tokens, int)
        and _positive(tokens)
        and _fraction(data["max_loss"])
        and _fraction(data.get("min_agreement", 0))
        and all(isinstance(diagnosis[key], str) for key in ("headline", "scope"))
        and all(
            isinstance(diagnosis[key], list) and all(isinstance(v, str) for v in diagnosis[key])
            for key in ("evidence", "limitations")
        )
        and isinstance(data["trials"], list)
        and all(_trial(row, data) for row in data["trials"])
    ):
        return False
    holdout = data.get("holdout")
    if holdout is not None and not _trial(holdout, data):
        return False
    if data["status"] == "keep_baseline":
        return data.get("selected") is None
    return bool(
        data["status"] == "confirmed"
        and holdout is not None
        and holdout["precision"] == data["selected"]
        and _faster(holdout)
        and any(
            row["precision"] == data["selected"]
            and row["backend"] == holdout["backend"]
            and _faster(row)
            and row["quality"]["metrics"].keys() == holdout["quality"]["metrics"].keys()
            and (
                not data.get("min_agreement")
                or row["quality"]["agreement"].keys() == holdout["quality"]["agreement"].keys()
            )
            for row in data["trials"]
        )
    )


def validate_optimization(data: Record) -> None:
    """Reject partial or inconsistent results instead of promoting a development trial."""
    msg = "Incomplete or inconsistent optimize_model result."
    try:
        if _valid(data):
            return
    except (TypeError, KeyError, AttributeError, IndexError) as exc:
        raise ValueError(msg) from exc
    raise ValueError(msg)
