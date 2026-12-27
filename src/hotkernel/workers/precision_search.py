"""Paired precision trials with a single untouched confirmation split."""

from __future__ import annotations

import copy
import gc
import math
import random
import statistics
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from collections.abc import Callable

    _Encoder = Callable[[tuple[str, ...]], object]

_Batch = tuple[str, ...]
_Split = tuple[_Batch, ...]
_Scores = dict[str, tuple[float, ...]]
_Record = dict[str, Any]
_MIN_BATCHES = 6
_BOOTSTRAPS = 5000
_DRIFT = "Baseline scores changed after candidate preparation. Check for shared weights or state."


class _Task(Protocol):
    development: list[_Batch | list[str]]
    heldout: list[_Batch | list[str]]

    def prepare(self, precision: str, /) -> _Encoder: ...
    def score(self, batch: _Batch, output: object, /) -> dict[str, list[float]]: ...


def _split(rows: object, name: str, seen: set[str]) -> _Split:
    if not isinstance(rows, list) or len(rows) < _MIN_BATCHES or len(rows) % 2:
        msg = f"{name} needs an even number of batches (at least {_MIN_BATCHES})"
        raise ValueError(msg)
    batches: list[_Batch] = []
    for batch in rows:
        if not isinstance(batch, list | tuple) or not batch:
            msg = f"{name} needs nonempty lists or tuples of sample IDs"
            raise ValueError(msg)
        for sample in batch:
            if not isinstance(sample, str) or not sample.strip() or sample in seen:
                msg = "Use unique nonempty string IDs across development and heldout"
                raise ValueError(msg)
            seen.add(sample)
        batches.append(tuple(batch))
    return tuple(batches)


def _unit(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and 0 <= value <= 1


def _scores(raw: object, count: int) -> _Scores:
    if not isinstance(raw, dict) or not raw:
        msg = "score must return a nonempty dictionary of per-sample metrics"
        raise ValueError(msg)
    scores = {}
    for name, values in raw.items():
        if (
            not isinstance(name, str)
            or not name.strip()
            or not isinstance(values, list)
            or len(values) != count
            or not all(map(_unit, values))
        ):
            msg = "Each named metric needs one finite number in [0,1] per sample"
            raise ValueError(msg)
        scores[name] = tuple(map(float, values))
    return scores


def _snapshot(output: object) -> object:
    # Backends may reuse the same output storage on the next call.
    try:
        return copy.deepcopy(output)
    except Exception as exc:
        msg = f"Cannot isolate paired outputs. Return a deep-copyable result: {exc}"
        raise ValueError(msg) from exc


def _quality(before: list[_Scores], after: list[_Scores], max_loss: float) -> _Record:
    count = sum(len(next(iter(row.values()))) for row in before)
    metrics = {}
    passed = True
    for name in before[0]:
        a, b = (
            statistics.fmean(v for batch in rows for v in batch[name]) for rows in (before, after)
        )
        loss = a - b
        if loss > max_loss and not math.isclose(loss, max_loss, rel_tol=1e-12):
            passed = False
        metrics[name] = {"baseline": a, "candidate": b, "loss": loss}
    return {"samples": count, "passed": passed, "metrics": metrics}


def _stats(samples: list[float]) -> _Record:
    return {
        "mean_ms": statistics.fmean(samples),
        "p50_ms": statistics.median(samples),
        "p95_ms": statistics.quantiles(samples, n=20, method="inclusive")[-1],
        "samples_ms": samples,
    }


def _timing(a: list[float], b: list[float]) -> _Record:
    # Each resampling unit contains both execution orders on successive batches.
    blocks = [(a[i] + a[i + 1], b[i] + b[i + 1]) for i in range(0, len(a), 2)]
    rng = random.Random(20261228)  # noqa: S311 -- deterministic bootstrap
    ratios = []
    for _ in range(_BOOTSTRAPS):
        draw = rng.choices(blocks, k=len(blocks))
        x, y = zip(*draw, strict=True)
        ratios.append(math.fsum(x) / math.fsum(y))
    cuts = statistics.quantiles(ratios, n=40, method="inclusive")
    return {
        "pairs": len(a),
        "baseline": _stats(a),
        "candidate": _stats(b),
        "speedup": math.fsum(a) / math.fsum(b),
        "speedup_ci95": [cuts[0], cuts[-1]],
        "speedup_ab": math.fsum(a[::2]) / math.fsum(b[::2]),
        "speedup_ba": math.fsum(a[1::2]) / math.fsum(b[1::2]),
    }


def _agreement(quality: _Record, batches: list[_Scores], minimum: float, required: set[str]) -> str:
    names = batches[0].keys()
    if any(row.keys() != names for row in batches):
        return "Required agreement metrics are missing in some batches."
    if not names:
        return "Required agreement metrics are missing." if minimum > 0 else ""
    means = {
        name: statistics.mean(value for row in batches for value in row[name]) for name in names
    }
    quality["agreement"] = means
    if missing := required - names:
        return "Missing confirmation agreement metrics: " + ", ".join(sorted(missing))
    if below := [name for name, value in means.items() if value < minimum]:
        return f"Mean agreement below {minimum:g} for {', '.join(below)}."
    return ""


def _decide(timing: _Record, quality: _Record, agreement_error: str = "") -> _Record:
    if agreement_error:
        reason = "" if quality["passed"] else "Mean quality loss exceeded the limit. "
        quality["passed"] = False
        return {"status": "rejected", "reason": reason + agreement_error}
    if not quality["passed"]:
        return {"status": "rejected", "reason": "Mean quality loss exceeded the limit."}
    lo, hi = timing["speedup_ci95"]
    ab, ba = timing["speedup_ab"], timing["speedup_ba"]
    if min(lo, ab, ba) > 1:
        return {"status": "faster"}
    if max(hi, ab, ba) < 1:
        return {"status": "slower", "reason": "Both execution orders were slower."}
    return {
        "status": "inconclusive",
        "reason": "The interval or run order leaves the speedup uncertain.",
    }


def _backend(candidate: _Encoder, expected: str | None) -> str:
    backend = getattr(candidate, "backend", None)
    if not isinstance(backend, str) or not backend.strip():
        msg = "Candidate must declare a nonempty string backend"
        raise ValueError(msg)
    if expected is not None and backend != expected:
        msg = "The selected backend changed before confirmation"
        raise ValueError(msg)
    return backend


@dataclass
class _Search:
    task: _Task
    baseline: _Encoder
    development: _Split
    max_loss: float
    synchronize: Callable[[], None]
    min_agreement: float
    trace_finalist: Callable[[Callable[[], object]], _Record] | None = None
    required: set[str] = field(default_factory=set)
    reference: dict[_Batch, _Scores] = field(default_factory=dict)
    unstable: bool = False

    def warm(self, encode: _Encoder) -> None:
        for batch in self.development[:3]:
            encode(batch)
        self.synchronize()

    def check_reference(self, batch: _Batch, scores: _Scores) -> None:
        if self.reference.get(batch, scores) != scores:
            self.unstable = True
            raise ValueError(_DRIFT)

    def verify_baseline(self) -> None:
        """Record development scores before any candidate and recheck the rebuilt finalist."""
        for batch in self.development:
            output = self.baseline(batch)
            self.synchronize()
            scores = _scores(self.task.score(batch, output), len(batch))
            del output
            self.check_reference(batch, scores)
            self.reference[batch] = scores

    def measure(
        self, encode: _Encoder, batch: _Batch, *, preserve: bool = False
    ) -> tuple[float, object]:
        self.synchronize()
        start = time.perf_counter()
        output = encode(batch)
        self.synchronize()
        ms = (time.perf_counter() - start) * 1000
        if not (0 < ms < math.inf):
            msg = "Expected positive finite call time"
            raise ValueError(msg)
        return ms, _snapshot(output) if preserve else output

    def pair(
        self, encoders: tuple[_Encoder, _Encoder], batch: _Batch, index: int
    ) -> tuple[tuple[float, float], _Scores, _Scores, _Scores]:
        if index % 2 == 0:
            before, original = self.measure(encoders[0], batch, preserve=True)
            after, modified = self.measure(encoders[1], batch)
        else:
            after, modified = self.measure(encoders[1], batch, preserve=True)
            before, original = self.measure(encoders[0], batch)
        check = getattr(self.task, "agreement", None)
        agreement = {}
        if check is not None:
            raw = check(original, modified)
            missing = raw is None or (isinstance(raw, dict) and not raw)
            if not missing or self.min_agreement == 0:
                agreement = _scores(raw, len(batch))
        left = _scores(self.task.score(batch, original), len(batch))
        right = _scores(self.task.score(batch, modified), len(batch))
        return (before, after), left, right, agreement

    def compare(self, candidate: _Encoder, batches: _Split) -> _Record:
        samples: tuple[list[float], list[float]] = ([], [])
        before: list[_Scores] = []
        after: list[_Scores] = []
        agreements: list[_Scores] = []
        for index, batch in enumerate(batches):
            (x, y), a, b, agreement = self.pair((self.baseline, candidate), batch, index)
            samples[0].append(x)
            samples[1].append(y)
            before.append(a)
            after.append(b)
            agreements.append(agreement)
            self.check_reference(batch, a)
            if a.keys() != b.keys() or a.keys() != next(iter(self.reference.values())).keys():
                msg = "Metric names must match across batches and variants"
                raise ValueError(msg)
            if not self.min_agreement and agreement.keys() != agreements[0].keys():
                msg = "Agreement metric names must match across batches"
                raise ValueError(msg)
        quality = _quality(before, after, self.max_loss)
        error = _agreement(quality, agreements, self.min_agreement, self.required)
        timing = _timing(*samples)
        return {"timing": timing, "quality": quality, **_decide(timing, quality, error)}

    def trial(
        self, precision: str, batches: _Split, expected_backend: str | None = None
    ) -> _Record:
        result: _Record = {"precision": precision, "backend": ""}
        try:
            candidate = self.task.prepare(precision)
            result["backend"] = _backend(candidate, expected_backend)
            self.warm(candidate)
            if expected_backend is not None:
                self.verify_baseline()
            result.update(self.compare(candidate, batches))
            if expected_backend is not None and self.trace_finalist is not None:
                try:
                    result["profile"] = self.trace_finalist(lambda: candidate(self.development[0]))
                except Exception as exc:  # noqa: BLE001 -- preserve completed measurements
                    result["profile_error"] = str(exc)[:500]
        except NotImplementedError as exc:
            result.update(status="unsupported", reason=str(exc) or "Precision unsupported")
        except Exception as exc:  # noqa: BLE001 -- isolate failures in workload-provided backends
            result.update(status="error", reason=f"{type(exc).__name__}: {exc}")
        return result


def _names(precisions: object) -> tuple[str, ...]:
    if (
        not isinstance(precisions, list)
        or not precisions
        or any(not isinstance(p, str) or not p.strip() or p == "baseline" for p in precisions)
        or len(set(precisions)) != len(precisions)
    ):
        msg = "Provide distinct nonempty precision names excluding baseline"
        raise ValueError(msg)
    return tuple(str(name) for name in precisions)


def run_search(  # noqa: PLR0913 -- two runtime hooks and independent quality gates
    task: _Task,
    precisions: list[str],
    max_loss: float,
    *,
    synchronize: Callable[[], None],
    profile: Callable[[Callable[[], object]], _Record],
    min_agreement: float = 0.0,
    trace_finalist: Callable[[Callable[[], object]], _Record] | None = None,
) -> _Record:
    """Choose the fastest eligible development variant and confirm once on unseen IDs."""
    if not _unit(max_loss):
        msg = "max_loss must be a finite fraction in [0,1]"
        raise ValueError(msg)
    if not _unit(min_agreement):
        msg = "min_agreement must be a finite fraction in [0,1]"
        raise ValueError(msg)
    choices = _names(precisions)
    seen: set[str] = set()
    dev = _split(task.development, "development", seen)
    holdout = _split(task.heldout, "heldout", seen)
    baseline = task.prepare("baseline")
    search = _Search(task, baseline, dev, max_loss, synchronize, min_agreement, trace_finalist)
    search.warm(baseline)
    trace = profile(lambda: baseline(dev[0]))
    search.verify_baseline()
    trials = []
    for precision in choices:
        trials.append(search.trial(precision, dev))
        gc.collect()
    result: _Record = {
        "trials": trials,
        "holdout": None,
        "selected": None,
        "status": "keep_baseline",
        "profile": trace,
    }
    if search.unstable:
        result["reason"] = _DRIFT
        return result
    eligible = [trial for trial in trials if trial["status"] == "faster"]
    if eligible:
        winner = min(eligible, key=lambda x: x["timing"]["candidate"]["mean_ms"])
        if min_agreement > 0:
            search.required = set(winner["quality"]["agreement"])
        trial = search.trial(winner["precision"], holdout, winner["backend"])
        result["holdout"] = trial
        if trial["status"] == "faster":
            result.update(status="confirmed", selected=winner["precision"])
    return result
