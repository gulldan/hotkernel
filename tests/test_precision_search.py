"""Exercise the detached worker with simulated asynchronous model calls."""

from __future__ import annotations

import math
import weakref
from typing import TYPE_CHECKING, Any, cast

import pytest

from hotkernel.workers import precision_search as search

if TYPE_CHECKING:
    from collections.abc import Callable

_Batch = tuple[str, ...]
_Rows = list[_Batch | list[str]]


class _Encoder:
    def __init__(self, task: _Task, key: str, backend: str) -> None:
        self.task = task
        self.key = key
        self.backend = backend

    def __call__(self, batch: _Batch) -> str:
        self.task.calls.append((self.key, batch))
        self.task.pending += self.task.cost.get(self.key, 2)
        return self.key


class _Task:
    def __init__(self) -> None:
        self.development: _Rows = [[f"d{i}"] for i in range(6)]
        self.heldout: _Rows = [(f"h{i}",) for i in range(8)]
        self.cost = {"baseline": 8, "fp16": 2, "bf16": 4, "fp64": 16, "equal": 8}
        self.prepared: list[str] = []
        self.calls: list[tuple[str, _Batch]] = []
        self.scored: list[tuple[str, _Batch]] = []
        self.live = weakref.WeakSet[_Encoder]()
        self.blocked: set[str] = set()
        self.pending = 0
        self.now = 0
        self.profiles = 0

    def synchronize(self) -> None:
        self.now += self.pending
        self.pending = 0

    def profile(self, run: Callable[[], object]) -> dict[str, Any]:
        self.profiles += 1
        assert run() == "baseline"
        return {"kernels": ["reference"]}

    def prepare(self, precision: str) -> _Encoder:
        assert not self.live
        self.prepared.append(precision)
        if precision in self.blocked:
            raise NotImplementedError(precision)
        self.now += 123
        item = _Encoder(self, precision, f"example/{precision}")
        if precision != "baseline":
            self.live.add(item)
        return item

    def score(self, batch: _Batch, output: object) -> dict[str, list[float]]:
        assert isinstance(output, str)
        assert not self.pending
        self.now += 100
        self.scored.append((output, batch))
        return {"accurate": [1.0] * len(batch), "precision": [0.8] * len(batch)}

    def run(self, *choices: str, limit: float = 0.0, minimum: float = 0.0) -> dict[str, Any]:
        return search.run_search(
            self,
            list(choices),
            limit,
            synchronize=self.synchronize,
            profile=self.profile,
            min_agreement=minimum,
        )


@pytest.fixture
def task(monkeypatch: pytest.MonkeyPatch) -> _Task:
    task = _Task()
    monkeypatch.setattr(search.time, "perf_counter", lambda: task.now / 1000)
    return task


def test_profile_once_pair_order_and_single_confirmation(task: _Task) -> None:
    result = task.run("bf16", "fp16")
    assert task.prepared == ["baseline", "bf16", "fp16", "fp16"]
    assert task.profiles == 1
    assert result["profile"] == {"kernels": ["reference"]}
    assert result["status"] == "confirmed"
    assert result["selected"] == "fp16"
    assert result["holdout"]["status"] == "faster"
    assert result["holdout"]["timing"]["pairs"] == 8
    first, second = result["trials"]
    assert first["precision"] == "bf16"
    assert first["timing"]["speedup"] == pytest.approx(2)
    assert second["backend"] == "example/fp16"
    timing = second["timing"]
    assert timing["speedup_ci95"] == pytest.approx([4, 4])
    assert timing["speedup_ab"] == pytest.approx(4)
    assert timing["speedup_ba"] == pytest.approx(4)
    assert timing["baseline"]["samples_ms"] == pytest.approx([8] * 6)
    assert timing["candidate"]["mean_ms"] == pytest.approx(2)
    assert timing["candidate"]["p95_ms"] == pytest.approx(2)
    assert second["quality"]["samples"] == 6
    assert second["quality"]["passed"]
    assert second["quality"]["metrics"]["accurate"]["loss"] == 0
    expected: list[tuple[str, _Batch]] = [("baseline", (f"d{i}",)) for i in (0, 1, 2, 0)]
    checks = [("baseline", tuple(batch)) for batch in task.development]
    expected.extend(checks)
    scored = checks.copy()
    for name, split in (
        ("bf16", task.development),
        ("fp16", task.development),
        ("fp16", task.heldout),
    ):
        expected.extend((name, (f"d{i}",)) for i in range(3))
        if split is task.heldout:
            expected.extend(checks)
            scored.extend(checks)
        for i, row in enumerate(split):
            pair = [("baseline", tuple(row)), (name, tuple(row))]
            if i % 2:
                pair.reverse()
            expected.extend(pair)
            scored.extend([("baseline", tuple(row)), (name, tuple(row))])
    assert task.calls == expected
    assert task.scored == scored


def test_failed_holdout_never_used_for_reselection(
    task: _Task, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = task.score

    def low(batch: _Batch, output: object) -> dict[str, list[float]]:
        metrics = original(batch, output)
        if batch[0].startswith("h") and output == "fp16":
            metrics["precision"] = [0.0]
        return metrics

    monkeypatch.setattr(task, "score", low)
    result = task.run("bf16", "fp16")
    assert result["selected"] is None
    assert result["status"] == "keep_baseline"
    assert result["holdout"]["precision"] == "fp16"
    assert result["holdout"]["status"] == "rejected"
    assert task.prepared == ["baseline", "bf16", "fp16", "fp16"]


def test_shared_mutable_scores_and_input_lists_are_snapshotted(
    task: _Task, monkeypatch: pytest.MonkeyPatch
) -> None:
    shared = {"top1": [1.0]}

    def score(_batch: _Batch, output: object) -> dict[str, list[float]]:
        shared["top1"][0] = float(output == "baseline")
        task.development.clear()
        task.heldout.clear()
        return shared

    monkeypatch.setattr(task, "score", score)
    result = task.run("fp16")
    trial = result["trials"][0]
    assert trial["status"] == "rejected"
    assert trial["quality"]["metrics"]["top1"]["loss"] == 1
    assert result["holdout"] is None


def test_reused_output_storage_is_isolated_outside_both_timers(
    task: _Task, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Buffer:
        value: float

        def __deepcopy__(self, _memo: dict[int, object]) -> Buffer:
            task.now += 1000
            copied = Buffer()
            copied.value = self.value
            return copied

    shared = Buffer()
    encode = _Encoder.__call__

    def forward(encoder: _Encoder, batch: _Batch) -> tuple[Buffer]:
        shared.value = float(encode(encoder, batch) == "baseline")
        return (shared,)

    def score(_batch: _Batch, output: tuple[Buffer]) -> dict[str, list[float]]:
        return {"hit1": [output[0].value]}

    def agreement(reference: tuple[Buffer], candidate: tuple[Buffer]) -> dict[str, list[float]]:
        return {"exact": [float(reference[0].value == candidate[0].value)]}

    monkeypatch.setattr(_Encoder, "__call__", forward)
    monkeypatch.setattr(task, "profile", lambda _run: {})
    monkeypatch.setattr(task, "score", score)
    monkeypatch.setattr(task, "agreement", agreement, raising=False)
    result = task.run("fp16", minimum=1.0)
    trial = result["trials"][0]
    assert result["holdout"] is None
    assert trial["status"] == "rejected"
    assert trial["quality"]["metrics"]["hit1"] == {"baseline": 1, "candidate": 0, "loss": 1}
    assert trial["quality"]["agreement"] == {"exact": 0.0}
    assert trial["timing"]["baseline"]["samples_ms"] == pytest.approx([8] * 6)
    assert trial["timing"]["candidate"]["samples_ms"] == pytest.approx([2] * 6)


def test_cpu_inference_tensor_snapshot_survives_reuse() -> None:
    torch = pytest.importorskip("torch")
    with torch.inference_mode():
        output = (torch.tensor([[0.75]], device="cpu"), torch.tensor([[42]], device="cpu"))
        saved = search._snapshot(output)
        assert isinstance(saved, tuple)
        output[0].zero_()
        output[1].zero_()
        assert saved[0].tolist() == [[0.75]]
        assert saved[1].tolist() == [[42]]


def test_snapshot_failure_disqualifies_only_that_variant(
    task: _Task, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Uncopyable(str):
        __slots__ = ()

        def __deepcopy__(self, _memo: dict[int, object]) -> str:
            msg = "Buffer does not support copying"
            raise TypeError(msg)

    encode = _Encoder.__call__

    def forward(encoder: _Encoder, batch: _Batch) -> str:
        result = encode(encoder, batch)
        return Uncopyable(result) if result == "fp16" else result

    monkeypatch.setattr(_Encoder, "__call__", forward)
    result = task.run("fp16", "bf16")
    trial = result["trials"][0]
    assert trial["status"] == "error"
    assert "isolate paired outputs" in trial["reason"]
    assert "Buffer does not support copying" in trial["reason"]
    assert result["selected"] == "bf16"


@pytest.mark.parametrize("mutation_at", [1, 2])
def test_preparing_a_candidate_cannot_change_the_baseline(
    task: _Task, monkeypatch: pytest.MonkeyPatch, mutation_at: int
) -> None:
    create = task.prepare
    weight = 1.0

    def prepare(precision: str) -> _Encoder:
        nonlocal weight
        encoder = create(precision)
        if task.prepared.count("fp16") == mutation_at:
            weight = 0.0
        return encoder

    def score(batch: _Batch, _output: object) -> dict[str, list[float]]:
        return {"hit1": [weight if batch == ("d5",) else 1.0]}

    monkeypatch.setattr(task, "prepare", prepare)
    monkeypatch.setattr(task, "score", score)
    result = task.run("fp16")
    assert result["status"] == "keep_baseline"
    assert result["selected"] is None
    assert all(batch[0].startswith("d") for _, batch in task.calls)
    if mutation_at == 1:
        assert result["holdout"] is None
        assert "Baseline scores changed" in result["reason"]
        failed = result["trials"][0]
    else:
        assert result["trials"][0]["status"] == "faster"
        failed = result["holdout"]
    assert failed["status"] == "error"
    assert "Baseline scores changed" in failed["reason"]


def test_drifting_baseline_invalidates_the_ranking(
    task: _Task, monkeypatch: pytest.MonkeyPatch
) -> None:
    task.development[0] = ("first", "second")

    def score(batch: _Batch, _output: object) -> dict[str, list[float]]:
        if len(batch) == 2:
            return {"top1": [0.0, 1.0] if task.prepared[-1] == "bf16" else [1.0, 0.0]}
        return {"top1": [1.0]}

    monkeypatch.setattr(task, "score", score)
    result = task.run("fp16", "bf16")
    assert "Baseline" in result["reason"]
    assert result["selected"] is None
    assert result["holdout"] is None
    assert result["trials"][-1]["status"] == "error"


def test_errors_in_one_backend_do_not_block_another(
    task: _Task, monkeypatch: pytest.MonkeyPatch
) -> None:
    task.blocked.add("int8")
    original = task.score

    def score(batch: _Batch, output: object) -> dict[str, list[float]]:
        if output == "missing":
            return {"different": [1.0]}
        if output == "broken":
            raise RuntimeError(output)
        return original(batch, output)

    monkeypatch.setattr(task, "score", score)
    result = task.run("int8", "broken", "missing", "bf16")
    assert [row["status"] for row in result["trials"]] == [
        "unsupported",
        "error",
        "error",
        "faster",
    ]
    for row in result["trials"][:3]:
        assert row["reason"]
        assert "timing" not in row
        assert "quality" not in row
    assert result["selected"] == "bf16"


def test_backend_identity_cannot_change_on_holdout(
    task: _Task, monkeypatch: pytest.MonkeyPatch
) -> None:
    create = task.prepare

    def prepare(precision: str) -> _Encoder:
        enc = create(precision)
        if task.prepared.count(precision) > 1:
            enc.backend = "fallback"
        return enc

    monkeypatch.setattr(task, "prepare", prepare)
    result = task.run("fp16")
    assert result["status"] == "keep_baseline"
    assert result["holdout"]["status"] == "error"
    assert "backend" in result["holdout"]["reason"]
    assert all(batch[0].startswith("d") for _, batch in task.calls)


@pytest.mark.parametrize("value", [None, "", "  ", 123])
def test_required_backend_name(value: object) -> None:
    encoder = _Encoder(_Task(), "fp16", cast("str", value))
    with pytest.raises(ValueError, match="backend"):
        search._backend(encoder, None)


def test_no_confirmation_for_slower_candidate(task: _Task) -> None:
    result = task.run("fp64")
    assert result["status"] == "keep_baseline"
    assert result["holdout"] is None
    assert result["trials"][0]["status"] == "slower"


def test_order_effect_disqualifies_even_a_fast_average() -> None:
    timing = search._timing([10] * 6, [1, 11] * 3)
    assert timing["speedup_ci95"] == pytest.approx([20 / 12, 20 / 12])
    assert timing["speedup_ab"] > 1 > timing["speedup_ba"]
    assert search._decide(timing, {"passed": True})["status"] == "inconclusive"


def test_interval_crossing_one_invalidates_a_gain_in_both_orders() -> None:
    timing = search._timing([10] * 6, [2, 2, 2, 2, 18, 18])
    assert timing == search._timing([10] * 6, [2, 2, 2, 2, 18, 18])
    assert min(timing["speedup_ab"], timing["speedup_ba"]) > 1
    assert timing["speedup_ci95"][0] < 1 < timing["speedup_ci95"][1]
    assert search._decide(timing, {"passed": True})["status"] == "inconclusive"


def test_independent_metric_limits_weighted_by_samples() -> None:
    base: list[search._Scores] = [
        {"x": (1.0,), "y": (0.0,)},
        {"x": (1.0, 1.0, 1.0), "y": (0.0, 0.0, 0.0)},
    ]
    changed: list[search._Scores] = [{"x": (0.0,), "y": (1.0,)}, base[1]]
    result = search._quality(base, changed, 0.25)
    assert result["samples"] == 4
    assert result["passed"]
    assert result["metrics"]["x"] == {"baseline": 1.0, "candidate": 0.75, "loss": 0.25}
    assert result["metrics"]["y"]["loss"] == -0.25
    assert not search._quality(base, changed, 0.249999)["passed"]


@pytest.mark.parametrize(
    "bad", [None, "string", [], [""], [" "], [True], ["d0"], ["h4"], ["x", "x"]]
)
def test_require_nonempty_disjoint_id_batches(task: _Task, bad: object) -> None:
    task.heldout[0] = cast("list[str]", bad)
    with pytest.raises(ValueError, match="IDs"):
        task.run("fp16")
    assert not task.prepared


@pytest.mark.parametrize("size", [0, 2, 4, 5, 7])
def test_pair_count_checked_before_any_preparation(task: _Task, size: int) -> None:
    task.heldout = task.heldout[:size]
    with pytest.raises(ValueError, match="even"):
        task.run("fp16")
    assert not task.prepared


@pytest.mark.parametrize("bad", [True, -0.1, 1.01, math.inf, -math.inf, math.nan, "1", None])
def test_invalid_losses_or_scores_are_never_accepted(task: _Task, bad: object) -> None:
    with pytest.raises(ValueError, match="max_loss"):
        task.run("fp16", limit=cast("float", bad))
    with pytest.raises(ValueError, match="min_agreement"):
        task.run("fp16", minimum=cast("float", bad))
    with pytest.raises(ValueError, match="metric"):
        search._scores({"top1": [bad]}, 1)
    assert not task.prepared


@pytest.mark.parametrize("raw", [{}, {"": [1.0]}, {"x": []}, {"x": (1.0,)}, {"x": [1, 2]}, [1.0]])
def test_reject_missing_or_misaligned_metrics(raw: object) -> None:
    with pytest.raises(ValueError, match="metric"):
        search._scores(raw, 1)


@pytest.mark.parametrize("names", [[], ["baseline"], ["fp16", "fp16"], ["  "], [""], [1], None])
def test_reject_invalid_precision_labels(names: object) -> None:
    with pytest.raises(ValueError, match="precision"):
        search._names(names)


def test_agreement_is_always_reference_first_and_observational(
    task: _Task, monkeypatch: pytest.MonkeyPatch
) -> None:
    def agreement(reference: object, candidate: object) -> dict[str, list[float]]:
        assert reference == "baseline"
        assert candidate == "fp16"
        task.now += 500
        return {"same_top1": [1.0], "ranked_top5": [0.0]}

    monkeypatch.setattr(task, "agreement", agreement, raising=False)
    result = task.run("fp16")
    trial = result["trials"][0]
    assert trial["timing"]["candidate"]["mean_ms"] == pytest.approx(2)
    assert result["status"] == "confirmed"
    for item in (trial, result["holdout"]):
        assert item["quality"]["passed"]
        assert item["quality"]["agreement"] == {"same_top1": 1.0, "ranked_top5": 0.0}
        assert "same_top1" not in item["quality"]["metrics"]


@pytest.mark.parametrize("bad", [{"x": [math.inf]}, {"x": []}, {}])
def test_invalid_agreement_rejects_only_the_affected_variant(
    task: _Task, monkeypatch: pytest.MonkeyPatch, bad: dict[str, list[float]]
) -> None:
    def agreement(_baseline: object, candidate: object) -> dict[str, list[float]]:
        return bad if candidate == "fp16" else {"same_top1": [1.0]}

    monkeypatch.setattr(task, "agreement", agreement, raising=False)
    result = task.run("fp16", "bf16")
    assert result["trials"][0]["status"] == "error"
    assert result["selected"] == "bf16"


def test_reject_agreement_with_changing_metric_names(
    task: _Task, monkeypatch: pytest.MonkeyPatch
) -> None:
    names = iter(("x", "y"))

    def agreement(_baseline: object, _candidate: object) -> dict[str, list[float]]:
        return {next(names): [1.0]}

    monkeypatch.setattr(task, "agreement", agreement, raising=False)
    result = task.run("fp16")
    assert result["trials"][0]["status"] == "error"
    assert "Agreement" in result["trials"][0]["reason"]
    assert result["holdout"] is None


def test_positive_agreement_requires_a_callback(task: _Task) -> None:
    result = task.run("fp16", minimum=0.01)
    trial = result["trials"][0]
    assert trial["status"] == "rejected"
    assert not trial["quality"]["passed"]
    assert "agreement" in trial["reason"]
    assert result["holdout"] is None
    assert result["selected"] is None


@pytest.mark.parametrize("missing", [{}, None])
def test_missing_agreement_in_one_batch_rejects_the_trial(
    task: _Task, monkeypatch: pytest.MonkeyPatch, missing: object
) -> None:
    def agreement(_baseline: object, _candidate: object) -> object:
        return missing if len(task.scored) > len(task.development) else {"top1": [1.0]}

    monkeypatch.setattr(task, "agreement", agreement, raising=False)
    trial = task.run("fp16", minimum=1.0)["trials"][0]
    assert trial["status"] == "rejected"
    assert not trial["quality"]["passed"]
    assert "agreement" in trial["reason"]


def test_each_agreement_metric_must_reach_the_inclusive_threshold(
    task: _Task, monkeypatch: pytest.MonkeyPatch
) -> None:
    def agreement(_baseline: object, candidate: object) -> dict[str, list[float]]:
        return {"top1": [1.0], "ranked_top5": [0.94 if candidate == "fp16" else 0.95]}

    monkeypatch.setattr(task, "agreement", agreement, raising=False)
    result = task.run("fp16", "bf16", minimum=0.95)
    trial, winner = result["trials"]
    assert trial["status"] == "rejected"
    assert not trial["quality"]["passed"]
    assert "ranked_top5" in trial["reason"]
    assert "0.95" in trial["reason"]
    assert trial["quality"]["agreement"]["ranked_top5"] == pytest.approx(0.94)
    assert winner["quality"]["passed"]
    assert result["selected"] == "bf16"


@pytest.mark.parametrize("holdout", [{"top1": [1.0]}, {"top1": [1.0], "ranked_top5": [0.99]}])
def test_missing_or_lower_agreement_on_holdout_keeps_baseline(
    task: _Task, monkeypatch: pytest.MonkeyPatch, holdout: dict[str, list[float]]
) -> None:
    def agreement(_baseline: object, _candidate: object) -> dict[str, list[float]]:
        if task.prepared.count("fp16") > 1:
            return holdout
        return {"top1": [1.0], "ranked_top5": [1.0]}

    monkeypatch.setattr(task, "agreement", agreement, raising=False)
    result = task.run("fp16", "bf16", minimum=1.0)
    trial = result["holdout"]
    assert trial["status"] == "rejected"
    assert not trial["quality"]["passed"]
    assert "ranked_top5" in trial["reason"]
    assert result["selected"] is None
    assert task.prepared == ["baseline", "fp16", "bf16", "fp16"]


def test_rejected_fastest_trial_does_not_get_the_only_confirmation(
    task: _Task, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = task.score

    def score(batch: _Batch, output: object) -> dict[str, list[float]]:
        metrics = original(batch, output)
        if output == "fp16":
            metrics["precision"] = [0.4]
        return metrics

    monkeypatch.setattr(task, "score", score)
    result = task.run("fp16", "bf16", limit=0.1)
    fastest = result["trials"][0]
    assert fastest["timing"]["speedup"] > result["trials"][1]["timing"]["speedup"]
    assert fastest["status"] == "rejected"
    assert result["selected"] == "bf16"
    assert result["holdout"]["precision"] == "bf16"
    assert task.prepared == ["baseline", "fp16", "bf16", "bf16"]


def test_one_sample_per_id_for_agreement_and_metrics(
    task: _Task, monkeypatch: pytest.MonkeyPatch
) -> None:
    task.development[0] = ("a", "b", "c")
    original = task.score

    def score(batch: _Batch, output: object) -> dict[str, list[float]]:
        metrics = original(batch, output)
        if output == "fp16" and len(batch) > 1:
            metrics["accurate"] = [0.0] * len(batch)
        return metrics

    scored_count = 0

    def agreement(_baseline: object, _candidate: object) -> dict[str, list[float]]:
        nonlocal scored_count
        scored_count += 1
        return {"same_top1": [0.0] * 3 if scored_count == 1 else [1.0]}

    monkeypatch.setattr(task, "score", score)
    monkeypatch.setattr(task, "agreement", agreement, raising=False)
    result = task.run("fp16", limit=0.2, minimum=0.75)
    trial = result["trials"][0]
    assert trial["status"] == "rejected"
    assert trial["quality"]["samples"] == 8
    assert trial["quality"]["agreement"]["same_top1"] == 5 / 8
    assert trial["quality"]["metrics"]["accurate"]["loss"] == 3 / 8
    assert "loss" in trial["reason"]
    assert "same_top1" in trial["reason"]


def test_variable_baseline_does_not_favor_a_slower_candidate(task: _Task) -> None:
    prepare = task.prepare

    def change_load(precision: str) -> _Encoder:
        task.cost["baseline"] = 24 if precision == "bf16" else 8
        return prepare(precision)

    task.prepare = change_load
    result = task.run("bf16", "fp16")
    slow, fast = result["trials"]
    assert slow["timing"]["speedup"] > fast["timing"]["speedup"]
    assert result["selected"] == "fp16"


def test_finalist_profile_uses_development_after_confirmation(task: _Task) -> None:
    def capture(call: Callable[[], object]) -> dict[str, str]:
        assert task.scored[-1][1] == task.heldout[-1]
        assert call() == "fp16"
        assert task.calls[-1][1] == tuple(task.development[0])
        return {"sample": "winner"}

    result = search.run_search(
        task,
        ["fp16"],
        0.0,
        synchronize=task.synchronize,
        profile=task.profile,
        trace_finalist=capture,
    )
    assert result["holdout"]["profile"] == {"sample": "winner"}
    assert result["selected"] == "fp16"
