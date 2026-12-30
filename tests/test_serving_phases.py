"""Adaptive serving separates client wait from engine and kernel timing."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from hotkernel.report import render_report
from hotkernel.report.serving import validate_serving
from hotkernel.serving.measurement import measure, phase_metrics, valid_projections, verdict
from hotkernel.serving.plan import Search, read_workload
from hotkernel.serving.prefix import prefix_budget
from hotkernel.serving.runner import Runner
from hotkernel.serving.summary import describe_serving

if TYPE_CHECKING:
    from pathlib import Path

    from hotkernel.serving.plan import Trial

Record = dict[str, Any]
_WORK = read_workload(
    b'{"eos":7,"queries":[{"id":"q","prompt":[11,12],"limit":3}]}', 128, 1, offline=True
)


def _measure(gaps: list[int] | None) -> Record:
    short = {"id": "q", "first": 10, "elapsed": 10, "ids": [7], "gaps_ms": []}
    long = {"id": "q", "first": 20, "elapsed": 140, "ids": [2, 3, 7], "gaps_ms": gaps}
    runs = [{"wall": 0.2, "samples": [row]} for row in (short, long)]
    return measure({"runs": runs}, _WORK, None, repeats=2, concurrency=1)[0]


@pytest.mark.parametrize("gaps", [[40, 75], None])
def test_phase_means_use_pooled_request_time(gaps: list[int] | None) -> None:
    stats = _measure(gaps)
    assert phase_metrics(stats["metrics"]) == pytest.approx(
        {
            "requests": 2,
            "ttft_mean_ms": 15,
            "first_share": 0.2,
            "decode_mean_ms": 60,
            "decode_share": 0.8,
            "intervals": 2,
            "measured_gaps": 0 if gaps is None else 2,
        }
    )
    first = phase_metrics(stats["rounds"][0])
    assert first["intervals"] == first["measured_gaps"] == 0
    assert first["decode_mean_ms"] == first["decode_share"] == 0
    assert first["ttft_mean_ms"] == 10
    assert phase_metrics(stats["rounds"][1])["decode_mean_ms"] == pytest.approx(120)


def test_architecture_evidence_only_belongs_to_adaptive_runs() -> None:
    data = {
        "kind": "serving",
        "experiment": "analysis",
        "status": "observed",
        "selected": None,
        "requests": 1,
        "workload_sha256": _WORK.digest,
        "prefix": prefix_budget(_WORK),
        "context": _WORK.context_stats(),
        "trials": [],
    }
    validate_serving(data)
    with pytest.raises(ValueError, match="inconsistent"):
        validate_serving(data | {"architecture": {"gpu": "unverified"}})


def test_prefill_requires_at_least_one_larger_projection_layout() -> None:
    counts = {"eligible_layers": 11, "launched_shapes": 3}
    assert valid_projections(counts)
    assert not valid_projections(counts, prefill=True)
    for n in (1, 3):
        assert valid_projections(counts | {"prefill_shapes": n}, prefill=True)


@pytest.mark.parametrize("value", [None, False, True, 1.0, "1", -1, 0, 4])
def test_invalid_prefill_evidence_even_on_unspecified_path(value: object) -> None:
    counts = {"eligible_layers": 11, "launched_shapes": 3, "prefill_shapes": value}
    assert not valid_projections(counts)
    assert not valid_projections(counts, prefill=True)


def _adaptive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str = "",
    *,
    first_ms: tuple[int, int, int, int] | None = None,
) -> Record:
    search = Search(
        ("vllm",),
        1,
        2,
        128,
        0.2,
        1.03,
        30,
        experiment="adaptive",
        replay="invariant",
        require_faster_ttft=first_ms is not None,
    )
    runner = Runner(tmp_path, _WORK, search, tmp_path)
    device = {"cuda": True, "sm": 80, "sms": 32, "shared_bytes": 65536, "l2_bytes": 4194304}
    control = search.trials(_WORK)[0]
    seen = set()

    def capture(trial: Trial, index: int) -> Record:
        baseline = trial == control
        again = trial.name in seen
        seen.add(trial.name)
        if (not baseline and (failure == "all" or (index > 1 and not again))) or (
            again and failure == ("recheck" if baseline else "restart")
        ):
            msg = "Engine unavailable"
            raise ValueError(msg)
        wall = 0.2 if baseline or (again and failure == "slow") else 0.1
        token = 8 if again and not baseline and failure == "drift" else 9
        first = 10 if first_ms is None else first_ms[(0 if baseline else 2) + int(again)]
        sample = {"id": "q", "first": first, "elapsed": 50, "ids": [token, 7]}
        run = {"wall": wall, "samples": [sample], "peak": 1}
        return {
            "version": "test",
            "torch": "test",
            "gpu": "Test GPU",
            "runtime": {"device": device, "qk_rope_fusion": False},
            "runs": [run, run],
        }

    monkeypatch.setattr(runner, "capture", capture)
    result = runner.run()
    validate_serving(result)
    return result


@pytest.mark.parametrize(
    ("timings", "failures"),
    [
        ((10, 8, 10, 7), ["ttft"]),
        ((10, 8, 12, 7), ["ttft"]),
        ((10, 8, 8, 7), ["recheck_ttft"]),
        ((10, 8, 7, 9), ["restart"]),
        ((10, 8, 7, 6), []),
    ],
)
def test_require_faster_first_token_on_each_launch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    timings: tuple[int, int, int, int],
    failures: list[str],
) -> None:
    result = _adaptive(tmp_path, monkeypatch, first_ms=timings)
    assert result["require_faster_ttft"] is True
    described = describe_serving(result)
    comparison = described["diagnosis"]["comparison"]
    assert comparison["failed_checks"] == failures
    assert "Lower first-token p95 required" in described["summary"]
    assert comparison["ttft_p95_ms"] == timings[2]
    if failures:
        assert result["selected"] is None
        assert "First-token p95" in result["trials"][1]["reason"]
        with pytest.raises(ValueError, match="inconsistent"):
            validate_serving(result | {"require_faster_ttft": False})
    else:
        assert result["selected"] == comparison["name"]
        assert comparison["restart"]["ttft_p95_ms"] == timings[3]
        assert "restart 6.00 ms" in described["summary"]
    assert "report" in render_report([result], str(tmp_path / "first-token.html"))


def test_legacy_first_token_policy_and_invalid_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = _adaptive(tmp_path, monkeypatch)
    assert result.pop("require_faster_ttft") is False
    validate_serving(result)
    assert result["selected"] is not None
    for flag in [True, 0, "false", None]:
        with pytest.raises(ValueError, match="inconsistent"):
            validate_serving(result | {"require_faster_ttft": flag})


@pytest.mark.parametrize("failure", ["all", "recheck", "restart", "slow", "drift"])
def test_adaptive_report_without_a_winner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    result = _adaptive(tmp_path, monkeypatch, failure)
    assert result["status"] == "keep_baseline"
    assert result["selected"] is None
    assert "report" in render_report([result], str(tmp_path / "replay.html"))
    if failure != "all":
        assert result["trials"][1]["status"] == "rejected"
        diagnosis = describe_serving(result)["diagnosis"]
        expected = "recheck_failed" if failure == "recheck" else "restart"
        assert diagnosis["comparison"]["failed_checks"] == [expected]


@pytest.mark.parametrize("slower", ["trial", "verification", "recheck"])
def test_tiered_queue_cannot_hide_a_long_prompt_regression(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, slower: str
) -> None:
    result = _adaptive(tmp_path, monkeypatch, first_ms=(20, 20, 10, 10))
    base, trial = result["trials"][:2]
    trial["settings"]["additional_config"] = {"hotkernel_queue_policy": "tiered"}
    for row in (base, base["recheck"], trial, trial["verification"]):
        row["long_prompts"] = {"input_min": 80, "prompts": 2, "ttft_p95_by_pass_ms": [12, 18]}
    verdict(trial, base, result["min_speedup"], require_faster_ttft=True)
    assert trial["status"] == "confirmed"
    if slower == "recheck":
        base["recheck"]["long_prompts"]["ttft_p95_by_pass_ms"] = [10, 14]
    else:
        row = trial if slower == "trial" else trial["verification"]
        row["long_prompts"]["ttft_p95_by_pass_ms"] = [19, 25]
    verdict(trial, base, result["min_speedup"], require_faster_ttft=True)
    assert trial["status"] == "rejected"
    assert "Long-prompt" in trial["reason"]
    verdict(trial, base, result["min_speedup"])
    assert trial["status"] == "confirmed"


@pytest.mark.parametrize("component", ["recheck", "verification"])
def test_adaptive_requires_response_fingerprints_after_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, component: str
) -> None:
    result = _adaptive(tmp_path, monkeypatch)
    baseline, candidate = result["trials"][:2]
    assert result["selected"] == candidate["name"]
    replay = (baseline if component == "recheck" else candidate)[component]
    del replay["quality"]["output_sha256"]
    with pytest.raises(ValueError, match="inconsistent"):
        validate_serving(result)
    replay["quality"]["output_sha256"] = ["f" * 64] * result["repeats"]
    with pytest.raises(ValueError, match="inconsistent"):
        validate_serving(result)
    verdict(candidate, baseline, result["min_speedup"])
    assert candidate["status"] == "rejected"


def test_saved_selection_cannot_override_a_failed_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = _adaptive(tmp_path, monkeypatch, "drift")
    baseline, candidate = result["trials"][:2]
    verification = candidate.pop("verification")
    verdict(candidate, baseline, result["min_speedup"])
    assert candidate["status"] == "confirmed"
    candidate["verification"] = verification
    result["architecture"]["trials"][1]["status"] = "confirmed"
    result.update(status="confirmed", selected=candidate["name"])
    with pytest.raises(ValueError, match="inconsistent"):
        validate_serving(result)
