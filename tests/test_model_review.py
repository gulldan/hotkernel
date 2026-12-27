"""Link model recommendations to measured work, including during offline replay."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from hotkernel.explain import explain_result
from hotkernel.models.diagnosis import diagnose_model
from hotkernel.models.locations import attach_locations, stage_locations
from hotkernel.models.review import _copies, _gpu_matches, _paired_samples, model_review
from hotkernel.report import report_results


def _trace() -> dict[str, Any]:
    return {
        "profiled_calls": 2,
        "cuda_events": 16,
        "n_kernels": 4,
        "kernels": [{"name": "[CUDA memcpy DtoH]", "calls": 2, "device_time_us": 45}],
        "host_copies": {
            "HtoD": {"calls": 4, "device_time_us": 28},
            "DtoH": {"calls": 5, "device_time_us": 60},
        },
        "cpu_stages": [
            {
                "name": "preprocess",
                "cpu_time_us": 120,
                "device_time_us": 0,
                "operations": ["to", "sub_", "mul_"],
            },
            {
                "name": "postprocess",
                "cpu_time_us": 80,
                "device_time_us": 0,
                "operations": ["argmax"],
            },
        ],
    }


def _trial(verdict: str = "faster") -> dict[str, Any]:
    return {
        "correct": True,
        "comparison": {"verdict": verdict, "baseline_all_ok": True, "candidate_all_ok": True},
        "profile": {
            "profiled_calls": 3,
            "cuda_events": 12,
            "kernels": [{"name": "normalize", "calls": 3, "device_time_us": 50}],
            "cpu_stages": [
                {"name": "normalize", "gpu_operations": ["sub_", "mul_"], "device_time_us": 50}
            ],
            "host_copies": {"DtoH": {"calls": 3, "device_time_us": 6}},
        },
    }


def test_worker_counts_all_host_copies_before_rounding_and_limiting_rows(
    worker: Any,  # noqa: ANN401 -- stand-in torch worker
) -> None:
    def event(key: str, count: int, us: float) -> SimpleNamespace:
        return SimpleNamespace(key=key, device_type="CUDA", count=count, device_time_total=us)

    worker.torch.__version__ = "test"
    prof = worker.profile.return_value.__enter__.return_value
    prof.profiler = None
    prof.key_averages.return_value = [
        event("gemm", 2, 140),
        event("[CUDA memcpy HtoD]", 2, 4.25),
        event("Memcpy HtoD (Pinned -> Device)", 4, 3.25),
        event("Memcpy DtoH", 2, 6),
        event("Memcpy DtoD", 1, 10),
        event("Memcpy", 1, 5),
        event("Memcpy DtoH", 2, 0),
    ]
    trace = worker._collect_trace(lambda: None, top=1, steps=2, model=True)
    assert [row["name"] for row in trace["kernels"]] == ["gemm"]
    assert trace["host_copies"] == {
        "HtoD": {"calls": 6, "device_time_us": 7.5},
        "DtoH": {"calls": 2, "device_time_us": 6},
    }


def test_only_a_complete_legacy_ranking_can_supply_copy_totals() -> None:
    trace = _trace()
    del trace["host_copies"]
    assert not _copies(trace)
    trace["kernels"].extend(
        [
            {"name": "Memcpy DtoH (Device -> Pageable)", "device_time_us": 15, "calls": 3},
            {"name": "Memcpy DtoD", "device_time_us": 8, "calls": 1},
            {"name": "Memcpy", "device_time_us": 7, "calls": 1},
        ]
    )
    assert _copies(trace) == {
        "DtoH": {"direction": "GPU → CPU", "copies_per_call": 2.5, "us_per_call": 30}
    }
    del trace["kernels"][1]["calls"]
    assert not _copies(trace)


@pytest.mark.parametrize("value", [0, -1, False, math.nan, math.inf, "2", None])
def test_invalid_counts_or_times_do_not_become_copy_evidence(value: object) -> None:
    trace = _trace()
    assert not _copies({**trace, "profiled_calls": value})
    trace["host_copies"]["DtoH"]["calls"] = value
    trace["host_copies"]["HtoD"]["device_time_us"] = value
    assert not _copies(trace)


def test_only_unique_literal_annotations_in_the_observed_trace_get_source_lines(
    tmp_path: Path,
) -> None:
    script = tmp_path / "workflow.py"
    script.write_text(
        "raise AssertionError('never execute this script')\n"
        "with torch.profiler.record_function('preprocess'): pass\n"
        "with record_function('classify'): pass\n"
        "with record_function('postprocess'): pass\n"
        "with record_function('postprocess'): pass\n"
        "with record_function(stage): pass\n"
        "with record_function('unused'): pass\n"
        "with something_else('preprocess'): pass\n"
    )
    trace = _trace()
    trace["scalar_reads"] = [{"name": "classify"}]
    attach_locations(trace, stage_locations(script.name, str(tmp_path)))
    assert trace["stage_locations"] == {
        "preprocess": {"file": script.name, "line": 2},
        "classify": {"file": script.name, "line": 3},
    }
    script.write_text("with record_function(")
    assert not stage_locations(str(script), None)
    script.unlink()
    assert not stage_locations(str(script), None)


def test_replay_uses_embedded_lines_without_accessing_the_script(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = tmp_path / "model.py"
    script.write_text("with record_function('postprocess'): pass\n")
    location = {"file": str(script), "line": 42}
    trace = _trace()
    trace["stage_locations"] = {"postprocess": location}
    data = {
        "device": {"name": "GPU"},
        "script": str(script),
        "latency": {"p50_ms": 2, "p95_ms": 3, "n": 5},
        "profile": trace,
    }
    saved, html = tmp_path / "model.json", tmp_path / "report.html"
    saved.write_text(json.dumps(data))

    def guard(path: Path) -> str:
        if path == script:
            pytest.fail("Replaying a saved result accessed a workload path")
        return str(path)

    monkeypatch.setattr(Path, "__fspath__", guard)
    diagnosis = explain_result(str(saved))["diagnosis"]
    post, pre = diagnosis["pipeline"]
    assert diagnosis["recommendation"] == post
    assert post["location"] == location
    assert "location" not in pre
    assert post["model_copy"] == {
        "direction": "GPU → CPU",
        "us_per_call": 30,
        "copies_per_call": 2.5,
    }
    assert pre["model_copy"]["us_per_call"] == 14
    report = report_results([str(saved)], str(html))
    assert report.get("workloads") == 1, report
    metadata = html.read_text().partition("const modelViews = ")[2]
    (view,), _ = json.JSONDecoder().raw_decode(metadata)
    assert view["pipeline"] == diagnosis["pipeline"]
    assert view["recommendation"] == post


def test_copy_diagnosis_uses_short_name_when_the_raw_symbol_is_missing() -> None:
    trace = _trace()
    lead = trace["kernels"][0]
    lead["short_name"] = lead.pop("name")
    trace["stage_locations"] = None
    result = diagnose_model({"profile": trace})
    assert result["kind"] == "cuda_copy"
    assert "DtoH" in result["headline"]
    assert result["recommendation"]["kind"] == "postprocess"
    assert "location" not in result["recommendation"]


def test_unnamed_cuda_event_is_not_a_known_hotspot() -> None:
    trace = {"kernels": [{"calls": 1, "device_time_us": 32}], "profiled_calls": 1, "n_kernels": 1}
    result = diagnose_model({"profile": trace})
    assert result["kind"] == "unknown"
    assert result["hotspot"] is None
    assert not _copies(trace)


def test_gpu_matches_require_related_ops_in_one_timed_gpu_stage() -> None:
    ideas = [
        {"kind": "preprocess", "operations": ["to", "sub_", "mul_"]},
        {"kind": "postprocess", "operations": ["view", "copy_", "contiguous"]},
    ]
    rows = [
        {"name": "cpu", "device_time_us": 1, "operations": ["sub_", "mul_"]},
        {"name": "missing", "device_time_us": 0, "gpu_operations": ["sub_", "mul_"]},
        {"name": "offset", "device_time_us": 2, "gpu_operations": ["sub_"]},
        {"name": "scale", "device_time_us": 3, "gpu_operations": ["mul_"]},
    ]
    assert not _gpu_matches(ideas, {"cpu_stages": rows})
    rows.append({"name": "normalize", "device_time_us": 4, "gpu_operations": ["sub_", "mul_"]})
    assert _gpu_matches(ideas, {"cpu_stages": rows}) == [
        {
            "kind": "preprocess",
            "stage": "normalize",
            "operations": ["sub_", "mul_"],
            "source_stage": None,
        }
    ]


def test_trials_compare_shared_directions_per_call_and_keep_independent_next_steps() -> None:
    baseline = _trace()
    candidate = _trial()
    candidate["profile"]["cpu_stages"].append(baseline["cpu_stages"][1])
    compiled = _trial("slower")
    result = model_review({"profile": baseline, "candidate": candidate, "compile": compiled})
    assert len(result["pipeline"]) == 2
    assert "recommendation" not in result
    trial = result["trials"]["candidate"]
    assert trial["cuda_events_per_call"] == {"before": 8, "after": 4}
    (copy,) = trial["copies"]
    assert copy["direction"] == "GPU → CPU"
    assert copy["before"] == result["pipeline"][0]["model_copy"]
    assert copy["after"] == {"direction": "GPU → CPU", "us_per_call": 2, "copies_per_call": 1}
    assert trial["gpu_matches"][0]["stage"] == "normalize"
    (remaining,) = trial["remaining"]
    assert remaining["kind"] == "postprocess"
    assert remaining["model_copy"] == copy["after"]
    assert trial["next_check"] == remaining["change"]
    assert "Keep the baseline" in result["trials"]["compile"]["next_check"]


@pytest.mark.parametrize(
    ("lead", "expected"),
    [("Memcpy HtoD", "upload"), ("Memcpy DtoH", "Downloads"), ("gemm", "tail latency")],
)
def test_follow_up_uses_the_trial_hotspot_without_assuming_missing_copies_are_zero(
    lead: str, expected: str
) -> None:
    trial = _trial()
    trace = trial["profile"]
    del trace["host_copies"], trace["cuda_events"]
    trace["kernels"][0]["name"] = lead
    result = model_review(
        {"profile": _trace(), "compile": {"error": "mismatch"}, "candidate": trial}
    )
    assert set(result["trials"]) == {"candidate"}
    review = result["trials"]["candidate"]
    assert review["copies"] == []
    assert "cuda_events_per_call" not in review
    assert expected in review["next_check"]


def test_saved_time_uses_paired_differences_and_preserves_the_mean_verdict() -> None:
    trial = _trial("inconclusive")
    trial["comparison"].update(
        baseline={"samples_ms": [100, 10, 20, 5, 12, 20, 10, 50, 60, 25]},
        candidate={"samples_ms": [90, 9, 13, 6, 12, 17, 8, 44, 56, 20]},
    )
    review = model_review({"profile": _trace(), "candidate": trial})["trials"]["candidate"]
    assert review["pairs"] == 10
    assert review["faster_pairs"] == 8
    assert review["median_saved_ms"] == 3.5
    assert review["median_saved_ci95_ms"] == [0, 7]
    assert review["verdict"] == "inconclusive"
    assert "Fewer CUDA events" in review["next_check"]


@pytest.mark.parametrize("n", [2, 5, 6, 1000, 1001])
def test_interval_needs_a_supported_pair_count(n: int) -> None:
    pair = {"baseline": {"samples_ms": [2] * n}, "candidate": {"samples_ms": [3] * n}}
    stats = _paired_samples(pair)
    assert stats["median_saved_ms"] == -1
    assert stats["faster_pairs"] == 0
    assert stats.get("median_saved_ci95_ms") == ([-1, -1] if 6 <= n <= 1000 else None)


@pytest.mark.parametrize("samples", [None, [1], [1, 2, 3], [1, 0], [False, 3], [math.nan, 2]])
def test_bad_pairs_are_never_truncated_or_filtered(samples: object) -> None:
    assert not _paired_samples(
        {"baseline": {"samples_ms": [1, 2]}, "candidate": {"samples_ms": samples}}
    )


@pytest.mark.parametrize(
    ("trial_changes", "pair_changes"),
    [
        ({"error": "output mismatch"}, {}),
        ({"correct": False}, {}),
        ({"correct": 1}, {}),
        ({"profile": None}, {}),
        ({}, {"verdict": "invalid"}),
        ({}, {"baseline_all_ok": False}),
        ({}, {"candidate_all_ok": False}),
        ({}, {"contract_mismatch": ["dtype"]}),
        ({}, {"stream_escape": ["candidate"]}),
    ],
)
def test_failed_trials_do_not_overrule_baseline_evidence(
    trial_changes: dict[str, object], pair_changes: dict[str, object]
) -> None:
    trial = _trial()
    trial.update(trial_changes)
    trial["comparison"].update(pair_changes)
    review = model_review({"profile": _trace(), "candidate": trial})
    assert "trials" not in review
    assert review["recommendation"] == review["pipeline"][0]
