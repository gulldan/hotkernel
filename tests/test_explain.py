"""Saved measurements must lead to the same decisions without running any workload."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest

from hotkernel.cpu.summary import render_search_summary, summarize_search
from hotkernel.explain import explain_result

if TYPE_CHECKING:
    from pathlib import Path

Result = dict[str, Any]


@pytest.fixture(autouse=True)
def _no_execution(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_: object, **__: object) -> None:
        pytest.fail("Replaying a result must not start a workload")

    monkeypatch.setattr("subprocess.Popen", fail)
    monkeypatch.setattr("hotkernel.runtime.interpreter.run_torch_worker", fail)


def _replay(path: Path, data: Result) -> Result:
    raw = json.dumps(data)
    path.write_text(raw, encoding="utf-8")
    result = explain_result(str(path))
    assert path.read_text(encoding="utf-8") == raw
    return result


def _profile() -> Result:
    return {
        "cmd": ["taskset", "-c", "2", "energy", "asm"],
        "core": 2,
        "event": "cycles:u",
        "samples": 200,
        "hotspots": [{"symbol": "energy_asm", "dso": "energy", "samples": 70, "cycles_pct": 32}],
        "counters": {"cycles": 3200, "instructions": 4800, "branches": 20, "branch-misses": 1},
    }


@pytest.fixture
def search() -> Result:
    """Move the leading stage after a confirmed change."""
    return {
        "schema": 1,
        "plan": {"command": "energy {mode} {case}"},
        "baseline": {"mode": "portable"},
        "selected": {"mode": "asm"},
        "phase": "finished",
        "status": "confirmed",
        "trials": [{"screen": {"speedup": 1.75}}],
        "checks": [
            {"verdict": "faster", "speedup": ratio, "speedup_ci95": [1.1, 1.4]}
            for ratio in (1.2, 1.3, 1.25)
        ],
        "speedup": 1.25,
        "diagnostics": {
            "baseline": {"stages": {"sum_ms": 8, "read_ms": 2}},
            "candidate": {
                "stages": {"sum_ms": 1, "read_ms": 3, "frames": 800},
                "perf": _profile(),
            },
        },
    }


def test_search_replay_separates_stages_cycles_and_elapsed_time(
    tmp_path: Path, search: Result
) -> None:
    search["audit"] = {"verdict": "matched", "speedup": 1.15}
    for check, ms in zip(search["checks"], (10, 12, 11), strict=True):
        check.update(baseline={"median_ms": ms}, candidate={"median_ms": 9})
    result = _replay(tmp_path / "search.json", search)
    assert result["source"] == "search_cpu"
    assert result["summary"] == render_search_summary(summarize_search(search))
    assert result["holdout_median_ms"] == {"baseline": 11, "candidate": 9}
    assert [check["speedup_ci95"] for check in result["checks"]] == [[1.1, 1.4]] * 3
    assert result["speedup"] == 1.25
    assert "descriptive only" in result["summary"]
    diagnosis = result["diagnosis"]
    assert diagnosis["kind"] == "cpu_stage"
    assert "read_ms" in diagnosis["headline"]
    assert diagnosis["focus"]["candidate"]["stage"] == {"name": "read_ms", "ms": 3, "stage_pct": 75}
    assert diagnosis["focus"]["baseline"]["stage"]["stage_pct"] == 80
    assert "32% of sampled user-space cycles" in result["summary"]
    assert "energy_asm" in result["summary"]


@pytest.mark.parametrize("gate", ["audit", "holdout"])
def test_optimistic_ratio_without_confirmation_keeps_baseline(
    tmp_path: Path, search: Result, gate: str
) -> None:
    search["status"] = "unconfirmed"
    if gate == "audit":
        search["audit"] = {"verdict": "matched", "speedup": 1.0}
    else:
        search["checks"][0].update(verdict="inconclusive", speedup_ci95=[0.95, 1.5])
    result = _replay(tmp_path / "search.json", search)
    assert result["speedup"] > 1
    assert "Keep the baseline" in result["summary"]
    assert "sum_ms" in result["diagnosis"]["headline"]
    assert "sum_ms" in result["diagnosis"]["next_step"]


def test_unfinished_search_only_requests_another_read(tmp_path: Path, search: Result) -> None:
    search.update(status="running", phase="confirm", checks=search["checks"][:1], diagnostics={})
    del search["speedup"]
    result = _replay(tmp_path / "search.json", search)
    assert result["diagnosis"]["next_tool"] == "explain_result"
    assert "confirm" in result["summary"]
    assert "speedup" not in result
    assert len(result["checks"]) == 1


@pytest.mark.parametrize(
    ("failure", "reason"),
    [
        ({"status": "rejected", "checks": [{"error": "candidate timeout"}]}, "candidate timeout"),
        (
            {"status": "rejected", "audit": {"verdict": "incorrect", "reason": "output mismatch"}},
            "output mismatch",
        ),
        ({"status": "error", "error": "baseline changed", "checks": []}, "baseline changed"),
    ],
)
def test_stopped_search_keeps_the_reason(
    tmp_path: Path, search: Result, failure: Result, reason: str
) -> None:
    search.update(failure)
    del search["speedup"]
    result = _replay(tmp_path / "search.json", search)
    assert reason in result["diagnosis"]["limitations"]
    assert reason in result["summary"]
    assert "Keep the baseline" in result["summary"]
    assert "speedup" not in result


def test_stage_error_falls_back_to_perf_then_unknown(tmp_path: Path, search: Result) -> None:
    candidate = search["diagnostics"]["candidate"]
    candidate["stages"] = {"error": "missing stage data"}
    candidate["perf"]["samples"] = 1
    candidate["perf"]["hotspots"][0].update(samples=1, cycles_pct=100)
    result = _replay(tmp_path / "search.json", search)
    assert result["diagnosis"]["kind"] == "cpu_function"
    assert "energy_asm" in result["diagnosis"]["headline"]
    assert "missing stage data" in result["summary"]
    assert "One sample" in result["summary"]
    assert result["diagnosis"]["next_tool"] == "profile_cpu"
    candidate["perf"] = {"error": "perf unavailable"}
    result = _replay(tmp_path / "search.json", search)
    assert result["diagnosis"]["kind"] == "unknown"
    assert "perf unavailable" in result["summary"]
    assert result["status"] == "confirmed"


def test_profile_replay_recomputes_diagnosis(tmp_path: Path) -> None:
    data = _profile()
    data["diagnosis"] = {"headline": "stale finding"}
    result = _replay(tmp_path / "profile.json", data)
    assert result["source"] == "profile_cpu"
    assert result["diagnosis"]["hotspot"] == data["hotspots"][0]
    assert "stale finding" not in result["summary"]


@pytest.mark.parametrize(
    ("verdict", "ratio", "interval", "advice"),
    [
        ("faster", 1.25, [1.2, 1.3], "Repeat twice"),
        ("inconclusive", 1.05, [0.99, 1.1], "Keep the baseline"),
    ],
)
def test_verify_replay_preserves_uncertainty(
    tmp_path: Path, verdict: str, ratio: float, interval: list[float], advice: str
) -> None:
    data = {
        "pairs_requested": 16,
        "cpu": {"core": 2},
        "baseline": {"median_ms": 25},
        "candidate": {"median_ms": 25 / ratio},
        "output": {"bytes": 8000},
        "speedup": ratio,
        "speedup_ci95": interval,
        "verdict": verdict,
    }
    result = _replay(tmp_path / "verify.json", data)
    assert result["source"] == "verify_cpu"
    assert result["verdict"] == verdict
    assert result["speedup_ci95"] == interval
    assert f"{interval[0]:.3f} to {interval[1]:.3f}" in result["summary"]
    assert "8000 bytes" in result["summary"]
    assert advice in result["summary"]


def test_verify_output_mismatch_has_no_ratio(tmp_path: Path) -> None:
    data = {"pairs_requested": 6, "cpu": {}, "verdict": "incorrect", "reason": "stdout differs"}
    result = _replay(tmp_path / "verify.json", data)
    assert "stdout differs" in result["summary"]
    assert "Keep the baseline" in result["summary"]
    assert "matched" not in result["summary"]


@pytest.mark.parametrize(
    "fields", [{"pairs_requested": 6, "cpu": {"core": 2}}, {"event": "cycles:u"}]
)
def test_replay_keeps_execution_errors(tmp_path: Path, fields: Result) -> None:
    result = _replay(tmp_path / "failure.json", {**fields, "error": "timed out after 1s"})
    assert "timed out after 1s" in result["error"]
    assert "verdict" not in result


def test_replay_model_without_loading_script(tmp_path: Path) -> None:
    script = tmp_path / "unavailable.py"
    script.write_text("raise AssertionError('unexpected import')")
    data = {
        "script": str(script),
        "device": {"name": "RTX"},
        "latency": {"p50_ms": 3, "p95_ms": 4, "n": 12},
        "profile": {"kernels": [{"name": "project", "device_time_us": 8}]},
        "candidate": {"comparison": {"verdict": "inconclusive", "speedup": 1.02}},
        "compile": {"error": "output mismatch"},
        "diagnosis": {"headline": "stale finding"},
    }
    result = _replay(tmp_path / "analyze.json", data)
    assert result["source"] == "analyze_model"
    assert "p50 3 ms" in result["summary"]
    assert "inconclusive" in result["summary"]
    assert "output mismatch" in result["summary"]
    assert "project" in result["diagnosis"]["headline"]


@pytest.mark.parametrize(
    "raw",
    [
        b"{",
        b"\xff",
        b"[]",
        b"{}",
        b'{"schema":1,"plan":{},"trials":[]}',
        b'{"profile":0,"latency":{}}',
    ],
)
def test_incomplete_or_unknown_files_return_errors(tmp_path: Path, raw: bytes) -> None:
    path = tmp_path / "data.json"
    path.write_bytes(raw)
    assert "error" in explain_result(str(path))


def test_missing_file(tmp_path: Path) -> None:
    assert "error" in explain_result(str(tmp_path / "missing.json"))
