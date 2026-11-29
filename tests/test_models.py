"""analyze_model(): one worker, its latency statistics, and the peaks and Hub leads it adds."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from hotkernel.device import calibration
from hotkernel.models import analyze
from hotkernel.models.summary import render_summary
from hotkernel.runtime import interpreter, process

RMSNORM: dict[str, Any] = {"flops": 134217728, "bytes": 134217728}


def test_model_analysis_runs_in_one_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(interpreter, "python_or_error", lambda: "workload-python")
    calls = []
    shapes = {"name": "aten::rms_norm", "input_shapes": "[[32, 512]]", "device_time_us": 600}
    trace = {
        "kernels": [
            {
                "name": "void project_kernel(float*)",
                "pct": 100.0,
                "avg_us": 80.0,
                "device_time_us": 240.0,
            }
        ],
        "tensor_copy_calls": 1,
        "tensor_copy_time_us": 12,
        "estimated_flops_per_call": 1_652_000_000,
        "aten_ops": ["aten::rms_norm"],
        "ops": [shapes],
        "cpu_ops": [],
        "stages": [],
        "profiled_calls": 3,
        "total_kernel_time_us": 240.0,
        "cuda_events": 3,
    }

    def run(cmd: list[str], **_kwargs: object) -> dict[str, Any]:
        calls.append(cmd)
        result = {
            "device": {"name": "NVIDIA GeForce RTX 4090", "sm": "sm_89", "memory_mib": 24564},
            "peak_allocated_mib": 128.0,
            "samples_ms": [2, 3, 4],
            "roofline_assumptions": {"dtype": "bf16"},
            "profile": trace,
            "compile": {
                "correct": True,
                "eager_ms": [3.1, 3.2, 3.0],
                "compiled_ms": [2, 2, 2],
                "profile": {**trace, "aten_ops": []},
            },
        }
        return {
            "returncode": 0,
            "stdout": "HOTKERNEL_JSON " + json.dumps(result),
            "stderr": "",
            "wall_s": 3.5,
            "cmd": cmd,
        }

    monkeypatch.setattr(process, "run", run)
    report = analyze.analyze_model("target.py", n=3, try_compile=True, args=["--fixture"])

    assert len(calls) == 1
    assert calls[0][2:] == ["analyze", "target.py", "10", "3", "1", "--fixture"]
    assert report["latency"]["p50_ms"] == 3
    assert report["latency"]["p95_ms"] == 3.9
    assert report["roofline"]["compute_floor_for_profiled_ops_ms"] == pytest.approx(0.01)
    assert report["hub_candidates"][0]["operation"] == "rmsnorm"
    assert report["compile"]["comparison"]["verdict"] == "faster"
    assert "project_kernel" in report["next_checks"][0]
    assert "aten::copy_" in report["next_checks"][1]
    assert "4 us per model call" in report["next_checks"][1]
    assert report["roofline"]["throughput_at_p50"] == {
        "effective_tflops": 0.551,
        "pct_of_peak_tflops": 0.33,
    }
    summary = render_summary(report)
    assert "p50 3.000 ms  p95 3.900 ms" in summary
    assert "0.33% at model p50" in summary
    assert "project_kernel" in summary


def test_model_roofline_requires_explicit_traffic() -> None:
    report = analyze._model_roofline(
        "rtx4090", 0, {"dtype": "bf16", "flops": 0, "bytes": 1_008_000}
    )
    assert report["declared_workload"]["attainable_ms"] == pytest.approx(0.001)
    assert "compute_floor_for_profiled_ops_ms" not in report


def test_opaque_model_can_declare_flops_without_traffic() -> None:
    report = analyze._model_roofline(
        "rtx4090", 0, {"dtype": "fp16", "flops": 1_652_000_000}, p50_ms=0.1
    )
    assert report["work_per_call"]["flops_source"] == "declared"
    assert report["declared_workload"]["compute_floor_ms"] == pytest.approx(0.01)
    assert report["throughput_at_p50"] == {"effective_tflops": 16.52, "pct_of_peak_tflops": 10.0}


def test_unlisted_model_device_accepts_its_own_rates() -> None:
    assumptions = {
        "dtype": "bf16",
        "flops": 1_000_000_000,
        "bytes": 2_000_000,
        "peak_tflops": 50,
        "measured_mem_gbs": 200,
    }
    report = analyze._model_roofline("unlisted GPU", 1_000_000_000, assumptions, sm="sm_121")
    assert report["sm"] == "sm_121"
    assert report["device_peaks"] is None
    assert report["compute_floor_for_profiled_ops_ms"] == pytest.approx(0.02)
    assert report["declared_workload"]["attainable_ms_measured"] == pytest.approx(0.02)


def test_analyze_model_resolves_gb10_peaks(monkeypatch: pytest.MonkeyPatch, gb10: str) -> None:
    def worker(mode: str, *_: object, **__: object) -> dict[str, Any]:
        if mode == "calibrate":
            return {"uuid": gb10, "copy_gbs": 220.0, "bf16_tflops": 100.0}
        trace = {
            "kernels": [],
            "tensor_copy_calls": 0,
            "aten_ops": [],
            "estimated_flops_per_call": 2_000_000_000,
        }
        return {
            "device": {"name": "NVIDIA GB10", "sm": "sm_121", "uuid": gb10},
            "samples_ms": [2, 3, 4],
            "roofline_assumptions": {"dtype": "bf16", **RMSNORM},
            "profile": trace,
        }

    monkeypatch.setattr(interpreter, "run_torch_worker", worker)
    before = analyze.analyze_model("model.py", n=3)["roofline"]
    assert "error" not in before
    assert "Run calibrate()" in before["note"]
    assert "compute_floor_for_profiled_ops_ms" not in before
    assert (before["device_peaks"], before["sm"]) == (None, "sm_121")
    assert before["missing_peaks"] == ["peak_tflops", "mem_gbs"]

    calibration.calibrate()
    after = analyze.analyze_model("model.py", n=3)["roofline"]
    assert after["sources"]["peak_tflops_measured"] == "measured"
    assert Path(after["calibration_file"]).is_file()
    assert after["compute_floor_for_profiled_ops_ms_measured"] == pytest.approx(0.02)
    assert after["throughput_at_p50"]["pct_of_measured_tflops"] == pytest.approx(0.04)
    assert "pct_of_peak_tflops" not in after["throughput_at_p50"]
    assert after["declared_workload"]["attainable_ms_measured"] == pytest.approx(
        134217728 / 220e9 * 1e3, abs=1e-5
    )
