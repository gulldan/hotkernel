import json
from typing import Any

import pytest

from hotkernel import server
from hotkernel.models import analyze
from hotkernel.runtime import interpreter, process


def test_model_analysis_runs_in_one_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(interpreter, "python_or_error", lambda: "workload-python")
    calls = []
    shapes = {"name": "aten::rms_norm", "input_shapes": "[[32, 512]]"}
    trace = {
        "kernels": [{"name": "void project_kernel(float*)"}],
        "tensor_copy_calls": 1,
        "estimated_flops_per_call": 1_652_000_000,
        "aten_ops": ["aten::rms_norm"],
        "ops": [shapes],
    }

    def run(cmd: list[str], **_kwargs: object) -> dict[str, Any]:
        calls.append(cmd)
        result = {
            "device": {"name": "NVIDIA GeForce RTX 4090"},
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
    report = server.analyze_model("target.py", n=3, try_compile=True, args=["--fixture"])

    assert len(calls) == 1
    assert calls[0][2:] == ["analyze", "target.py", "10", "3", "1", "--fixture"]
    assert report["latency"]["p50_ms"] == 3
    assert report["latency"]["p95_ms"] == 3.9
    assert report["roofline"]["compute_floor_for_profiled_ops_ms"] == pytest.approx(0.01)
    assert report["hub_candidates"][0]["operation"] == "rmsnorm"
    assert report["compile"]["comparison"]["verdict"] == "faster"
    assert "aten::copy_" in report["next_checks"][0]


def test_model_roofline_requires_explicit_traffic() -> None:
    report = analyze._model_roofline(
        "rtx4090", 0, {"dtype": "bf16", "flops": 0, "bytes": 1_008_000}
    )
    assert report["declared_workload"]["attainable_ms"] == pytest.approx(0.001)
    assert "compute_floor_for_profiled_ops_ms" not in report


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
