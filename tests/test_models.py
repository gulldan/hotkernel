"""analyze_model(): one worker, its latency statistics, and the peaks and Hub leads it adds."""

from __future__ import annotations

import importlib.util
import json
import types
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
    silu = {"target": "silu", "from_": "torch.nn.functional:silu", "shape": "32x512"}
    shapes = {
        "name": "aten::silu",
        "input_shapes": "[[32, 512]]",
        "device_time_us": 600,
        "new_target": {**silu, "dtype": "bf16", "extra": ["y:512"]},
    }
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
            "candidate": {
                "correct": True,
                "baseline_ms": [3.0, 3.1, 3.2],
                "candidate_ms": [3.1, 3.0, 3.2],
                "profile": {**trace, "aten_ops": []},
            },
            "compile": {
                "correct": True,
                "baseline_ms": [3.1, 3.2, 3.0],
                "candidate_ms": [2, 2, 2],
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
    assert report["candidate"]["comparison"]["verdict"] == "inconclusive"  # the whole model
    assert "baseline_ms" not in report["candidate"]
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
    assert (
        "  hotkernel new silu --from torch.nn.functional:silu --shape 32x512 --dtype bf16"
        " --extra y:512" in summary
    )
    assert "prepare_candidate()  inconclusive  (1x mean speedup of the model)" in summary
    assert "torch.compile  faster  (1.55x mean speedup of the model)" in summary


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


def test_hot_ops_get_new_target_arguments_only_when_shapes_suffice() -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("each offered op is tried once on the GPU")
    spec = importlib.util.spec_from_file_location("_hk_worker", interpreter._TORCH_RUNNER)
    assert spec is not None
    assert spec.loader is not None
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    bf16 = "c10::BFloat16"
    assert worker._new_target("aten::silu", [[4, 16]], [bf16], [None]) == {
        "target": "silu",
        "from_": "torch.nn.functional:silu",
        "shape": "4x16",
        "dtype": "bf16",
        "extra": [],
    }
    # nn.Linear without a bias: the trailing None is dropped, the weight becomes input y.
    linear = worker._new_target(
        "aten::linear", [[4, 16], [32, 16], []], [bf16, bf16, ""], [None, None, None]
    )
    assert linear is not None
    assert (linear["shape"], linear["extra"]) == ("4x16", ["y:32x16"])
    # A scalar argument (softmax's dim), mixed dtypes and a shape the op rejects: not offered.
    assert (
        worker._new_target("aten::softmax", [[4, 16], [], []], [bf16, "", ""], [None, -1]) is None
    )
    assert worker._new_target("aten::mul", [[4, 16], [4, 16]], [bf16, "float"], [None] * 2) is None
    assert worker._new_target("aten::matmul", [[4, 16], [4, 16]], [bf16, bf16], [None] * 2) is None


def test_hot_op_rows_find_their_call_in_the_raw_profiler_events(
    monkeypatch: pytest.MonkeyPatch,
    worker: Any,  # noqa: ANN401 -- the worker module
) -> None:
    def event(name: str, shapes: list[list[int]]) -> Any:  # noqa: ANN401 -- a Kineto event
        return types.SimpleNamespace(
            name=lambda: name,
            shapes=lambda: shapes,
            dtypes=lambda: ["c10::BFloat16"] * len(shapes),
            concrete_inputs=lambda: [None] * len(shapes),
        )

    calls = [
        event("aten::silu", [[4, 16]]),
        event("aten::silu", [[8, 16]]),
        event("aten::add_", [[4, 16], [4, 16]]),
    ]
    results = types.SimpleNamespace(events=lambda: calls)
    prof = types.SimpleNamespace(profiler=types.SimpleNamespace(kineto_results=results))
    seen = []

    def offer(name: str, shapes: list[Any], dtypes: list[str], values: list[Any]) -> Any:  # noqa: ANN401
        seen.append((name, shapes, dtypes, values))
        return {"target": name.removeprefix("aten::"), "shape": "x".join(map(str, shapes[0]))}

    monkeypatch.setattr(worker, "_new_target", offer)
    ops: list[dict[str, Any]] = [
        {"name": "aten::silu", "input_shapes": "[[4, 16]]"},
        {"name": "aten::silu", "input_shapes": "[[8, 16]]"},  # the same op at another shape
        {"name": "aten::add_", "input_shapes": "[[4, 16], [4, 16]]"},  # in place: not offered
        {"name": "aten::mm", "input_shapes": "[[4, 16], [16, 4]]"},  # no raw event
    ]
    worker._add_new_targets(prof, ops)
    assert [row.get("new_target", {}).get("target") for row in ops] == [
        "silu",
        "silu_8x16",
        None,
        None,
    ]
    assert seen[0] == ("aten::silu", [[4, 16]], ["c10::BFloat16"], [None])
    worker._add_new_targets(types.SimpleNamespace(), ops[3:])  # a profiler without raw events
    assert "new_target" not in ops[3]
