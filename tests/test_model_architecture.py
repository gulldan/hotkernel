"""The GPU on which a workload ran determines both live search and offline advice."""

from __future__ import annotations

import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, Mock

import pytest

from hotkernel.device import arch, info
from hotkernel.models.diagnosis import diagnose_model
from hotkernel.suggestions import suggest_optimizations
from hotkernel.terminal import render_terminal

_ALL = ["fp32", "fp16", "fp8", "int8"]
_NO_FP8 = ["fp32", "fp16", "int8"]
_WORKER = Path(__file__).resolve().parents[1] / "src/hotkernel/workers/torch_runner.py"


@pytest.mark.parametrize(
    ("sm", "family", "formats"),
    [
        ("7.5", "Turing", _NO_FP8),
        ("sm_80", "Ampere", _NO_FP8),
        ("sm_86", "Ampere", _NO_FP8),
        ("sm_87", "Ampere", _NO_FP8),
        ("8.9", "Ada", _ALL),
        ("sm_90a", "Hopper", _ALL),
        ("sm_100f", "Blackwell", _ALL),
        ("sm_103a", "Blackwell", ["fp32", "fp16", "fp8"]),
        ("12.0", "Blackwell", _ALL),
        ("sm_121", "Blackwell", _ALL),
        ("sm_110", None, ["fp32"]),
        ("sm_89aa", None, ["fp32"]),
        (None, None, ["fp32"]),
    ],
)
def test_search_uses_only_documented_native_formats(
    sm: str | None, family: str | None, formats: list[str]
) -> None:
    plan = arch.precision_plan(sm)
    assert plan["family"] == family
    assert plan["suggested"] == formats
    assert plan["native"] == formats[1:]
    assert {s["precision"] for s in plan["skipped"] if s["reason"]} == set(_ALL) - set(formats)


def test_compensation_is_an_opt_in_algorithm_not_a_native_dtype() -> None:
    assert "fp16x3" not in arch.precision_plan("sm_89")["suggested"]
    assert "fp16x3" not in arch.precision_plan("sm_110", compensated=True)["suggested"]
    plan = arch.precision_plan("sm_89", compensated=True)
    assert plan["native"] == ["fp16", "fp8", "int8"]
    assert plan["suggested"] == [*_ALL, "fp16x3"]


@pytest.mark.parametrize("override", [None, ["int8", "fp8"], ["fp16x3"]])
def test_search_reads_active_gpu_after_preparation_and_honors_user_selection(
    monkeypatch: pytest.MonkeyPatch, override: list[str] | None
) -> None:
    torch = MagicMock()
    torch.__version__ = "test"
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch.profiler", torch.profiler)
    torch.cuda.current_device.return_value = 0
    torch.cuda.get_device_properties.return_value = SimpleNamespace(
        major=8, minor=6, name="RTX 3090", total_memory=2**34, uuid="test"
    )
    worker = runpy.run_path(str(_WORKER))
    search = Mock(return_value={})
    run = runpy.run_path

    def prepare() -> object:
        torch.cuda.current_device.return_value = 1
        return SimpleNamespace(compensated_fp16=True)

    def load(path: str) -> dict[str, Any]:
        if path == "workload.py":
            return {"prepare_optimization": prepare}
        if Path(path).name == "precision_search.py":
            return {"run_search": search}
        return run(path)

    monkeypatch.setattr(runpy, "run_path", load)
    report = worker["_optimize"]("workload.py", 8, {"precisions": override})
    torch.cuda.get_device_properties.assert_called_once_with(1)
    assert report["device"]["sm"] == "sm_86"
    assert search.call_args.kwargs["precisions"] == (override or [*_NO_FP8, "fp16x3"])


def _model(device: dict[str, Any], event: str = "ampere_sgemm") -> dict[str, Any]:
    return {
        "device": {"name": "GPU", **device},
        "latency": {"n": 20, "p50_ms": 2, "p95_ms": 3},
        "profile": {"profiled_calls": 2, "kernels": [{"name": event, "device_time_us": 68}]},
    }


@pytest.mark.parametrize(
    "device",
    [
        {"sm": "sm_89", "capability": [8, 6]},
        {"name": "RTX 3090", "sm": "sm_89"},
        {"sm": "sm_110"},
        {"sm": "sm_89", "capability": [8]},
        {"index": 0},
    ],
)
def test_insufficient_or_inconsistent_metadata_gives_no_format_advice(
    device: dict[str, Any],
) -> None:
    assert "recommendation" not in diagnose_model(_model(device))


@pytest.mark.parametrize("event", ["Memcpy HtoD", "reduce", "gemv", "nccl_gemm"])
def test_precision_advice_requires_a_matching_hotspot(event: str) -> None:
    assert "recommendation" not in diagnose_model(_model({"sm": "sm_89"}, event))


@pytest.mark.parametrize(
    ("cc", "expected"),
    [
        ([8, 6], "calibrated INT8"),
        ([8, 9], "prepacked"),
        ([9, 0], "warp-group"),
        ([12, 1], "MXFP8"),
    ],
)
def test_advice_uses_saved_device_even_if_kernel_name_disagrees(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cc: list[int], expected: str
) -> None:
    monkeypatch.setattr(info, "gpu_info", Mock(side_effect=AssertionError))
    path = tmp_path / "model.json"
    path.write_text(json.dumps(_model({"capability": cc})), encoding="utf-8")
    result = suggest_optimizations(str(path), limit=1)
    assert result["architecture"]["sm"] == f"sm_{cc[0]}{cc[1]}"
    assert result["actions"] == [result["architecture"]["advice"]]
    assert expected in result["summary"]
    if cc == [8, 6]:
        assert "FP8" not in result["summary"]


def test_measured_pipeline_work_has_priority() -> None:
    report = _model({"sm": "sm_89"})
    report["profile"]["cpu_stages"] = [
        {"name": "preprocess", "cpu_time_us": 220, "device_time_us": 0}
    ]
    report["diagnosis"] = diagnose_model(report)
    assert report["diagnosis"]["recommendation"]["kind"] == "preprocess"
    text = render_terminal(report)
    assert text.index("preprocessing") < text.index("FP8 conversion")
    assert text.count("Ada (sm_89)") == 1
