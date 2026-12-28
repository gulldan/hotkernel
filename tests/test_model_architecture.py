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


def _load_worker(monkeypatch: pytest.MonkeyPatch) -> tuple[MagicMock, dict[str, Any]]:
    torch = MagicMock()
    torch.__version__ = "test"
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch.profiler", torch.profiler)
    torch.cuda.current_device.return_value = 0
    torch.cuda.get_device_properties.return_value = SimpleNamespace(
        major=8, minor=6, name="RTX 3090", total_memory=2**34, uuid="test"
    )
    return torch, runpy.run_path(str(_WORKER))


@pytest.mark.parametrize("override", [None, ["int8", "fp8"], ["fp16x3"]])
def test_search_reads_active_gpu_after_preparation_and_honors_user_selection(
    monkeypatch: pytest.MonkeyPatch, override: list[str] | None
) -> None:
    torch, worker = _load_worker(monkeypatch)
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


@pytest.mark.parametrize("override", [None, ["cuda-graph-fused"]])
def test_generation_defaults_and_exact_agreement_survive_overrides(
    monkeypatch: pytest.MonkeyPatch, override: list[str] | None
) -> None:
    _, worker = _load_worker(monkeypatch)
    task = SimpleNamespace(
        development=[("one",)],
        heldout=[("two",)],
        default_variants=("cuda-graph", "cuda-graph-fused"),
        reference_label="Transformers BF16",
        generated_tokens_per_sample=32,
        require_exact_agreement=True,
    )
    metadata = worker["_workload_metadata"](task)
    settings = {"precisions": override, "min_agreement": 0.2}
    effective = worker["_search_settings"](task, settings, metadata)
    assert effective["precisions"] == (override or list(task.default_variants))
    assert effective["min_agreement"] == metadata["min_agreement"] == 1.0
    assert settings["min_agreement"] == 0.2
    assert metadata["generated_tokens_per_sample"] == 32
    assert metadata["reference_label"] == "Transformers BF16"
    assert metadata.get("precision_source") == ("adapter" if override is None else None)


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("reference_label", "  ", "reference_label"),
        ("generated_tokens_per_sample", True, "positive integer"),
        ("generated_tokens_per_sample", 0, "positive integer"),
        ("generated_tokens_per_sample", 1.5, "positive integer"),
        ("heldout", [("a", "b")], "one prompt"),
        ("development", [()], "one prompt"),
        ("default_variants", "cuda-graph", "default_variants"),
        ("default_variants", ("cuda-graph", "cuda-graph"), "default_variants"),
        ("default_variants", ["unknown"], "default_variants"),
        ("require_exact_agreement", 1, "boolean"),
    ],
)
def test_malformed_workload_metadata_fails_before_search(
    monkeypatch: pytest.MonkeyPatch, field: str, value: object, match: str
) -> None:
    _, worker = _load_worker(monkeypatch)
    task = SimpleNamespace(
        development=[("one",)], heldout=[("two",)], generated_tokens_per_sample=1
    )
    setattr(task, field, value)

    def configure() -> None:
        metadata = worker["_workload_metadata"](task)
        worker["_search_settings"](task, {"precisions": None}, metadata)

    with pytest.raises((TypeError, ValueError), match=match):
        configure()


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


@pytest.mark.parametrize(("tokens", "steps"), [(1, 3), (32, 1)])
def test_multi_token_replay_bounds_profile_volume(
    monkeypatch: pytest.MonkeyPatch, tokens: int, steps: int
) -> None:
    _, worker = _load_worker(monkeypatch)
    task = SimpleNamespace(
        generated_tokens_per_sample=tokens, development=[("a",)], heldout=[("b",)]
    )
    collect = Mock(return_value={"movement": {}})
    run = runpy.run_path

    def search(_task: object, **hooks: object) -> dict[str, Any]:
        for name in ("profile", "trace_finalist"):
            trace = hooks[name]
            assert callable(trace)
            trace(lambda: None)
        return {}

    def load(path: str) -> dict[str, Any]:
        if path == "workload.py":
            return {"prepare_optimization": lambda: task}
        if Path(path).name == "precision_search.py":
            return {"run_search": search}
        return run(path)

    monkeypatch.setattr(runpy, "run_path", load)
    monkeypatch.setitem(worker["_optimize"].__globals__, "_collect_trace", collect)
    worker["_optimize"]("workload.py", 8, {"precisions": ["cuda-graph"]})
    assert [call.kwargs["steps"] for call in collect.call_args_list] == [steps, steps]
