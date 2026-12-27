"""A named, timed region is required to suggest a pipeline experiment."""

from __future__ import annotations

import math
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from hotkernel.models.diagnosis import diagnose_model
from hotkernel.models.pipeline import pipeline_checks

_WORKER = Path(__file__).resolve().parents[1] / "src/hotkernel/workers/torch_runner.py"


def _stage(name: str, cpu: float, gpu: float = 0) -> dict[str, Any]:
    return {"name": name, "cpu_time_us": cpu, "device_time_us": gpu}


def test_rank_one_timed_example_per_phase_without_double_counting() -> None:
    pre = _stage("preprocess: resize", 100)
    profile = {
        "profiled_calls": 2,
        "kernels": [{"name": "matmul", "device_time_us": 80}],
        "cpu_stages": [_stage("postprocess", 50), pre, _stage("preprocessing", 24)],
        "stages": [_stage("inference", 100, 80), pre],
        "roundtrips": [
            {"name": "roundtrip", "pairs": 2, "cpu_time_us": 80, "dtoh_us": 8, "htod_us": 4}
        ],
    }
    result = diagnose_model({"profile": profile})
    assert result["kind"] == "cuda_kernel"
    before, copied, after = result["pipeline"]
    assert before["kind"] == "preprocess"
    assert before["operations"] == ["preprocess: resize"]
    assert before["measurements"]["cpu_us_per_call"] == 50
    assert "50 µs" in before["evidence"]
    assert copied["kind"] == "roundtrip"
    assert copied["measurements"]["copy_us_per_call"] == 6
    assert "6 µs" in copied["evidence"]
    assert after["kind"] == "postprocess"
    assert "25 µs" in after["evidence"]
    for check in result["pipeline"]:
        assert check["title"]
        assert check["change"]
        assert check["verify"]


def test_unrelated_directional_copies_and_cpu_rankings_do_not_imply_a_roundtrip() -> None:
    trace = {
        "profiled_calls": 3,
        "kernels": [
            {"name": "Memcpy DtoH", "device_time_us": 500},
            {"name": "Memcpy HtoD", "device_time_us": 300},
        ],
        "cpu_ops": [{"name": "preprocess", "self_cpu_time_us": 100}],
        "stages": [_stage("postprocess", 200, 25), _stage("preprocessor", 80)],
        "tensor_copy_calls": 100,
    }
    assert "pipeline" not in diagnose_model({"profile": trace})


@pytest.mark.parametrize("n", [0, -3, True, None, "50", math.inf, math.nan])
def test_invalid_measurements_are_not_evidence(n: object) -> None:
    trace = {
        "profiled_calls": 3,
        "cpu_stages": [{"name": "preprocess", "cpu_time_us": n, "device_time_us": 0}],
        "roundtrips": [
            {"name": "roundtrip", "pairs": 1, "dtoh_us": 3, "htod_us": n, "cpu_time_us": 10}
        ],
    }
    assert not pipeline_checks(trace)


def test_saved_stage_without_cpu_ranking_uses_its_profiled_call_count() -> None:
    trace = {"profiled_calls": 3, "stages": [_stage("CPU post-processing", 96)]}
    (tip,) = pipeline_checks(trace)
    assert tip["kind"] == "postprocess"
    assert "32 µs" in tip["evidence"]
    assert not pipeline_checks({"stages": trace["stages"]})


def _annotation(name: str, cpu: float, cuda: float = 0) -> SimpleNamespace:
    return SimpleNamespace(
        key=name,
        is_user_annotation=True,
        device_type="CPU",
        cpu_time_total=cpu,
        self_cpu_time_total=0,
        device_time_total=cuda,
        input_shapes=[],
        count=1,
        cpu_children=[],
    )


def _copy(name: str, device: int = 0) -> SimpleNamespace:
    kernel = SimpleNamespace(name=name, duration=8.0, device=device)
    return SimpleNamespace(is_user_annotation=False, cpu_children=[], kernels=[kernel])


def _worker_trace(
    monkeypatch: pytest.MonkeyPatch, events: list[SimpleNamespace], top: int
) -> dict[str, Any]:
    torch = MagicMock()
    torch.__version__ = "test"
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch.profiler", torch.profiler)
    profile = torch.profiler.profile.return_value.__enter__.return_value
    profile.key_averages.return_value = events
    profile.events.return_value = events
    profile.profiler = None
    worker = runpy.run_path(str(_WORKER))
    return worker["_collect_trace"](lambda: None, top, steps=1, model=True)


def test_worker_caps_host_rows_and_keeps_the_cuda_stage_ranking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = [_annotation("inference", 10, 32), _annotation("preprocess", 62)]
    trace = _worker_trace(monkeypatch, events, 1)
    assert [s["name"] for s in trace["stages"]] == ["inference"]
    assert [s["name"] for s in trace["cpu_stages"]] == ["preprocess"]
    events.extend(_annotation(f"stage {i}", 4) for i in range(20))
    assert len(_worker_trace(monkeypatch, events, 30)["cpu_stages"]) == 10


def _aten(name: str, *children: SimpleNamespace) -> SimpleNamespace:
    return SimpleNamespace(key="aten::" + name, is_user_annotation=False, cpu_children=children)


def test_stage_operations_are_ordered_unique_and_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    pre = _annotation("preprocess", 1380)
    pre.cpu_children = [
        _aten("to", _aten("_to_copy")),
        _aten("sub_.Tensor"),
        _aten("mul_"),
        _aten("sub_"),
        *(_aten(f"op{i}") for i in range(9)),
    ]
    trace = _worker_trace(monkeypatch, [pre], 1)
    assert "operations" not in trace["stages"][0]
    (tip,) = pipeline_checks(trace)
    assert tip["operations"] == ["to", "sub_", "mul_", "op0", "op1", "op2", "op3", "op4"]
    assert "Fuse" in tip["title"]
    assert "1.38 ms" in tip["evidence"]
    assert tip["measurements"]["cpu_us_per_call"] == 1380


@pytest.mark.parametrize("op", ["argmax", "topk"])
def test_selection_advice_requires_the_operation_inside_postprocessing(
    monkeypatch: pytest.MonkeyPatch, op: str
) -> None:
    post = _annotation("postprocess", 101)
    post.cpu_children = [_aten(op)]
    pre = _annotation("preprocess", 30)
    pre.cpu_children = [_aten("sub_", _aten("to")), _aten("mul_")]
    after, before = pipeline_checks(_worker_trace(monkeypatch, [post, pre], 2))
    assert op in after["title"]
    assert after["operations"] == [op]
    assert "indices" in after["change"]
    assert before["operations"] == ["sub_", "mul_"]
    assert "Fuse" not in before["title"]


def test_worker_pairs_transfers_only_in_one_marked_call_on_one_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    download = _copy("Memcpy DtoH (Device -> Pageable)")
    upload = _copy("[CUDA memcpy HtoD]")
    stages = []
    for children in (
        [download],
        [upload],
        [upload, download],
        [download, _copy("Memcpy HtoD", 1)],
        [download, _copy("Memcpy DtoD")],
        [_copy("Memcpy"), upload],
        [download, upload],
    ):
        stage = _annotation("roundtrip", 30, 16)
        stage.cpu_children = children
        stages.append(stage)
    trace = _worker_trace(monkeypatch, stages, 1)
    assert trace["roundtrips"] == [
        {"name": "roundtrip", "pairs": 1, "dtoh_us": 8, "htod_us": 8, "cpu_time_us": 30}
    ]
