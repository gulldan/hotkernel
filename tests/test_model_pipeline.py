"""A named, timed region is required to suggest a pipeline experiment."""

from __future__ import annotations

import ast
import math
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from hotkernel.models.diagnosis import diagnose_model, movement_line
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
        flops=0,
        input_shapes=[],
        count=1,
        cpu_children=[],
    )


def _copy(name: str, device: int = 0) -> SimpleNamespace:
    kernel = SimpleNamespace(name=name, duration=8.0, device=device)
    return SimpleNamespace(
        key="aten::copy_", is_user_annotation=False, cpu_children=[], kernels=[kernel]
    )


def _worker_trace(
    monkeypatch: pytest.MonkeyPatch, events: list[SimpleNamespace], top: int, steps: int = 1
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
    return worker["_collect_trace"](lambda: None, top, steps=steps, model=True)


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


@pytest.mark.parametrize(
    ("stage", "operations", "title"),
    [
        ("preprocess: images", ["upsample_bilinear2d"], "resizing"),
        ("preprocess", ["_upsample_bicubic2d_aa"], "resizing"),
        ("preprocess", ["permute", "contiguous"], "layout"),
        ("postprocess", ["masked_select"], "Filter"),
    ],
)
def test_cpu_experiments_use_measured_operations(
    stage: str, operations: list[str], title: str
) -> None:
    row = {**_stage(stage, 50), "operations": operations}
    trace = {"cpu_stages": [row], "profiled_calls": 2}
    (tip,) = pipeline_checks(trace)
    assert tip["measurements"] == {"stage": stage, "cpu_us_per_call": 25}
    assert title in tip["title"]
    row["gpu_operations"] = operations
    assert not pipeline_checks(trace)


def test_gpu_operations_exclude_copies_and_host_work(monkeypatch: pytest.MonkeyPatch) -> None:
    stage = _annotation("classify on GPU", 80, 41)
    kernel = _copy("void reduce_kernel(float*)")
    stage.cpu_children = [
        _aten("to", _copy("Memcpy HtoD")),
        _aten("sub_"),
        _aten("argmax", kernel),
        _copy("[CUDA memset]"),
    ]
    trace = _worker_trace(monkeypatch, [stage], 1)
    assert trace["cpu_stages"][0]["gpu_operations"] == ["argmax"]
    assert "gpu_operations" not in trace["stages"][0]


def _cuda_event(name: str, duration: float, count: int = 1) -> SimpleNamespace:
    event = _annotation(name, 0, duration)
    event.device_type = "CUDA"
    event.is_user_annotation = False
    event.count = count
    return event


def test_copy_totals_include_events_below_display_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    events = [
        _cuda_event("matrix_product", 35),
        _cuda_event("Memset (Device)", 0.75, 4),
        _cuda_event("Memcpy HtoD (Pageable -> Device)", 13.25, 3),
        _cuda_event("Memcpy HtoD (Pinned -> Device)", 1.125, 2),
        _cuda_event("[CUDA memcpy DtoH]", 2.5, 2),
        _cuda_event("Memcpy DtoD", 6),
        _cuda_event("Memcpy", 4),
        _cuda_event("memcpy_kernel", 2),
        _cuda_event("void unrolled<at::native::direct_copy_kernel_cuda(...)>", 1.125, 3),
        _cuda_event("void vectorized<at::native::float16_copy_kernel_cuda(...)>", 0.5, 2),
        _cuda_event("my_direct_copy_kernel_cuda", 1),
    ]
    trace = _worker_trace(monkeypatch, events, 1, steps=2)
    assert len(trace["kernels"]) == 1
    assert trace["movement"]["device"] == {
        "kernels": {"calls_per_call": 4, "device_us_per_call": 19.8125},
        "memsets": {"calls_per_call": 2, "device_us_per_call": 0.375},
    }
    assert trace["host_copies"] == {
        "HtoD": {"calls": 5, "device_time_us": 14.375},
        "DtoH": {"calls": 2, "device_time_us": 2.5},
    }
    assert trace["movement"]["transfers"] == {
        "HtoD": {"calls_per_call": 2.5, "device_us_per_call": 7.1875},
        "DtoH": {"calls_per_call": 1, "device_us_per_call": 1.25},
        "DtoD": {"calls_per_call": 0.5, "device_us_per_call": 3},
        "other": {"calls_per_call": 0.5, "device_us_per_call": 2},
    }
    assert trace["movement"]["copy_kernels"] == {
        "direct_copy_kernel_cuda": {"calls_per_call": 1.5, "device_us_per_call": 0.5625},
        "float16_copy_kernel_cuda": {"calls_per_call": 1, "device_us_per_call": 0.25},
    }
    assert not pipeline_checks(trace)


def _cpu_event(
    name: str, cpu: float, gpu: float = 0, parent: SimpleNamespace | None = None
) -> SimpleNamespace:
    event = _annotation(name, cpu, gpu)
    event.is_user_annotation = False
    event.time_range = SimpleNamespace(start=10, end=10 + cpu)
    event.cpu_parent = parent
    return event


def _calls() -> SimpleNamespace:
    event = _cpu_event("hotkernel::profiled_calls", 100)
    event.is_user_annotation = True
    return event


def test_missing_copy_event_is_flagged_without_guessing_direction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = [_calls(), _cpu_event("cudaMemcpyAsync", 1), _cuda_event("matmul", 5)]
    movement = _worker_trace(monkeypatch, events, 1)["movement"]
    assert "CUDA copy calls (1)" in movement["warning"]
    assert movement["transfers"] == {}
    summary = movement_line({"movement": movement, "cuda_events": 1})
    assert "Incomplete GPU trace" in summary
    assert "CPU→GPU 0" not in summary
    events.append(_cuda_event("Memcpy HtoD", 1))
    assert "warning" not in _worker_trace(monkeypatch, events, 1)["movement"]


def test_sync_times_exclude_profiler_flushes_and_nested_driver_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    explicit = _cpu_event("cudaDeviceSynchronize", 6)
    flush = _cpu_event("cudaDeviceSynchronize", 400)
    flush.time_range = SimpleNamespace(start=110, end=510)
    fake = _cpu_event("cudaStreamSynchronize", 30)
    fake.is_user_annotation = True
    events = [
        _calls(),
        explicit,
        _cpu_event("cuCtxSynchronize", 5, parent=explicit),
        _cpu_event("cudaEventSynchronize", 4),
        _cpu_event("cudaStreamWaitEvent", 10),
        fake,
        flush,
    ]
    trace = _worker_trace(monkeypatch, events, 1, steps=2)
    assert trace["movement"]["synchronizations"] == {
        "cudaDeviceSynchronize": {"calls_per_call": 0.5, "cpu_us_per_call": 3},
        "cudaEventSynchronize": {"calls_per_call": 0.5, "cpu_us_per_call": 2},
    }
    assert trace["cpu_stages"] == []
    assert trace["stages"] == []


def test_copy_and_view_counts_follow_the_outer_operation(monkeypatch: pytest.MonkeyPatch) -> None:
    convert = _cpu_event("aten::_to_copy", 40, 8)
    copy = _cpu_event("aten::copy_", 32, 8, parent=convert)
    clone = _cpu_event("aten::clone", 21, 5)
    transpose = _cpu_event("aten::transpose", 3)
    events = [
        _calls(),
        convert,
        copy,
        _cpu_event("cudaStreamSynchronize", 10, parent=copy),
        clone,
        _cpu_event("aten::copy_", 18, 5, parent=clone),
        _cpu_event("aten::copy_.Tensor", 1, 0),
        _cpu_event("aten::to", 3),
        _cpu_event("aten::contiguous", 4),
        _cpu_event("aten::reshape", 1),
        _cpu_event("aten::view", 1),
        transpose,
        _cpu_event("aten::as_strided", 1, parent=transpose),
        _cpu_event("aten::permute", 2, 3),
    ]
    movement = _worker_trace(monkeypatch, events, 1)["movement"]
    assert movement["materializations"] == {
        "aten::_to_copy": {"calls_per_call": 1, "cpu_us_per_call": 40, "device_us_per_call": 8},
        "aten::clone": {"calls_per_call": 1, "cpu_us_per_call": 21, "device_us_per_call": 5},
        "aten::copy_": {"calls_per_call": 1, "cpu_us_per_call": 1, "device_us_per_call": 0},
    }
    assert movement["views"] == {
        "aten::view": {"calls_per_call": 1, "cpu_us_per_call": 1},
        "aten::transpose": {"calls_per_call": 1, "cpu_us_per_call": 3},
    }
    assert movement["synchronizations"]["cudaStreamSynchronize"]["cpu_us_per_call"] == 10
    assert not movement["transfers"]
    assert "overlap" in movement["note"]


def test_roundtrip_only_shows_cpu_ops_between_confirmed_transfers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stage = _annotation("roundtrip: offset", 120, 16)
    before, offset, after = _aten("sin"), _aten("add_"), _aten("tanh")
    before.device_time_total = offset.device_time_total = after.device_time_total = 0
    stage.cpu_children = [before, _copy("Memcpy DtoH"), offset, _copy("Memcpy HtoD"), after]
    trace = _worker_trace(monkeypatch, [stage], 1)
    (tip,) = pipeline_checks(trace)
    assert tip["operations"] == ["GPU to CPU", "add_", "CPU to GPU"]
    assert "add_" in tip["change"]
    assert tip["measurements"]["stage"] == stage.key


def test_item_requires_linked_downloads_and_does_not_inflate_download_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stage = _annotation("postprocess: log score", 200, 24)
    for direction in ("DtoH", "DtoH", "DtoD"):
        item = _annotation("aten::item", 30, 8)
        item.is_user_annotation = False
        item.cpu_children = [_aten("_local_scalar_dense", _copy("Memcpy " + direction))]
        item.cpu_parent = stage
        stage.cpu_children.append(item)
    trace = _worker_trace(monkeypatch, [stage, *stage.cpu_children], 4)
    (tip,) = pipeline_checks(trace)
    assert tip["kind"] == "scalar_read"
    assert tip["measurements"] == {
        "stage": stage.key,
        "reads": 2,
        "reads_per_call": 2,
        "cpu_us_per_call": 60,
        "copy_us_per_call": 16,
    }
    assert trace["downloads"] == []
    trace["profiled_calls"] = 2
    assert not pipeline_checks(trace)


def test_download_advice_requires_repeated_output_copies(monkeypatch: pytest.MonkeyPatch) -> None:
    stage = _annotation("download: scores", 60, 24)
    stage.cpu_children = [_copy("Memcpy DtoH") for _ in range(3)]
    trace = _worker_trace(monkeypatch, [stage], 1)
    (tip,) = pipeline_checks(trace)
    assert tip["kind"] == "postprocess"
    assert tip["measurements"] == {
        "stage": stage.key,
        "copies": 3,
        "copies_per_call": 3,
        "copy_us_per_call": 24,
        "cpu_us_per_call": 60,
    }
    stage.cpu_children.append(_copy("Memcpy HtoD"))
    assert not pipeline_checks(_worker_trace(monkeypatch, [stage], 1))


def test_two_output_tensors_are_not_evidence_for_batching() -> None:
    trace = {
        "profiled_calls": 3,
        "downloads": [{"name": "download: topk", "cpu_time_us": 60, "copies": 6, "dtoh_us": 6}],
    }
    assert not pipeline_checks(trace)


@pytest.mark.parametrize(
    ("stage", "operations", "expected"),
    [
        ("preprocess", ["to", "sub_", "mul_"], "normalize"),
        ("preprocess", ["upsample_bilinear2d", "to", "sub", "mul"], None),
        ("preprocess", ["to", "add", "mul"], None),
        ("postprocess", ["argmax"], "argmax"),
        ("postprocess", ["topk"], "topk"),
        ("postprocess", ["masked_select"], None),
    ],
)
def test_examples_follow_the_detected_transform(
    stage: str, operations: list[str], expected: str | None
) -> None:
    record = {**_stage(stage, 60), "operations": operations}
    (idea,) = pipeline_checks({"profiled_calls": 1, "cpu_stages": [record]})
    if expected is None:
        assert "example" not in idea
    else:
        assert expected in idea["example"]
        ast.parse(idea["example"])
