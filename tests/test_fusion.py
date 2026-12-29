"""Identify adjacent fusion experiments while keeping short-launch statistics independent."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from typing import TYPE_CHECKING, Any

import pytest

from hotkernel.profiling.patterns import Patterns
from hotkernel.profiling.pipeline import pipeline_experiments
from hotkernel.profiling.timeline import read_timeline

if TYPE_CHECKING:
    from pathlib import Path


def _chain(*names: str) -> dict[str, Any]:
    traces = Patterns()
    for base in (0, 100_000):
        for i, name in enumerate(names):
            start = base + i * 20_000
            traces.add(start, start + 12_000, "kernel", 3, name)
    return traces.summary()


@pytest.mark.parametrize("graph", [False, True])
def test_pointwise_chain_in_eager_and_graph_runs(*, graph: bool) -> None:
    stats = Patterns()
    names = ["vectorized_elementwise_kernel<add>", "sigmoid_kernel", "mul", "tanh"]
    for i, name in enumerate(names * 60):
        stats.add(i * 2000, i * 2000 + 1000, "kernel", 13, name, graph=graph)
    summary = stats.summary()
    (candidate,) = summary["fusion_candidates"]
    assert candidate == {
        "stream": 13,
        "kind": "pointwise",
        "kernels": names,
        "repeats": 60,
        "total_us": 240,
        "gap_us": 180,
        **({"graph_nodes": 240} if graph else {}),
    }
    assert candidate == {"kind": "pointwise", **summary["repeated_sequences"][0]}


@pytest.mark.parametrize("producer", ["ampere_gemm_128x128", "matmul", "conv2d_implicit_gemm"])
def test_long_producer_allows_bias_and_activation(producer: str) -> None:
    result = _chain(producer, "bias_add", "gelu")
    assert result["repeated_sequences"] == []
    assert result["short_kernels"]["calls"] == 0
    assert result["fusion_candidates"] == [
        {
            "stream": 3,
            "kind": "epilogue",
            "epilogue_us": 48,
            "kernels": [producer, "bias_add", "gelu"],
            "repeats": 2,
            "total_us": 72,
            "gap_us": 32,
        }
    ]


def test_offset_and_scale_are_elementwise() -> None:
    (candidate,) = _chain("sub", "mul", "add")["fusion_candidates"]
    assert candidate["kernels"] == ["sub", "mul", "add"]
    assert candidate["kind"] == "pointwise"


def _advice(*names: str) -> dict[str, Any]:
    data = {"timeline": {"patterns": _chain(*names)}}
    (tip,) = pipeline_experiments(data)
    assert tip.kind == "fusion"
    assert tip.target_us is None
    assert "data flow" in tip.verify
    assert "step time" in tip.verify
    return tip.public()


def test_custom_sigmoid_epilogue_preserves_rounding() -> None:
    tip = _advice("ampere_sgemm_128x64_nn", "elementwise_kernel<sigmoid_kernel_cuda>")
    assert tip["operations"] == ["Matmul 128\N{MULTIPLICATION SIGN}64", "Sigmoid"]
    assert "sigmoid" in tip["title"]
    assert "Triton" in tip["change"]
    assert "final reduction" in tip["change"]
    assert "rounding" in tip["change"]
    assert "cuBLAS" not in tip["change"]


def test_bias_and_activation_require_a_matching_plan() -> None:
    tip = _advice("gemm", "bias_add", "gelu")
    assert "bias and GELU" in tip["title"]
    assert "broadcast" in tip["change"]
    assert "layout" in tip["change"]
    assert "approximate GELU" in tip["verify"]
    assert tip["measurements"]["epilogue_share_pct"] == 66.667
    assert "Bias and GELU took 48.00 µs" in tip["evidence"]
    conv = _advice("conv2d_implicit_gemm", "bias", "relu")
    assert conv["operations"][0] == "Conv"
    assert "cuDNN" in conv["change"]
    assert "fused plan" in conv["change"]


def test_epilogue_share_excludes_gaps_and_other_launches() -> None:
    stats = Patterns()
    for base, producer, activation in [(0, 6000, 1000), (100_000, 30000, 3000)]:
        stats.add(base, base + producer, "kernel", 1, "gemm")
        start = base + producer + 5000
        stats.add(start, start + activation, "kernel", 1, "sigmoid")
    stats.add(200_000, 300_000, "kernel", 1, "sigmoid")
    stats.add(300_000, 400_000, "kernel", 1, "gemm")
    stats.add(400_000, 500_000, "kernel", 1, "sigmoid", clipped=True)
    (tip,) = pipeline_experiments({"timeline": {"patterns": stats.summary()}})
    assert tip.measurements is not None
    assert tip.measurements["total_us"] == 40
    assert tip.measurements["gap_us"] == 10
    assert tip.measurements["epilogue_us"] == 4
    assert tip.measurements["epilogue_share_pct"] == 10
    assert "Sigmoid took 4.00 µs (10.0% of matched kernel time)" in tip.evidence
    assert tip.target_us is None


def test_no_epilogue_cost_inferred_from_incomplete_evidence() -> None:
    patterns = _chain("gemm", "sigmoid")
    del patterns["fusion_candidates"][0]["epilogue_us"]
    (tip,) = pipeline_experiments({"timeline": {"patterns": patterns}})
    assert tip.measurements is not None
    assert "epilogue_share_pct" not in tip.measurements
    assert "took" not in tip.evidence


def test_fusion_rank_excludes_producer_time_and_preserves_full_chain() -> None:
    stats = Patterns()
    for start in (0, 200_000):
        stats.add(start, start + 100_000, "kernel", 1, "gemm")
        stats.add(start + 100_000, start + 101_000, "kernel", 1, "bias")
        stats.add(start + 101_000, start + 102_000, "kernel", 1, "gelu")
        stats.add(start + 110_000, start + 115_000, "kernel", 2, "sigmoid")
        stats.add(start + 115_000, start + 120_000, "kernel", 2, "mul")
    pointwise, epilogue = stats.summary()["fusion_candidates"]
    assert pointwise["kernels"] == ["sigmoid", "mul"]
    assert pointwise["total_us"] == 20
    assert epilogue["kernels"] == ["gemm", "bias", "gelu"]
    assert epilogue["total_us"] == 204
    assert epilogue["epilogue_us"] == 4


def test_add_does_not_assume_a_bias_vector() -> None:
    tip = _advice("gemm", "CUDAFunctor_add<float>")
    assert "torch.addmm" in tip["change"]
    assert "residual" in tip["change"]
    assert "broadcasts" in tip["change"]


@pytest.mark.parametrize(
    "names",
    [
        ("cast", "offset", "scale"),
        ("cast_kernel", "sub", "div"),
        (
            "unrolled_elementwise_kernel<direct_copy_kernel_cuda, LoadWithCast>",
            "vectorized_elementwise_kernel<CUDAFunctorOnSelf_add>",
            "vectorized_elementwise_kernel<MulFunctor<float>>",
        ),
    ],
)
def test_cast_and_normalization_preserve_the_order_of_operations(
    names: tuple[str, str, str],
) -> None:
    tip = _advice(*names)
    assert "conversion, offset and scale" in tip["title"]
    assert "If the first pass converts" in tip["change"]
    assert "intermediate precision" in tip["change"]
    if "direct_copy_kernel" in names[0]:
        assert tip["operations"] == ["Copy or cast", "Add", "Multiply"]


def test_pointwise_gate_requires_confirmation() -> None:
    gate = _advice("silu_kernel", "mul")
    assert "SiLU" in gate["title"]
    assert "If the activation gates" in gate["change"]
    generic = _advice("add", "sigmoid", "mul", "tanh")
    assert "4 pointwise" in generic["title"]
    assert "torch.compile" in generic["change"]
    assert "in-place" in generic["change"]


def test_long_occurrences_do_not_contaminate_short_runs() -> None:
    stats = Patterns()
    for base, duration in [(0, 1000), (40000, 13000), (80000, 2000)]:
        stats.add(base, base + duration, "kernel", 1, "gemm")
        stats.add(base + duration + 10000, base + duration + 11000, "kernel", 1, "relu")
    result = stats.summary()
    (candidate,) = result["fusion_candidates"]
    (short,) = result["repeated_sequences"]
    assert (candidate["repeats"], candidate["total_us"], candidate["gap_us"]) == (3, 19, 30)
    assert (short["repeats"], short["total_us"], short["gap_us"]) == (2, 5, 20)


@pytest.mark.parametrize(
    ("producer", "consumer"),
    [
        ("gemv", "bias"),
        ("gemm", "elementwise_kernel"),
        ("gemm", "mul"),
        ("gemm", "layer_norm"),
        ("_compensated_gemm", "_add_norm"),
        ("_add_norm", "add"),
        ("gemm", "triton_poi_fused_add_norm_0"),
        ("conv2d", "relu_backward"),
        ("conv2d_wgrad_kernel", "relu"),
        ("ncclAllReduce", "sigmoid"),
        ("elementwise_kernel<unknown>", "relu"),
        ("relu", "elementwise_kernel<dropout_add>"),
        ("silu_backward", "mul"),
        ("atomic_add", "mul"),
        ("direct_copy_kernel_cuda", "sigmoid"),
        ("add", "direct_copy_kernel_cuda"),
        ("gemm", "leaky_relu"),
        ("gemm", "triton_poi_fused_add_mul_0"),
        ("gemm", "hard_sigmoid"),
        ("compute", "unknown"),
    ],
)
def test_exclude_unrecognized_or_inappropriate_epilogues(producer: str, consumer: str) -> None:
    assert _chain(producer, consumer)["fusion_candidates"] == []


@pytest.mark.parametrize("barrier", ["copy", "memset", "wait", "overlap", "gap", "clipped"])
def test_epilogues_stop_at_boundaries(barrier: str) -> None:
    stats = Patterns()
    for base in (0, 100000):
        stats.add(base, base + 20000, "kernel", 7, "gemm", clipped=barrier == "clipped")
        if barrier in ("copy", "memset", "wait"):
            stats.add(base + 20000, base + 21000, barrier, 7, barrier)
        start = base + {"overlap": 19999, "gap": 30001}.get(barrier, 22000)
        stats.add(start, start + 2000, "kernel", 7, "relu")
    assert stats.summary()["fusion_candidates"] == []


@pytest.mark.parametrize(
    ("pid", "context", "stream", "graph"),
    [(2, 3, 7, 4), (1, 2, 7, 4), (1, 3, 8, 4), (1, 3, 7, 5), (1, 3, 7, 0)],
)
def test_epilogues_require_one_stream_and_graph(
    tmp_path: Path, pid: int, context: int, stream: int, graph: int
) -> None:
    path = tmp_path / "graph.sqlite"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("""
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL
            (deviceId, start, end, name, globalPid, contextId, streamId, graphId)
        """)
        for base in (0, 40000):
            db.executemany(
                "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (0, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (base, base + 20000, "gemm", 1, 3, 7, 4),
                    (base + 21000, base + 22000, "silu", pid, context, stream, graph),
                ],
            )
    result = read_timeline(str(path))["timeline"]["patterns"]
    assert result["fusion_candidates"] == []


def test_bounded_candidates_preserve_scoped_stream_labels() -> None:
    stats = Patterns()
    for base in (0, 40000):
        for ctx in range(8):
            stats.add(base, base + 16000, "kernel", 7, "gemm", context=ctx)
        for ctx in range(8):
            stats.add(base + 17000, base + 19000, "kernel", 7, "silu", context=ctx)
    candidates = stats.summary()["fusion_candidates"]
    assert len(candidates) == len({row["lane"] for row in candidates}) == 5
    assert all(row["stream"] == 7 and row["repeats"] == 2 for row in candidates)


@pytest.mark.parametrize("order", [("gemm", "silu"), ("silu", "gemm")])
def test_count_replays_without_joining_adjacent_invocations(
    tmp_path: Path, order: tuple[str, str]
) -> None:
    path = tmp_path / "replay.sqlite"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("""
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL
            (deviceId, start, end, name, streamId, graphId, correlationId)
        """)
        db.executemany(
            "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (0, ?, ?, ?, 7, 2, ?)",
            [(i * 2000, i * 2000 + 1000, name, i // 2 + 1) for i, name in enumerate(order * 4)],
        )
    result = read_timeline(str(path))["timeline"]["patterns"]
    (sequence,) = result["repeated_sequences"]
    assert sequence["kernels"] == list(order)
    assert sequence["repeats"] == 4
    assert sequence["graph_nodes"] == 8
    if order[0] == "gemm":
        assert result["fusion_candidates"] == [{**sequence, "kind": "epilogue", "epilogue_us": 4}]
    else:
        assert result["fusion_candidates"] == []
