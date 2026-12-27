"""Identify adjacent fusion experiments while keeping short-launch statistics independent."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from typing import TYPE_CHECKING, Any

import pytest

from hotkernel.profiling.patterns import Patterns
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
        ("conv2d", "relu_backward"),
        ("conv2d_wgrad_kernel", "relu"),
        ("ncclAllReduce", "sigmoid"),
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
        assert result["fusion_candidates"] == [{**sequence, "kind": "epilogue"}]
    else:
        assert result["fusion_candidates"] == []
