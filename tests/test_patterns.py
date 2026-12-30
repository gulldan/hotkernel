"""Kernel categories and interval accounting over streamed CUDA activity."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from typing import TYPE_CHECKING

import pytest

from hotkernel.profiling import patterns
from hotkernel.profiling.patterns import Patterns
from hotkernel.profiling.timeline import read_timeline

if TYPE_CHECKING:
    from pathlib import Path


def test_overlap_and_stream_totals_use_unions() -> None:
    stats = Patterns()
    for start, end, kind, stream, name in [
        (1, 8, "copy", 0, "HtoD"),
        (2, 7, "kernel", 1, "gemm"),
        (3, 5, "kernel", 1, "pointwise"),
        (4, 12, "kernel", 2, "ncclAllReduce"),
        (5, 15, "copy", 3, "DtoH"),
        (6, 8, "kernel", 4, "ncclAllGather"),
        (9, 11, "kernel", 1, "relu"),
        (14, 17, "memset", 0, "Memset"),
    ]:
        stats.add(start * 1000, end * 1000, kind, stream, name)
    result = stats.summary()
    assert result["compute_us"] == 7
    assert result["communication_us"] == 8
    assert result["compute_communication_overlap_us"] == 5
    assert result["exposed_communication_us"] == 3
    assert result["exposed_copy_us"] == 4
    assert result["categories"] == [
        {"category": "communication", "calls": 2, "total_us": 10, "time_pct": 52.632},
        {"category": "matmul", "calls": 1, "total_us": 5, "time_pct": 26.316},
        {"category": "pointwise", "calls": 2, "total_us": 4, "time_pct": 21.053},
    ]
    assert result["streams"][0] == {"stream": 0, "events": 2, "busy_us": 10, "kernel_us": 0}
    assert result["streams"][3] == {"stream": 1, "events": 3, "busy_us": 7, "kernel_us": 7}
    assert json.loads(json.dumps(result, allow_nan=False)) == stats.summary()


@pytest.mark.parametrize(
    ("name", "category"),
    [
        ("void ncclDevKernel_AllReduce_RING_LL_Sum_float()", "communication"),
        ("void at::native::vectorized_elementwise_kernel<128, float>()", "pointwise"),
        ("triton_poi_fused_relu_3", "pointwise"),
        ("ampere_bf16_s16816gemm_bf16_128x128", "matmul"),
        ("matmul_kernel", "matmul"),
        ("_packed_linear", "matmul"),
        ("_draft_linear", "matmul"),
        ("_linear", "matmul"),
        ("bilinear_interpolate", "other"),
        ("_linear_index", "other"),
        ("void flash::flash_fwd_splitkv_kernel<T>()", "attention"),
        ("flash_fwd_kernel", "attention"),
        ("reshape_and_cache_flash_kernel", "other"),
        ("rms_norm_fwd", "normalization"),
        ("layernorm_kernel", "normalization"),
        ("_add_norm", "normalization"),
        ("void at::native::reduce_kernel<float>()", "reduction"),
        ("triton_per_fused_sum_0", "reduction"),
        ("triton_red_fused_max_1", "reduction"),
        ("cudnn::conv2d_implicit_gemm", "convolution"),
        ("convert_float_to_half", "other"),
    ],
)
def test_kernel_categories(name: str, category: str) -> None:
    stats = Patterns()
    stats.add(0, 10000, "kernel", None, name)
    assert stats.summary()["categories"][0]["category"] == category


def test_repeated_launches_are_local_to_a_stream() -> None:
    stats = Patterns()
    for base in (0, 30000, 60000):
        stats.add(base, base + 1000, "kernel", 1, "a")
        stats.add(base + 500, base + 10000, "kernel", 2, "other")
        stats.add(base + 1500, base + 3500, "kernel", 1, "b")
        stats.add(base + 4000, base + 7000, "kernel", 1, "c")
    assert stats.summary()["repeated_sequences"] == [
        {"stream": 1, "kernels": ["a", "b", "c"], "repeats": 3, "total_us": 18, "gap_us": 3}
    ]


@pytest.mark.parametrize("streams", [(1, 2, 1, 2), (1, 1, 2, 2), (None, None, None, None)])
def test_no_global_sequences(streams: tuple[int | None, ...]) -> None:
    stats = Patterns()
    for i, stream in enumerate(streams):
        stats.add(i * 1000, i * 1000 + 500, "kernel", stream, "ab"[i % 2])
    assert stats.summary()["repeated_sequences"] == []


def test_repeated_uses_disjoint_occurrences() -> None:
    stats = Patterns()
    for i in range(3):
        stats.add(i * 1000, (i + 1) * 1000, "kernel", 0, "same")
    assert stats.summary()["repeated_sequences"] == []
    stats.add(3000, 4000, "kernel", 0, "same")
    assert stats.summary()["repeated_sequences"] == [
        {"stream": 0, "kernels": ["same", "same"], "repeats": 2, "total_us": 4, "gap_us": 0}
    ]


@pytest.mark.parametrize(
    ("kind", "name"),
    [
        ("copy", "Memcpy"),
        ("memset", "Memset"),
        ("kernel", "ncclAllReduce"),
        ("kernel", "Unknown kernel"),
    ],
)
def test_barrier_breaks_sequence(kind: str, name: str) -> None:
    stats = Patterns()
    for i in (0, 3000):
        stats.add(i, i + 1000, "kernel", 0, "a")
        stats.add(i + 1000, i + 2000, kind, 0, name)
        stats.add(i + 2000, i + 3000, "kernel", 0, "b")
    assert stats.summary()["repeated_sequences"] == []


def test_short_threshold_and_partial_launches() -> None:
    stats = Patterns()
    assert stats.summary()["short_kernels"]["time_pct"] == 0
    stats.add(0, 1000, "kernel", 0, "a", clipped=True)
    stats.add(1000, 11000, "kernel", 0, "b")
    stats.add(11000, 12000, "kernel", 0, "a")
    stats.add(12000, 23000, "kernel", 0, "b")
    result = stats.summary()
    assert result["short_kernels"] == {
        "threshold_us": 10,
        "calls": 2,
        "total_us": 11,
        "time_pct": 47.826,
    }
    assert result["repeated_sequences"] == []


def test_bounded_tracking_preserves_frequent_sequence(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(patterns, "_SEQUENCE_LIMIT", 10)
    stats = Patterns()
    for i in range(110):
        stats.add(100 * i, 100 * i + 50, "kernel", 0, "ab"[i % 2] if i < 10 else str(i))
    result = stats.summary()
    assert result["sequence_limit_reached"]
    assert result["repeated_sequences"][0]["repeats"] == 5
    assert result["short_kernels"]["calls"] == 110


def test_patterns_cover_clipped_window_beyond_display_page(tmp_path: Path) -> None:
    path = tmp_path / "stream.sqlite"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (deviceId,streamId,start,end,name)")
        db.executemany(
            "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (0, 1, ?, ?, ?)",
            [(i * 1000, (i + 1) * 1000, name) for i, name in enumerate("ababab")],
        )
    page = read_timeline(str(path), limit=1, offset=2)["timeline"]
    assert len(page["events"]) == 1
    assert page["patterns"]["repeated_sequences"][0]["repeats"] == 3
    clipped = read_timeline(str(path), start_us=0.5, end_us=5.5)["timeline"]["patterns"]
    assert clipped["compute_us"] == 5
    assert clipped["short_kernels"]["calls"] == 4
    assert clipped["repeated_sequences"][0]["kernels"] == ["b", "a"]


@pytest.mark.parametrize(("pid", "context"), [(2, 10), (1, 20), (None, 10), (1, None)])
def test_reused_stream_number_does_not_join_processes_or_contexts(
    tmp_path: Path, pid: int | None, context: int | None
) -> None:
    path = tmp_path / "contexts.sqlite"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(
            "CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL "
            "(deviceId, streamId, start, end, name, globalPid, contextId)"
        )
        db.executemany(
            "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (0, 7, ?, ?, ?, ?, ?)",
            [
                (0, 1000, "a", 1, 10),
                (2000, 3000, "b", pid, context),
                (4000, 5000, "a", 1, 10),
                (6000, 7000, "b", pid, context),
            ],
        )
    first = read_timeline(str(path), limit=1)["timeline"]
    second = read_timeline(str(path), limit=1, offset=1)["timeline"]
    assert first["patterns"]["repeated_sequences"] == []
    assert len(first["patterns"]["streams"]) == 2
    for page, owner in ((first, (1, 10)), (second, (pid, context))):
        event = page["events"][0]
        assert event["stream"] == 7
        assert (event["global_pid"], event["context_id"]) == owner
        lane = next(s for s in page["patterns"]["streams"] if s["lane"] == event["lane"])
        assert (lane["global_pid"], lane["context_id"]) == owner
        assert lane["events"] == lane["busy_us"] == 2
    assert first["events"][0]["lane"] != second["events"][0]["lane"]
    assert first["gaps"][0]["before"] == first["events"][0]
    assert first["gaps"][0]["after"] == second["events"][0]


def test_identical_sequences_preserve_stream_and_graph_identity(tmp_path: Path) -> None:
    path = tmp_path / "mixed.sqlite"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(
            "CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL "
            "(deviceId, streamId, start, end, name, globalPid, contextId, graphId)"
        )
        db.executemany(
            "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (0, 7, ?, ?, ?, 1, ?, ?)",
            [
                (i * 1000, (i + 1) * 1000, name, ctx, graph)
                for i, (name, ctx, graph) in enumerate(
                    (name, ctx, graph)
                    for ctx, graph in [(10, None), (10, 4), (20, None)]
                    for name in "ababab"
                )
            ],
        )
    timeline = read_timeline(str(path))["timeline"]
    stats = timeline["patterns"]
    assert stats["graph_nodes"] == 6
    rows = stats["repeated_sequences"]
    assert len(rows) == 3
    assert all(s["repeats"] == 3 and s["kernels"] == ["a", "b"] for s in rows)
    assert {(s["context_id"], s.get("graph_nodes", 0)) for s in rows} == {(10, 0), (10, 6), (20, 0)}


def test_graph_boundaries_break_short_runs() -> None:
    stats = Patterns()
    for i in range(6):
        stats.add(i * 1000, (i + 1) * 1000, "kernel", 7, "ab"[i % 2], graph=i % 2 == 0)
    assert stats.summary()["repeated_sequences"] == []


def test_kernel_active_time_is_clipped_union_per_name(tmp_path: Path) -> None:
    path = tmp_path / "coverage.sqlite"
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (deviceId, streamId, start, end, name);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
                (0, 1, 1000, 6000, 'a'),
                (0, 2, 2000, 4000, 'a'),
                (0, 3, 3000, 8000, 'a'),
                (0, 4, 6000, 10000, 'b'),
                (0, 1, 9000, 12000, 'a');
        """)
    profile = read_timeline(str(path), start_us=1, end_us=9, offset=2, limit=1)
    a, b = profile["kernels"]
    assert (a["active_us"], a["total_ns"], a["calls"]) == (7, 12000, 4)
    assert (b["active_us"], b["total_ns"], b["calls"]) == (4, 4000, 1)
    assert profile["timeline"]["kernel_us"] == 8
