"""Offline Nsight Systems timelines, including simultaneous streams and window edges."""

from __future__ import annotations

import json
import math
import re
import sqlite3
import statistics
from contextlib import closing
from typing import TYPE_CHECKING

import pytest

from hotkernel.profiling.insights import inspect_nsight
from hotkernel.profiling.timeline import read_timeline
from hotkernel.report import report_results

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def capture(tmp_path: Path) -> str:
    path = tmp_path / "export #2.sqlite"
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            CREATE TABLE StringIds (id INTEGER, value TEXT);
            INSERT INTO StringIds VALUES (12, 'void model::reduce<float>()'), (13, 'fill');
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL
                (deviceId, streamId, start, end, demangledName, shortName);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
                (0, 7, 16000, 22000, 12, NULL),
                (0, 6, 13000, 16000, 88, 13),
                (0, 3, 10000, 18000, 12, NULL),
                (0, 7, NULL, 19000, 12, NULL),
                (0, 7, 0, 0, 13, NULL),
                (0, 6, 5000, 1000, 12, NULL),
                (1, 5, 100, 700, 13, NULL);
            CREATE TABLE CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL AS
                SELECT * FROM CUPTI_ACTIVITY_KIND_KERNEL;
            CREATE TABLE ENUM_CUDA_MEMCPY_OPER (id, label);
            INSERT INTO ENUM_CUDA_MEMCPY_OPER VALUES (1, 'HtoD');
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY
                (deviceId, streamId, start, end, copyKind, bytes);
            INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES
                (0, 8, 11000, 15000, 1, 200),
                (0, 9, 14000, 24000, 1, 1000);
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMSET (deviceId, streamId, start, end);
            INSERT INTO CUPTI_ACTIVITY_KIND_MEMSET VALUES
                (0, 1, 23000, 25000), (0, 1, 26000, 27000);
        """)
    return str(path)


def test_timeline_unions_and_kernel_summary(capture: str) -> None:
    report = read_timeline(capture)
    assert report["tool"] == "nsys"
    assert report["source"] == capture
    assert report["device"] == 0
    assert report["n_kernels_total"] == 2
    assert report["total_gpu_time_ns"] == 17000
    reduce, fill = report["kernels"]
    assert reduce["name"] == "void model::reduce<float>()"
    assert reduce["short_name"] == "reduce"
    assert reduce["calls"] == 2
    assert reduce["time_pct"] == pytest.approx(82.353)
    assert reduce["avg_ns"] == reduce["med_ns"] == 7000
    assert reduce["min_ns"] == 6000
    assert reduce["max_ns"] == 8000
    assert fill["short_name"] == "fill"
    assert fill["calls"] == 1
    window = report["timeline"]
    assert (window["start_us"], window["end_us"], window["duration_us"]) == (0, 17, 17)
    assert (window["busy_us"], window["idle_us"]) == (16, 1)
    assert (window["kernel_us"], window["copy_us"], window["memset_us"]) == (12, 13, 3)
    assert window["overlap_us"] == 11
    assert not window["truncated"]
    assert len(window["events"]) == window["event_count"] == 7
    assert [e["start_us"] for e in window["events"]] == [0, 1, 3, 4, 6, 13, 16]
    assert window["events"][1] == {
        "start_us": 1,
        "end_us": 5,
        "stream": 8,
        "kind": "copy",
        "name": "HtoD",
    }
    assert window["events"][-1]["kind"] == "memset"
    assert report["memory_transfers"]["copies"] == [
        {
            "device_id": 0,
            "kind": 1,
            "direction": "HtoD",
            "events": 2,
            "bytes": 1200,
            "sum_duration_ms": 0.014,
        }
    ]
    json.dumps(report, allow_nan=False)


def test_clipping_before_event_limit(capture: str) -> None:
    report = read_timeline(capture, start_us=4, end_us=14, limit=1)
    window = report["timeline"]
    assert window["event_count"] == 6
    assert len(window["events"]) == 1
    assert window["events"][0]["start_us"] == 4
    assert window["events"][0]["end_us"] == 8
    assert window["truncated"]
    assert window["busy_us"] == 10
    assert window["idle_us"] == 0
    assert window["overlap_us"] == 8
    assert window["memset_us"] == 1
    assert report["total_gpu_time_ns"] == 12000
    assert report["kernels"][0]["calls"] == 2
    copy = report["memory_transfers"]["copies"][0]
    assert copy["bytes"] is None
    assert copy["sum_duration_ms"] == 0.011


def test_empty_gap_and_second_device(capture: str) -> None:
    gap = read_timeline(capture, start_us=15, end_us=16)
    assert gap["kernels"] == []
    assert gap["timeline"]["events"] == []
    assert gap["timeline"]["idle_us"] == 1
    second = read_timeline(capture, device=1, start_us=0.001, end_us=100)
    assert second["timeline"]["end_us"] == 0.6
    assert second["timeline"]["busy_us"] == 0.599
    assert second["total_gpu_time_ns"] == 599
    assert second["memory_transfers"]["copies"] == []


def test_pages_in_clipped_window_preserve_totals(capture: str) -> None:
    full = read_timeline(capture, start_us=4, end_us=14)
    window = full["timeline"]
    for offset, next_offset in ((0, 2), (2, 4), (4, None), (100_002, None)):
        result = read_timeline(capture, start_us=4, end_us=14, offset=offset, limit=2)
        assert result["kernels"] == full["kernels"]
        assert result["memory_transfers"] == full["memory_transfers"]
        assert result["timeline"] == {
            **window,
            "offset": offset,
            "next_offset": next_offset,
            "truncated": True,
            "events": window["events"][offset : offset + 2],
        }


def test_tied_events_have_stable_page_order(capture: str) -> None:
    with closing(sqlite3.connect(capture)) as db, db:
        db.executemany(
            "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (2, ?, 100, 200, ?, NULL)",
            [(2, 13), (1, 13), (1, 12)],
        )
    pages = [
        read_timeline(capture, device=2, limit=1, offset=i)["timeline"]["events"][0]
        for i in range(3)
    ]
    assert [(e["stream"], e["name"]) for e in pages] == [
        (1, "void model::reduce<float>()"),
        (1, "fill"),
        (2, "fill"),
    ]


@pytest.mark.parametrize("offset", [-1, True, 1.5])
def test_invalid_offset(capture: str, offset: int) -> None:
    assert "offset" in read_timeline(capture, offset=offset)["error"]


def test_unused_names_are_never_decoded(capture: str) -> None:
    with closing(sqlite3.connect(capture)) as db, db:
        db.execute("INSERT INTO StringIds VALUES (14, CAST(x'ff' AS TEXT))")
        db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (0, 1, 29000, 30000, 14, NULL)")
    assert read_timeline(capture, end_us=17)["timeline"]["event_count"] == 7
    assert "error" in read_timeline(capture)


def test_select_window_before_decoding_inline_names(capture: str) -> None:
    with closing(sqlite3.connect(capture)) as db, db:
        db.execute(
            "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL "
            "VALUES (2, 0, 0, 1000, CAST(x'ff' AS TEXT), NULL)"
        )
        db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (2, 0, 1000, 2000, 'x', NULL)")
    assert read_timeline(capture, device=2, start_us=1)["kernels"][0]["name"] == "x"


@pytest.mark.parametrize("samples", [[1, 2, 2, 2, 10], [1, 1, 2, 3, 4, 4], [1, 1, 1]])
def test_repeated_durations_preserve_sample_statistics(capture: str, samples: list[int]) -> None:
    durations = [10**14 + n for n in samples]
    with closing(sqlite3.connect(capture)) as db, db:
        db.executemany(
            "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (2, 1, 0, ?, 12, NULL)",
            [(n,) for n in durations],
        )
    row = read_timeline(capture, device=2, offset=1, limit=1)["kernels"][0]
    assert row["calls"] == len(durations)
    assert row["total_ns"] == sum(durations)
    assert row["med_ns"] == statistics.median(durations)
    assert row["std_ns"] == pytest.approx(statistics.stdev(durations))


def test_malformed_stream_is_a_serializable_error(capture: str) -> None:
    with closing(sqlite3.connect(capture)) as db, db:
        db.execute("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET streamId = x'ff'")
    result = read_timeline(capture)
    assert "streamId" in result["error"]
    json.dumps(result, allow_nan=False)


def test_longest_gap_covers_hidden_events_and_window_edges(capture: str) -> None:
    def longest(start: float, end: float) -> object:
        return read_timeline(capture, start_us=start, end_us=end, limit=1)["timeline"][
            "longest_gap"
        ]

    assert longest(0, 17) == {"start_us": 15, "end_us": 16, "duration_us": 1}
    assert longest(0, 15) is None
    assert longest(4, 15.25) == {"start_us": 15, "end_us": 15.25, "duration_us": 0.25}
    assert longest(15.5, 17) == {"start_us": 15.5, "end_us": 16, "duration_us": 0.5}
    assert longest(15, 16) == {"start_us": 15, "end_us": 16, "duration_us": 1}


def test_summary_of_gap_without_kernels(capture: str) -> None:
    result = inspect_nsight(capture, start_us=15.25, end_us=16)
    assert result["diagnosis"]["focus"] == "gap"
    assert result["diagnosis"]["hotspot"] is None
    assert "100.0% of the window has no recorded work" in result["summary"]
    assert "Longest gap · 0.750 µs at 15.250 µs" in result["summary"]


def test_alternate_schema_and_large_timestamps(tmp_path: Path) -> None:
    path = tmp_path / "other.sqlite"
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            CREATE TABLE CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL (deviceId, start, end, name);
            INSERT INTO CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL
                VALUES (0, 1700000000000000000, 1700000000000000001, 'x');
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (deviceId, start, end);
            INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (2, 5, 50);
        """)
    kernel = read_timeline(str(path))
    assert kernel["timeline"]["busy_us"] == 0.001
    assert kernel["kernels"][0]["name"] == "x"
    copy = read_timeline(str(path), device=2)
    assert copy["kernels"] == []
    assert copy["timeline"]["events"][0]["stream"] is None
    assert copy["timeline"]["copy_us"] == 0.045
    assert copy["memory_transfers"]["copies"][0]["bytes"] is None


def test_kernel_identity_survives_long_common_prefixes(tmp_path: Path) -> None:
    path = tmp_path / "templates.sqlite"
    prefix = "void elementwise_kernel<" + "Tensor, " * 25
    names = [prefix + "Multiply>()", prefix + "Add>()"]
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE StringIds (id INTEGER, value TEXT)")
        db.executemany("INSERT INTO StringIds VALUES (?, ?)", enumerate(names))
        db.executescript("""
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL
                (deviceId, start, end, demangledName, shortName, mangledName);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
                (0, 100, 300, 0, 'elementwise_kernel', NULL),
                (0, 300, 400, 1, 'elementwise_kernel', NULL),
                (0, 400, 410, NULL, 'elementwise_kernel', '_Z18elementwise_kernel');
        """)
    result = read_timeline(str(path))
    expected = [*names, "_Z18elementwise_kernel"]
    assert [row["name"] for row in result["kernels"]] == expected
    assert [event["name"] for event in result["timeline"]["events"]] == expected


@pytest.mark.parametrize(
    ("device", "start", "end", "limit"),
    [
        (-1, None, None, 1),
        (9, None, None, 1),
        (0, 0, 0, 1),
        (0, 2, 1, 1),
        (0, -1, 1, 1),
        (0, math.nan, None, 1),
        (0, None, math.inf, 1),
        (0, 17, None, 1),
        (0, None, None, 0),
        (0, None, None, 100001),
    ],
)
def test_invalid_requests(
    capture: str, device: int, start: float | None, end: float | None, limit: int
) -> None:
    assert "error" in read_timeline(capture, device, start, end, limit)


def test_missing_and_malformed_files(tmp_path: Path) -> None:
    path = tmp_path / "missing.sqlite"
    assert "error" in read_timeline(str(path))
    assert not path.exists()
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start, end)")
    assert "deviceId" in read_timeline(str(path))["error"]
    path.write_text("invalid SQLite")
    assert "error" in read_timeline(str(path))


def test_mcp_paging_and_report_use_identical_windows(capture: str, tmp_path: Path) -> None:
    file = tmp_path / "trace.html"
    start, end = 2.0, 10.0
    page = inspect_nsight(capture, view="timeline", limit=2, start_us=start, end_us=end)
    assert page["next_offset"] == 2
    rest = inspect_nsight(capture, view="timeline", offset=2, start_us=start, end_us=end)
    assert rest["next_offset"] is None
    assert report_results([capture], str(file), start_us=start, end_us=end)["workloads"] == 1
    match = re.search(r'id="runs"[^>]*>(.*?)</script>', file.read_text(), re.DOTALL)
    assert match
    (profile,) = json.loads(match[1])
    assert profile["timeline"]["events"] == page["timeline"]["events"] + rest["timeline"]["events"]
    assert (
        profile["timeline"]["busy_us"] == rest["timeline"]["busy_us"] == page["timeline"]["busy_us"]
    )
    assert inspect_nsight(capture, view="timeline", offset=100001)["timeline"]["events"] == []
