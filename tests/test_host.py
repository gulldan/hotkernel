"""Nsight host evidence uses real process/thread and time boundaries."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from typing import TYPE_CHECKING

import pytest

from hotkernel.profiling.timeline import read_timeline

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def trace(tmp_path: Path) -> str:
    path = tmp_path / "host.sqlite"
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT);
            INSERT INTO StringIds VALUES (1, 'cudaLaunchKernel_v7000'),
                (2, 'cudaDeviceSynchronize_v3020'), (3, 'cudaStreamSynchronize'),
                (4, 'inner');
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL
                (deviceId, streamId, start, end, globalPid, correlationId, name);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
                (0, 1, 10000, 14000, 16777216, 11, 'outer'),
                (0, 2, 11000, 13000, 16777216, 12, 'nested'),
                (0, 3, 20000, 22000, 16777216, 13, 'after'),
                (0, 4, 23000, 24000, 16777216, 14, 'tail');
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start, end, globalTid, correlationId, nameId);
            INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES
                (16000, 17000, 16777217, 13, 1),
                (6000, 7000, 16777217, 14, 1),
                (15000, 19000, 33554433, 13, 1),
                (2000, 16000, 16777217, 20, 2),
                (13000, 26000, 16777218, 21, 3),
                (13000, 26000, 33554433, 22, 3);
            CREATE TABLE NVTX_EVENTS (start, end, globalTid, endGlobalTid, text, textId);
            INSERT INTO NVTX_EVENTS VALUES
                (0, 24000, 16777217, NULL, 'outer', NULL),
                (15000, 17000, 16777217, NULL, NULL, 4),
                (15900, 16500, 16777218, NULL, 'different thread', NULL),
                (15900, 16500, 16777217, 16777218, 'async', NULL);
        """)
    return str(path)


def test_host_process_thread_and_bounds(trace: str) -> None:
    timeline = read_timeline(trace, offset=3, limit=1)["timeline"]
    first, last = timeline["gaps"]
    assert timeline["longest_gap"] == {"start_us": 4, "end_us": 10, "duration_us": 6}
    assert first["before"]["name"] == "outer"
    assert first["after"]["name"] == "after"
    assert first["api"] == {
        "name": "cudaLaunchKernel_v7000",
        "correlation_id": 13,
        "start_us": 6,
        "end_us": 7,
        "gpu_delay_us": 4,
        "overlap_us": 1,
        "nvtx": "inner",
    }
    assert first["sync"] == {
        "name": "cudaDeviceSynchronize_v3020",
        "start_us": -8,
        "end_us": 6,
        "overlap_us": 2,
        "nvtx": "outer",
    }
    assert last["api"]["start_us"] == -4
    assert last["api"]["gpu_delay_us"] == 17
    assert last["sync"] is None
    host = timeline["host"]
    assert host["api_available"]
    assert host["matched_gaps"] == 2
    assert host["sync_calls"] == 2
    assert host["sync_us"] == 17
    assert host["top_sync"][0] == {"name": "cudaStreamSynchronize", "calls": 1, "total_us": 11}


def test_window_clips_sync_and_gaps(trace: str) -> None:
    timeline = read_timeline(trace, start_us=5, end_us=12.5)["timeline"]
    assert timeline["host"]["sync_us"] == 8.5
    first, last = timeline["gaps"]
    assert first["before"] is None
    assert first["sync"]["overlap_us"] == 1
    assert last["after"] is last["api"] is last["sync"] is None


def test_one_range_query_for_shared_launch_and_wait(
    trace: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    with closing(sqlite3.connect(trace)) as db, db:
        db.executescript("""
            UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET correlationId=13 WHERE correlationId=14;
            UPDATE CUPTI_ACTIVITY_KIND_RUNTIME SET end=23500 WHERE correlationId=20;
        """)
    statements: list[str] = []
    with closing(sqlite3.connect(trace)) as db:
        db.set_trace_callback(statements.append)
        monkeypatch.setattr(sqlite3, "connect", lambda *_args, **_kwargs: db)
        gaps = read_timeline(trace)["timeline"]["gaps"]
    assert [g["api"]["nvtx"] for g in gaps] == ["inner", "inner"]
    assert [g["sync"]["nvtx"] for g in gaps] == ["outer", "outer"]
    assert [g["sync"]["overlap_us"] for g in gaps] == [6, 1]
    assert sum("FROM NVTX_EVENTS" in sql for sql in statements) == 1


@pytest.mark.parametrize(
    "ranges",
    [
        [(15000, 17000)],  # Duplicate innermost interval.
        [(14000, 18000), (13000, 16500)],  # A crossing interval beyond the first two matches.
    ],
)
def test_ambiguous_ranges_keep_api_without_label(trace: str, ranges: list[tuple[int, int]]) -> None:
    with closing(sqlite3.connect(trace)) as db, db:
        db.executemany(
            "INSERT INTO NVTX_EVENTS VALUES (?, ?, 16777217, NULL, 'conflict', NULL)", ranges
        )
    first, last = read_timeline(trace)["timeline"]["gaps"]
    assert first["api"]["nvtx"] is None
    assert first["api"]["correlation_id"] == 13
    assert last["api"]["nvtx"] == first["sync"]["nvtx"] == "outer"


def test_missing_nvtx_keeps_host_evidence(trace: str) -> None:
    with closing(sqlite3.connect(trace)) as db, db:
        db.execute("DROP TABLE NVTX_EVENTS")
    first = read_timeline(trace)["timeline"]["gaps"][0]
    assert first["api"]["nvtx"] is first["sync"]["nvtx"] is None
    assert first["sync"]["overlap_us"] == 2


@pytest.mark.parametrize(
    "statement",
    [
        "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (15000, 16000, 16777218, 13, 1)",
        "UPDATE CUPTI_ACTIVITY_KIND_RUNTIME SET start=21000, end=22000 WHERE correlationId=13",
        "DELETE FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE globalTid=16777217 AND correlationId=13",
        "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (0, 1, 20000, 21000, 16777216, 11, 'tie')",
        "UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET globalPid=NULL",
        "DROP TABLE CUPTI_ACTIVITY_KIND_RUNTIME",
        "DROP TABLE StringIds",
    ],
)
def test_uncertain_launch_is_not_attributed(trace: str, statement: str) -> None:
    with closing(sqlite3.connect(trace)) as db, db:
        db.execute(statement)
    timeline = read_timeline(trace)["timeline"]
    first = timeline["gaps"][0]
    assert first["api"] is first["sync"] is None
    if not timeline["host"]["api_available"]:
        assert timeline["host"]["sync_us"] is timeline["host"]["sync_calls"] is None


def test_top_five_include_ties_and_total_gap_without_host(trace: str) -> None:
    with closing(sqlite3.connect(trace)) as db, db:
        db.executemany(
            "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (1,1,?,?,NULL,NULL,'x')",
            [(k * 2000, k * 2000 + 1000) for k in range(9)],
        )
    timeline = read_timeline(trace, device=1, limit=1)["timeline"]
    assert [g["start_us"] for g in timeline["gaps"]] == [1, 3, 5, 7, 9]
    assert not timeline["host"]["api_available"]
    blank = read_timeline(trace, device=1, start_us=1, end_us=2)["timeline"]["gaps"][0]
    assert blank["before"] is blank["after"] is None
