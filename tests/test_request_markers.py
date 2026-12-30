"""Anonymous request timing on the same clock as Nsight Systems CUDA activity."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import sys
from contextlib import closing
from typing import TYPE_CHECKING, Any

import pytest
from mcp import types

from hotkernel import cli, server
from hotkernel.profiling.insights import inspect_nsight

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def trace(tmp_path: Path) -> Path:
    path = tmp_path / "one ?pass.sqlite"
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start, end, deviceId);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (4000, 9000, 0), (800, 12000, 1);
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start, end, deviceId);
            INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (2000, 3000, 0), (800, 500, 0);
            CREATE TABLE NVTX_EVENTS(start, text, textId);
            CREATE TABLE StringIds(id INTEGER PRIMARY KEY, value);
            INSERT INTO StringIds VALUES (1, 'hotkernel:request:1:first'), (2, 'private-input');
            INSERT INTO NVTX_EVENTS VALUES
              (8000, 'hotkernel:request:1:end', NULL),
              (9000, 'hotkernel:request:0:end', NULL),
              (1000, 'hotkernel:request:0:start', NULL),
              (1200, 'private-id', NULL),
              (3000, 'hotkernel:request:1:start', NULL),
              (2000, 'hotkernel:request:0:first', NULL),
              (5000, NULL, 1),
              (5100, NULL, 2);
        """)
    return path


def _query(trace: Path, **kwargs: Any) -> dict[str, Any]:  # noqa: ANN401 -- exercise invalid inputs
    return inspect_nsight(str(trace), view="requests", **kwargs)


def _edit(trace: Path, sql: str) -> None:
    with closing(sqlite3.connect(trace)) as db:
        db.executescript(sql)


def test_requests_share_origin_with_timeline_and_page_in_submission_order(trace: Path) -> None:
    original = trace.read_bytes()
    head = _query(trace, limit=1)
    assert head["requests"] == [
        {
            "trace_index": 0,
            "start_us": -1,
            "first_us": 0,
            "end_us": 7,
            "ttft_us": 1,
            "elapsed_us": 8,
        }
    ]
    assert head["limit"] == head["next_offset"] == 1
    assert head["offset"] == 0
    assert head["matched"] == 2
    assert head["request_stats"] == {
        "peak_active": 2,
        "ttft_p95_us": 1.95,
        "elapsed_p95_us": 7.85,
    }
    tail = _query(trace, offset=head["next_offset"], limit=1)
    assert tail["requests"] == [
        {"trace_index": 1, "start_us": 1, "first_us": 3, "end_us": 6, "ttft_us": 2, "elapsed_us": 5}
    ]
    assert tail["next_offset"] is None
    assert tail["request_stats"] == head["request_stats"]
    assert "private-id" not in json.dumps([head, tail])
    assert "private-input" not in json.dumps([head, tail])
    empty = _query(trace, offset=2)
    assert empty["requests"] == []
    assert empty["next_offset"] is None
    assert empty["request_stats"] == head["request_stats"]
    other = _query(trace, device=1)
    assert other["requests"][0]["start_us"] == 0.2
    assert other["request_stats"] == head["request_stats"]
    assert trace.read_bytes() == original


def test_touching_intervals_and_unregistered_marker_text(trace: Path) -> None:
    _edit(
        trace,
        """
        UPDATE NVTX_EVENTS SET text='hotkernel:request:1:first' WHERE textId=1;
        UPDATE NVTX_EVENTS SET start=3000 WHERE text='hotkernel:request:0:end';
        DROP TABLE StringIds;
        ALTER TABLE NVTX_EVENTS DROP COLUMN textId;
    """,
    )
    assert _query(trace)["request_stats"]["peak_active"] == 1


def test_registered_strings_only_and_single_request(trace: Path) -> None:
    _edit(
        trace,
        """
        DELETE FROM NVTX_EVENTS;
        INSERT INTO StringIds VALUES (3,'hotkernel:request:0:start'),
           (4,'hotkernel:request:0:first'), (5,'hotkernel:request:0:end');
        INSERT INTO NVTX_EVENTS VALUES (500,NULL,3), (4500,NULL,4), (4500,NULL,5);
        ALTER TABLE NVTX_EVENTS DROP COLUMN text;
    """,
    )
    assert _query(trace)["request_stats"] == {
        "peak_active": 1,
        "ttft_p95_us": 4,
        "elapsed_p95_us": 4,
    }


@pytest.mark.parametrize(
    ("sql", "error"),
    [
        ("DROP TABLE NVTX_EVENTS", "No HotKernel"),
        ("DELETE FROM NVTX_EVENTS", "No HotKernel"),
        ("DELETE FROM NVTX_EVENTS WHERE textId = 1", "Incomplete"),
        ("DELETE FROM NVTX_EVENTS WHERE text GLOB '*:0:*'", "Incomplete"),
        ("INSERT INTO NVTX_EVENTS VALUES(2000,NULL,1)", "Duplicate"),
        ("UPDATE NVTX_EVENTS SET start=9999 WHERE textId=1", "out of order"),
        ("UPDATE NVTX_EVENTS SET start=-100 WHERE textId=1", "out of order"),
        ("UPDATE NVTX_EVENTS SET start=99 WHERE text LIKE '%:1:start'", "out of order"),
        ("UPDATE NVTX_EVENTS SET start=0.1 WHERE textId=1", "Invalid"),
        ("INSERT INTO NVTX_EVENTS VALUES(2,'hotkernel:request:private:start',NULL)", "Invalid"),
    ],
)
def test_bad_markers_reject_the_whole_pass(trace: Path, sql: str, error: str) -> None:
    _edit(trace, sql)
    result = _query(trace, limit=1)
    assert error in result["error"]
    assert "private" not in result["error"]
    assert "requests" not in result


@pytest.mark.parametrize(
    "flags",
    [
        {"device": 2},
        {"device": -1},
        {"device": False},
        {"start_us": 0},
        {"end_us": 9},
        {"kernel": "gemm"},
        {"limit": 101},
        {"offset": -1},
        {"baseline_file": "file"},
    ],
)
def test_invalid_request_options(trace: Path, flags: dict[str, Any]) -> None:
    assert "error" in _query(trace, **flags)


def test_non_sqlite_and_missing_files_are_never_created(tmp_path: Path) -> None:
    path = tmp_path / "missing.sqlite"
    assert "SQLite" in _query(path)["error"]
    assert not path.exists()
    path.write_bytes(b"invalid")
    assert "SQLite" in _query(path)["error"]
    assert "SQLite" in _query(path.with_suffix(".nsys-rep"))["error"]


def test_read_only_mcp_request_page(trace: Path) -> None:
    service = server._mcp_server(offline=True, reports_only=True)
    query = {"result_file": str(trace), "view": "requests", "limit": 1}
    result = asyncio.run(service.call_tool("inspect_nsight", query))
    assert isinstance(result, types.CallToolResult)
    assert not result.is_error
    assert result.structured_content == _query(trace, limit=1)
    assert isinstance(result.content[0], types.TextContent)
    assert "First token p95" in result.content[0].text


def test_request_cli_summary(
    trace: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["hotkernel", "nsight", str(trace), "--view", "requests", "--summary"]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 0
    assert "2 requests · peak 2 active" in capsys.readouterr().out
