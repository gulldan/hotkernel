"""Validate trace-window speedup ceilings through the public Nsight query."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from typing import TYPE_CHECKING

import pytest
from jsonschema import Draft202012Validator

from hotkernel.mcp_catalog import CATALOG, output_schema
from hotkernel.profiling.insights import inspect_nsight
from hotkernel.profiling.timeline import read_timeline

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def trace(tmp_path: Path) -> str:
    path = tmp_path / "parallel.sqlite"
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (deviceId, streamId, start, end, name);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
                (0, 1, 0, 8000, 'matmul'), (0, 2, 6000, 11000, 'reduce'),
                (0, 1, 17000, 20000, 'add'), (1, 1, 0, 30000, 'other');
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (deviceId, streamId, start, end);
            INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES
                (0, 3, 1000, 4000), (0, 3, 8000, 13000), (0, 4, 12000, 15000);
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMSET (deviceId, streamId, start, end);
            INSERT INTO CUPTI_ACTIVITY_KIND_MEMSET VALUES (0, 5, 14000, 16000);
        """)
    return str(path)


def test_trace_limits_use_unions_across_streams(trace: str) -> None:
    result = inspect_nsight(trace, limit=1)
    Draft202012Validator(output_schema(CATALOG["inspect_nsight"])).validate(result)
    coverage = result["timeline"]["coverage"]
    assert coverage["kernel_pct"] == 70
    assert coverage["idle_pct"] == 5
    assert coverage["exposed_copy_us"] == 4
    assert coverage["exposed_copy_pct"] == 20
    assert coverage["ideal_speedup_x"] == pytest.approx(
        {
            "gaps": 20 / 19,
            "exposed_copies": 20 / 16,
            "gaps_and_exposed_copies": 20 / 15,
        }
    )
    assert "Selected trace window only" in result["summary"]
    assert "SM utilization is unknown" in result["summary"]
    assert "overlap memsets" in result["summary"]
    assert "1.3333" in result["summary"]
    page = inspect_nsight(trace, view="timeline", offset=2, limit=1)
    assert page["timeline"]["coverage"] == coverage
    patterns = inspect_nsight(trace, view="patterns")
    assert patterns["breakdown"]["exposed_copy_us"] == coverage["exposed_copy_us"]


@pytest.mark.parametrize(
    ("start", "end", "shares", "ratio"),
    [
        (1, 4, (100, 0, 0), 1),
        (10, 14, (25, 0, 75), 4),
        (11, 14, (0, 0, 100), None),
        (15, 16, (0, 0, 0), 1),
        (16, 17, (0, 100, 0), None),
        (16.999, 17.001, (50, 50, 0), 2),
    ],
)
def test_clipped_window_limits(
    trace: str, start: float, end: float, shares: tuple[int, int, int], ratio: int | None
) -> None:
    result = inspect_nsight(trace, start_us=start, end_us=end)
    json.dumps(result, allow_nan=False)
    coverage = result["timeline"]["coverage"]
    kernel, idle, copies = shares
    assert coverage["kernel_pct"] == kernel
    assert coverage["idle_pct"] == idle
    assert coverage["exposed_copy_pct"] == copies
    limits = coverage["ideal_speedup_x"]
    assert limits["gaps_and_exposed_copies"] == ratio
    assert (limits["gaps"] is None) == (idle == 100)
    assert (limits["exposed_copies"] is None) == (copies == 100)


def test_partial_saved_profile_does_not_invent_activity(trace: str, tmp_path: Path) -> None:
    data = read_timeline(trace, limit=1)
    for name in ("patterns", "copy_us", "kernel_us"):
        del data["timeline"][name]
    path = tmp_path / "partial.json"
    path.write_text(json.dumps(data))
    coverage = inspect_nsight(str(path))["timeline"]["coverage"]
    assert coverage["idle_pct"] == 5
    assert "kernel_pct" not in coverage
    assert "exposed_copy_pct" not in coverage
    assert coverage["ideal_speedup_x"] == {"gaps": pytest.approx(20 / 19)}
    data["timeline"]["idle_us"] += 1
    path.write_text(json.dumps(data))
    assert "coverage" not in inspect_nsight(str(path))["timeline"]
