"""Per-launch evidence in a Systems window, independent of display pagination."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from typing import TYPE_CHECKING

import pytest

from hotkernel.profiling import geometry
from hotkernel.profiling.insights import inspect_nsight
from hotkernel.profiling.timeline import read_timeline

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def trace(tmp_path: Path) -> str:
    path = tmp_path / "launches.sqlite"
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            CREATE TABLE TARGET_INFO_GPU (id, cuDevice, smCount);
            INSERT INTO TARGET_INFO_GPU VALUES (0, 0, 24), (1, 1, 48);
            CREATE TABLE CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL (
                deviceId, streamId, start, end, name, gridX, gridY, gridZ,
                blockX, blockY, blockZ, greenContextId
            );
            INSERT INTO CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL VALUES
                (0, 1, 0, 10000, 'gemm', 4, 3, 2, 32, 2, 2, 0),
                (1, 1, 1000, 7000, 'gemm', 4, 3, 2, 32, 2, 2, 0),
                (1, 1, 7000, 8000, 'gemm', 4, 3, 2, 32, 2, 2, 0),
                (1, 2, 3000, 9000, 'gemm', 8, 3, 2, 32, 1, 2, 0),
                (1, 3, 3000, 8000, 'gemm', 1, 1, 1, 64, 1, 1, 7),
                (1, 4, 3000, 8000, 'gemm', 1, 1, 1, 0, 1, 1, 0),
                (1, 5, 3000, 8000, 'other', NULL, 1, 1, 64, 1, 1, 0);
        """)
    return str(path)


def test_layouts_use_all_streams_and_clipped_durations(trace: str) -> None:
    result = inspect_nsight(trace, view="kernels", device=1, start_us=2, end_us=7, limit=1)
    row = result["kernels"][0]
    assert row["calls"] == 5
    assert row["total_ns"] == 20000
    assert row["geometry"] == {
        "sm_count": 48,
        "measured_calls": 3,
        "measured_ns": 10000,
        "small_grid_calls": 2,
        "small_grid_ns": 5000,
        "hottest": {"grid": [4, 3, 2], "block": [32, 2, 2], "calls": 2, "total_ns": 5000},
    }
    assert "geometry" not in read_timeline(trace, device=1, limit=1)["kernels"][1]
    assert read_timeline(trace, device=0)["kernels"][0]["geometry"]["small_grid_ns"] == 0


@pytest.mark.parametrize(
    "sql",
    [
        "DROP TABLE TARGET_INFO_GPU",
        "ALTER TABLE TARGET_INFO_GPU DROP COLUMN smCount",
        "INSERT INTO TARGET_INFO_GPU VALUES (1, 1, 10)",
        "UPDATE TARGET_INFO_GPU SET cuDevice = 0",
        "UPDATE TARGET_INFO_GPU SET smCount = 1.5",
        "ALTER TABLE CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL DROP COLUMN blockZ",
    ],
)
def test_missing_or_ambiguous_device_keeps_kernel_times(trace: str, sql: str) -> None:
    with closing(sqlite3.connect(trace)) as db:
        db.executescript(sql)
    result = read_timeline(trace, device=1)
    assert result["kernels"][0]["calls"] == 5
    assert "geometry" not in result["kernels"][0]


def test_high_cardinality_omits_geometry(trace: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(geometry, "_MAX_LAYOUTS", 1)
    assert "geometry" not in read_timeline(trace, device=1)["kernels"][0]


def test_separate_costliest_small_grid(trace: str) -> None:
    row = inspect_nsight(trace, view="kernels", device=1, start_us=3)["kernels"][0]
    info = row["geometry"]
    assert info["hottest"]["grid"] == [8, 3, 2]
    target = info["hottest_small_grid"]
    assert target == {"grid": [4, 3, 2], "block": [32, 2, 2], "calls": 2, "total_ns": 4000}
    assert geometry.valid_geometry(row)
    target["grid"][0] *= 2
    assert not geometry.valid_geometry(row)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("sm_count", True),
        ("measured_calls", 0),
        ("small_grid_ns", 13001),
        ("small_grid_calls", 0),
        ("small_grid_ns", 42),
        ("hottest", {"grid": [48, 1, 1], "block": [1, 1, 1], "calls": 2, "total_ns": 7000}),
    ],
)
def test_reject_inconsistent_saved_launches(
    trace: str, tmp_path: Path, key: str, value: object
) -> None:
    result = read_timeline(trace, device=1)
    saved = tmp_path / "saved.json"
    saved.write_text(json.dumps(result))
    assert "error" not in inspect_nsight(str(saved), view="kernels")
    result["kernels"][0]["geometry"][key] = value
    saved.write_text(json.dumps(result))
    assert "geometry" in inspect_nsight(str(saved), view="kernels")["error"]
