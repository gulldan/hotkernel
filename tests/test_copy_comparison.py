"""Direction-level transfer comparisons for complete, comparable Systems measurements."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from typing import TYPE_CHECKING, Any

import pytest

from hotkernel.profiling.copy_comparison import compare_copies
from hotkernel.profiling.timeline import read_timeline

if TYPE_CHECKING:
    from pathlib import Path


def _profile(*rows: tuple[str, int, int | None]) -> dict[str, Any]:
    copies = [{"direction": d, "events": n, "bytes": size} for d, n, size in rows]
    return {"tool": "nsys", "memory_transfers": {"copies": copies}}


def test_units_and_aliases_match_by_route_in_both_orders() -> None:
    before = _profile(("DtoH", 10, 80 * 1024**2), ("Host-to-Device", 10, 80 * 1024**2))
    after = _profile(("HtoD", 10, 20 * 1024**2), ("Device-to-Host", 10, 160 * 1024))
    upload, download = compare_copies(before, after)
    assert upload["direction"] == "CPU → GPU"
    assert upload["summary"] == "CPU → GPU  80 MiB → 20 MiB · 10 copies each"
    assert upload["delta_bytes"] == -60 * 1024**2
    assert download["direction"] == "GPU → CPU"
    assert download["summary"] == "GPU → CPU  80 MiB → 160 KiB · 10 copies each"
    assert download["after"] == {"events": 10, "bytes": 163840, "avg_bytes": 16384}
    assert compare_copies(after, before)[1]["delta_bytes"] == -download["delta_bytes"]


def test_matching_groups_use_weighted_counts_and_expose_changes() -> None:
    before = _profile(("HtoD", 3, 300), ("Host-to-Device", 1, 500), ("DtoD", 6, 400))
    after = _profile(("HtoD", 1, 1536))
    (upload,) = compare_copies(before, after)
    assert upload["before"] == {"events": 4, "bytes": 800, "avg_bytes": 200}
    assert upload["after"] == {"events": 1, "bytes": 1536, "avg_bytes": 1536}
    assert upload["summary"] == "CPU → GPU  800 B → 1.5 KiB · copies changed 4 → 1"
    assert "speedup" not in upload["summary"]
    assert len(upload["summary"]) <= 80


@pytest.mark.parametrize(
    "change",
    [
        {"bytes": None},
        {"bytes": True},
        {"bytes": -1},
        {"events": False},
        {"events": 0},
        {"events": 1.5},
        {"device_id": 2},
    ],
)
def test_partial_or_unmatched_groups_suppress_only_one_direction(change: dict[str, object]) -> None:
    before = _profile(("HtoD", 1, 1024), ("DtoH", 1, 4096))
    after = _profile(("HtoD", 1, 100), ("Host-to-Device", 1, 200), ("DtoH", 1, 0))
    after["memory_transfers"]["copies"][1].update(change)
    (download,) = compare_copies(before, after)
    assert download["summary"] == "GPU → CPU  4 KiB → 0 B · 1 copy each"


def test_missing_traffic_is_not_zero_volume() -> None:
    before = _profile(("DtoH", 5, 512))
    assert compare_copies(before, _profile(("HtoD", 5, 512))) == []
    assert compare_copies(before, {}) == []
    assert compare_copies(before, {**before, "tool": "ncu"}) == []
    assert compare_copies(before, {"memory_transfers": {"copies": None}}) == []


def test_overlapping_time_is_not_summed_or_inferred_from_other_directions() -> None:
    before = _profile(("HtoD", 2, 512), ("Host-to-Device", 1, 256))
    after = _profile(("HtoD", 2, 768))
    before["memory_transfers"]["timings"] = {
        "HtoD": {"active_us": 11, "exposed_us": 2},
        "Host-to-Device": {"active_us": 4, "exposed_us": 1},
    }
    after["memory_transfers"]["timings"] = {
        "HtoD": {"active_us": 10, "exposed_us": 11},
        "DtoH": {"active_us": 20, "exposed_us": 5},
    }
    (row,) = compare_copies(before, after)
    assert "active_us" not in row["before"]
    assert "exposed_us" not in row["after"]
    assert row["delta_bytes"] == 0


def test_window_clipping_skips_partial_copies_but_paging_keeps_union_times(tmp_path: Path) -> None:
    path = tmp_path / "window.sqlite"
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            CREATE TABLE ENUM_CUDA_MEMCPY_OPER (id, label);
            INSERT INTO ENUM_CUDA_MEMCPY_OPER VALUES (1, 'HtoD'), (2, 'DtoH');
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY
                (deviceId, streamId, start, end, copyKind, bytes);
            INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES
                (0, 1, 0, 5000, 1, 8192), (0, 1, 5000, 14000, 2, 2048),
                (0, 2, 10000, 16000, 2, 4096);
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (deviceId, streamId, start, end, name);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (0, 3, 9000, 11000, 'gemm');
        """)
    full = read_timeline(str(path), limit=1)
    clipped = read_timeline(str(path), start_us=2, offset=2, limit=1)
    assert full["timeline"]["truncated"]
    (download,) = compare_copies(full, clipped)
    assert download["direction"] == "GPU → CPU"
    assert download["before"] == download["after"]
    assert download["after"] == {
        "events": 2,
        "bytes": 6144,
        "avg_bytes": 3072,
        "active_us": 11,
        "exposed_us": 9,
    }
