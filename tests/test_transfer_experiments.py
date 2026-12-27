"""Measurements used to prioritize host transfers, including overlapping streams."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from typing import TYPE_CHECKING

import pytest

from hotkernel.profiling.insights import inspect_nsight
from hotkernel.profiling.timeline import read_timeline
from hotkernel.profiling.transfer_advice import transfer_experiments

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def transfers(tmp_path: Path) -> str:
    path = tmp_path / "trace.sqlite"
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            CREATE TABLE ENUM_CUDA_MEMCPY_OPER (id, label);
            INSERT INTO ENUM_CUDA_MEMCPY_OPER VALUES (1, 'Host-to-Device'), (2, 'DtoH');
            CREATE TABLE ENUM_CUDA_MEM_KIND (id, label);
            INSERT INTO ENUM_CUDA_MEM_KIND VALUES (3, 'Pageable'), (7, 'Pinned'), (8, 'Device');
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY
                (deviceId, streamId, start, end, copyKind, bytes, srcKind, dstKind);
            INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES
                (0, 1, 2000, 12000, 1, 131072, 3, 8),
                (0, 2, 8000, 14000, 1, 393216, 3, 8),
                (0, 3, 9000, 15000, 2, 1048576, 8, 7),
                (0, 4, 15000, 20000, 2, 1048576, 8, 7);
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (deviceId, streamId, start, end, name);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
                (0, 5, 0, 5000, 'add'), (0, 5, 10000, 13000, 'add');
        """)
    return str(path)


def test_directional_coverage_uses_all_streams_and_events(transfers: str) -> None:
    data = read_timeline(transfers, limit=1, offset=3)
    assert data["timeline"]["truncated"]
    upload, download = transfer_experiments(data)
    assert upload.operations == ("CPU", "GPU")
    assert download.operations == ("GPU", "CPU")
    assert upload.kind == "preprocess"
    assert download.kind == "postprocess"
    assert upload.measurements == {
        "direction": "Host-to-Device",
        "events": 2,
        "bytes": 524288,
        "avg_bytes": 262144,
        "events_per_ms": 100,
        "active_us": 12,
        "exposed_us": 6,
        "exclusive_us": 4,
        "pageable_events": 2,
        "pinned_events": 0,
    }
    assert upload.change.startswith("If CPU normalization")
    assert upload.change.index("normalize on the GPU") < upload.change.index("pinned")
    assert "256.0 KiB average" in upload.evidence
    assert "outside kernels" in upload.evidence
    assert download.measurements is not None
    assert download.measurements["active_us"] == 11
    assert download.measurements["exposed_us"] == 8
    assert download.measurements["exclusive_us"] == 6
    assert download.measurements["pinned_events"] == 2
    assert download.change.startswith("If the CPU only needs argmax")
    assert "pinned" not in download.change
    assert data["timeline"]["patterns"]["exposed_copy_us"] == 12
    assert upload.target_us is download.target_us is None


@pytest.mark.parametrize(
    "change",
    [
        "DROP TABLE ENUM_CUDA_MEM_KIND",
        "UPDATE CUPTI_ACTIVITY_KIND_MEMCPY SET srcKind = 7 WHERE streamId = 2",
        "UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET end = 20000 WHERE start = 0",
    ],
)
def test_pin_suggestion_needs_pageable_memory_and_exposed_time(transfers: str, change: str) -> None:
    with closing(sqlite3.connect(transfers)) as db, db:
        db.execute(change)
    upload, _ = transfer_experiments(read_timeline(transfers))
    for term in ("pinned", "async"):
        assert term not in (upload.title + upload.change).lower()


def test_clipped_endpoint_suppresses_only_that_direction(transfers: str) -> None:
    (download,) = transfer_experiments(read_timeline(transfers, start_us=3))
    assert download.kind == "postprocess"
    assert download.measurements is not None
    assert download.measurements["events_per_ms"] == pytest.approx(2000 / 17)


def test_many_small_copies_can_be_batched_even_without_kernels(transfers: str) -> None:
    with closing(sqlite3.connect(transfers)) as db, db:
        db.execute("DELETE FROM CUPTI_ACTIVITY_KIND_MEMCPY")
        db.execute("DELETE FROM CUPTI_ACTIVITY_KIND_KERNEL")
        db.executemany(
            "INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (0, 3, ?, ?, 2, 512, 8, 3)",
            [(i * 1000, i * 1000 + 500) for i in range(48)],
        )
    (download,) = inspect_nsight(transfers, view="pipeline")["pipeline"]
    assert download["title"] == "Batch small downloads"
    assert "512 B average" in download["evidence"]
    assert "packing" in download["verify"]
    assert download["measurements"]["exposed_us"] == 24


def test_saved_groups_do_not_share_window_wide_exposed_time() -> None:
    upload = {"events": 3, "bytes": 393216, "direction": "HtoD"}
    download = {"events": 2, "bytes": 262144, "direction": "Device-to-Host"}
    window = {"copy_us": 50, "patterns": {"exposed_copy_us": 40}}
    result = transfer_experiments(
        {"memory_transfers": {"copies": [download, upload]}, "timeline": window}
    )
    assert [tip.kind for tip in result] == ["preprocess", "postprocess"]
    assert all(
        tip.measurements is not None and "exposed_us" not in tip.measurements for tip in result
    )
    (only,) = transfer_experiments({"memory_transfers": {"copies": [upload]}, "timeline": window})
    assert only.measurements is not None
    assert only.measurements["exposed_us"] == 40
    assert "pinned" not in only.change


@pytest.mark.parametrize(
    "update",
    [
        {"direction": "Device-to-Device"},
        {"bytes": None},
        {"events": True},
        {"bytes": -1},
        {"events": 2, "bytes": 1024},
        {"events": 1},
    ],
)
def test_skip_incomplete_or_uninformative_groups(update: dict[str, object]) -> None:
    row = {"events": 20, "bytes": 10485760, "direction": "HtoD", **update}
    assert transfer_experiments({"memory_transfers": {"copies": [row]}}) == []


def test_copy_scenario_only_models_time_exclusive_to_the_heavier_direction(transfers: str) -> None:
    result = inspect_nsight(transfers, view="opportunities", reduction_pct=50)
    lead = next(row for row in result["opportunities"] if row["kind"] == "copy")
    assert lead["measurements"]["direction"] == "DtoH"
    assert lead["measurements"]["exposed_us"] == 8
    assert lead["target_us"] == 6
    assert lead["scenario"]["saved_us"] == 3
    assert lead["scenario"]["projected_us"] == 17


def test_no_direction_claims_a_shared_interval(transfers: str) -> None:
    with closing(sqlite3.connect(transfers)) as db, db:
        db.execute("UPDATE CUPTI_ACTIVITY_KIND_MEMCPY SET start = 0, end = 20000")
    result = inspect_nsight(transfers, view="opportunities", reduction_pct=100)
    lead = result["opportunities"][0]
    assert lead["measurements"]["exclusive_us"] == 0
    assert lead["target_us"] is None
    assert "scenario" not in lead


def test_memset_counts_as_other_work_outside_kernels(transfers: str) -> None:
    with closing(sqlite3.connect(transfers)) as db:
        db.executescript("""
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMSET (deviceId,streamId,start,end,bytes);
            INSERT INTO CUPTI_ACTIVITY_KIND_MEMSET VALUES (0, 6, 18000, 22000, 4096);
        """)
    data = read_timeline(transfers)
    measured = data["memory_transfers"]["timings"]["DtoH"]
    assert measured["active_us"] == 11
    assert measured["exposed_us"] == 8
    assert measured["exclusive_us"] == 4


@pytest.mark.parametrize(
    ("stream", "expected"),
    [
        (None, True),
        (3, True),
        (1, False),
    ],
)
def test_upload_advice_changes_only_after_linked_gpu_work(
    transfers: str, stream: int | None, *, expected: bool
) -> None:
    with closing(sqlite3.connect(transfers)) as db:
        db.executescript("""
            DELETE FROM CUPTI_ACTIVITY_KIND_MEMCPY;
            DELETE FROM CUPTI_ACTIVITY_KIND_KERNEL;
        """)
        for i in range(3):
            start = i * 50000
            db.execute(
                "INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (0,1,?,?,1,131072,3,8)",
                (start, start + 1000),
            )
            if stream is not None:
                db.execute(
                    "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (0,?,?,?,'other')",
                    (stream, start + 2000, start + 3000),
                )
            db.executemany(
                "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (0,1,?,?,?)",
                [
                    (start + 12000 + j * 2000, start + 13000 + j * 2000, k)
                    for j, k in enumerate(("direct_copy_kernel", "sub", "mul"))
                ],
            )
        db.commit()
    rows = inspect_nsight(transfers, view="pipeline")["pipeline"]
    first = rows[0]
    if expected:
        assert first["measurements"]["affine_after_upload"] == 3
        assert first["title"] == "Test pinned input buffers"
        assert "Include the CPU copy" in first["change"]
        assert "normalize on the GPU" not in first["change"]
    else:
        assert "affine_after_upload" not in first["measurements"]
        assert "normalize on the GPU" in first["change"]
