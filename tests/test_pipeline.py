"""Trace and model inputs share the pipeline evidence shown to agents and users."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from typing import TYPE_CHECKING

import pytest

from hotkernel.explain import explain_result
from hotkernel.profiling.insights import inspect_nsight
from hotkernel.report import report_results

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def pipeline(tmp_path: Path) -> str:
    path = tmp_path / "pipeline.sqlite"
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (deviceId, streamId, start, end, name);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
                (0, 7, 5000, 25000, 'gemm_128x64'), (0, 7, 26000, 30000, 'sigmoid'),
                (0, 7, 45000, 65000, 'gemm_128x64'), (0, 7, 66000, 70000, 'sigmoid');
            CREATE TABLE ENUM_CUDA_MEMCPY_OPER (id, label);
            INSERT INTO ENUM_CUDA_MEMCPY_OPER VALUES
                (1, 'HtoD'), (2, 'Device-to-Host'), (3, 'Device-to-Device');
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY
                (deviceId, streamId, start, end, copyKind, bytes);
            INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES
                (0, 7, 0, 5000, 1, 131072), (0, 7, 30000, 35000, 2, 1048576),
                (0, 7, 35000, 40000, 3, 1048576), (0, 7, 40000, 45000, 1, 131072),
                (0, 7, 70000, 75000, 2, 1048576), (0, 7, 75000, 80000, 3, 1048576);
        """)
    return str(path)


def test_pipeline_page_keeps_evidence_without_estimating_speedup(pipeline: str) -> None:
    result = inspect_nsight(pipeline)
    before, fuse, after = result["diagnosis"]["pipeline"]
    assert before["kind"] == "preprocess"
    assert before["measurements"]["bytes"] == 262144
    assert fuse["kind"] == "fusion"
    assert fuse["measurements"]["repeats"] == 2
    assert fuse["operations"] == ["Matmul 128\N{MULTIPLICATION SIGN}64", "sigmoid"]
    assert "data flow" in fuse["verify"]
    assert after["kind"] == "postprocess"
    assert after["measurements"]["events"] == 2
    assert after["measurements"]["bytes"] == 2097152
    page = inspect_nsight(pipeline, view="pipeline", offset=1, limit=1)
    assert page["matched"] == 3
    assert page["pipeline"] == [fuse]
    assert page["next_offset"] == 2
    assert "sigmoid" in page["summary"]
    assert "scenario" not in fuse
    assert fuse["target_us"] is None


def test_clipped_copies_and_partial_or_small_batches_are_not_candidates(pipeline: str) -> None:
    assert inspect_nsight(pipeline, view="pipeline", start_us=3, end_us=48)["pipeline"] == []
    with closing(sqlite3.connect(pipeline)) as db, db:
        db.execute("UPDATE CUPTI_ACTIVITY_KIND_MEMCPY SET bytes = 512 WHERE copyKind = 2")
        db.execute("UPDATE CUPTI_ACTIVITY_KIND_MEMCPY SET bytes = NULL WHERE start = 0")
    (idea,) = inspect_nsight(pipeline, view="pipeline")["pipeline"]
    assert idea["kind"] == "fusion"


def test_saved_model_evidence_matches_escaped_html(tmp_path: Path) -> None:
    raw = tmp_path / "model.json"
    report = tmp_path / "model.html"
    model = {
        "device": {"name": "GPU"},
        "latency": {"p50_ms": 1, "p95_ms": 1, "n": 10},
        "profile": {
            "profiled_calls": 2,
            "kernels": [{"name": "Memcpy DtoH", "device_time_us": 5}],
            "cpu_stages": [
                {
                    "name": "postprocess: </script>",
                    "cpu_time_us": 40,
                    "device_time_us": 0,
                    "operations": ["aten::argmax"],
                }
            ],
        },
    }
    raw.write_text(json.dumps(model))
    data = explain_result(str(raw))
    (idea,) = data["diagnosis"]["pipeline"]
    assert idea["measurements"]["cpu_us_per_call"] == 20
    assert idea["title"] in data["summary"]
    assert report_results([str(raw)], str(report))["report"]
    html = report.read_text()
    assert "postprocess: </script>" not in html
    assert idea["title"] in html
    assert "GPU → CPU" in html or r"GPU \u2192 CPU" in html


def test_short_epilogue_does_not_outrank_the_expensive_producer(pipeline: str) -> None:
    with closing(sqlite3.connect(pipeline)) as db, db:
        db.execute("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET end=start+500 WHERE name='sigmoid'")
    report = inspect_nsight(pipeline, view="opportunities")
    first = report["opportunities"][0]
    assert first["kind"] == "kernel"
    assert "Matmul" in first["title"]
    tips = inspect_nsight(pipeline, view="pipeline")["pipeline"]
    activation = next(row for row in tips if row["kind"] == "fusion")
    assert activation["measurements"]["epilogue_us"] == 1


def test_small_shared_copy_groups_leave_the_direction_open(pipeline: str) -> None:
    report = inspect_nsight(pipeline, view="opportunities")
    copy = next(row for row in report["opportunities"] if row["kind"] == "copy")
    assert copy["target_us"] == 30
    assert "measurements" not in copy
