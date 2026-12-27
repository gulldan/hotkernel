"""Rank experiments and distinguish hypothetical savings from profiler measurements."""

from __future__ import annotations

import asyncio
import json
import math
import sqlite3
import subprocess
import sys
from contextlib import closing
from typing import TYPE_CHECKING, Any

import pytest
from mcp import ClientSession, StdioServerParameters, stdio_client, types

from hotkernel.profiling.insights import compare_profiles, inspect_nsight

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def repeated(tmp_path: Path) -> str:
    """Nine 2 µs kernels on one stream, with 1 µs between launches."""
    path = tmp_path / "repeated.sqlite"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("""
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL
                (deviceId, streamId, start, end, name, graphId, graphNodeId)
        """)
        db.executemany(
            "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (0, 1, ?, ?, ?, 0, 0)",
            [
                (3000 * i, 3000 * i + 2000, name)
                for i, name in enumerate(["add", "mul", "tanh"] * 3)
            ],
        )
    return str(path)


def test_replay_first_for_repeated_short_kernels_only_in_full_window(repeated: str) -> None:
    result = inspect_nsight(repeated)
    first = result["diagnosis"]["recommendation"]
    assert first == result["opportunities"][0]
    assert first["kind"] == "replay"
    assert first["title"] in result["summary"]
    assert first["verify"] in result["summary"]
    assert "scenario" not in first
    page = inspect_nsight(repeated, view="patterns", limit=1)
    assert page["patterns"][0]["kernels"] == ["add", "mul", "tanh"]
    assert page["patterns"][0]["repeats"] == 3
    assert page["breakdown"]["short_kernels"]["calls"] == 9
    partial = inspect_nsight(repeated, view="opportunities", end_us=17)
    assert all(row["kind"] != "replay" for row in partial["opportunities"])


@pytest.mark.parametrize(("graph", "node"), [(1, 0), (0, 1)])
def test_active_graph_replay_suggests_fusion_instead(repeated: str, graph: int, node: int) -> None:
    with closing(sqlite3.connect(repeated)) as db, db:
        db.execute(
            "UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET graphId = ?, graphNodeId = ?", (graph, node)
        )
    patterns = inspect_nsight(repeated, view="patterns")
    assert patterns["breakdown"]["graph_nodes"] == 9
    rows = inspect_nsight(repeated, view="opportunities")["opportunities"]
    assert "replay" not in {row["kind"] for row in rows}
    assert rows[0]["kind"] == "fusion"
    assert "scenario" not in rows[0]


def test_scenarios_are_separate_and_apply_to_the_selected_interval(repeated: str) -> None:
    first = inspect_nsight(repeated, view="opportunities", reduction_pct=25, limit=1)
    assert first["next_offset"] == 1
    (replay,) = first["opportunities"]
    scenario = replay["scenario"]
    assert scenario["target_us"] == 8
    assert scenario["window_us"] == 26
    assert scenario["saved_us"] == 2
    assert scenario["projected_us"] == 24
    assert scenario["window_reduction_pct"] == 7.692
    assert scenario["assumption"]
    rest = inspect_nsight(repeated, view="opportunities", offset=1)
    assert rest["next_offset"] is None
    assert first["matched"] == 1 + len(rest["opportunities"])
    assert all(
        item.get("scenario", {}).get("target") != scenario["target"]
        for item in rest["opportunities"]
    )
    kernel = next(item for item in rest["opportunities"] if item["kind"] == "kernel")
    assert kernel["scenario"]["saved_us"] == 3
    assert kernel["scenario"]["projected_us"] == 23
    gaps = inspect_nsight(repeated, view="gaps", limit=2)
    assert gaps["idle_us"] == 8
    assert gaps["next_offset"] == 2


@pytest.mark.parametrize(("end_us", "kind"), [(21, "kernel"), (22, "outlier")])
def test_outlier_requires_enough_observations(tmp_path: Path, end_us: int, kind: str) -> None:
    path = tmp_path / "calls.sqlite"
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (deviceId, streamId, start, end, name);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
                (0, 1, 0, 1000, 'gemm'), (0, 1, 1000, 21000, 'gemm'),
                (0, 1, 21000, 22000, 'gemm');
        """)
    result = inspect_nsight(str(path), view="opportunities", end_us=end_us)
    (action,) = result["opportunities"]
    assert action["kind"] == kind
    if kind == "outlier":
        assert "scenario" not in action


def test_only_exposed_copy_and_communication_get_multistream_projections(tmp_path: Path) -> None:
    path = tmp_path / "overlap.sqlite"
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (deviceId, streamId, start, end, name);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
                (0, 1, 0, 12000, 'gemm'), (0, 2, 6000, 20000, 'ncclAllReduce');
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (deviceId, streamId, start, end);
            INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (0, 3, 10000, 40000);
        """)
    result = inspect_nsight(str(path), view="opportunities", reduction_pct=100)
    copy, kernel, comm = result["opportunities"]
    assert copy["kind"] == "copy"
    assert copy["scenario"]["saved_us"] == 20
    assert comm["kind"] == "communication"
    assert comm["scenario"]["saved_us"] == 8
    assert kernel["kind"] == "kernel"
    assert "Matrix multiplication" in kernel["title"]
    assert "scenario" not in kernel
    diagnosis = inspect_nsight(str(path))["diagnosis"]
    assert diagnosis["focus"] == "copy"
    assert "20.000 µs" in diagnosis["headline"]
    assert diagnosis["hotspot"]["active_us"] == 12


def test_hotspot_uses_active_time_even_when_summed_ranking_differs(tmp_path: Path) -> None:
    path = tmp_path / "parallel.sqlite"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (deviceId, streamId, start, end, name)")
        db.executemany(
            "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (0, ?, 0, 10000, 'gemm')",
            [(i,) for i in range(10)],
        )
        db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (0, 1, 10000, 100000, 'tail')")
    result = inspect_nsight(str(path), limit=1)
    assert result["ranking"][0]["active_us"] == 10
    diagnosis = result["diagnosis"]
    assert diagnosis["hotspot"]["active_us"] == 90
    assert diagnosis["headline"] == "tail ran during 90.0% of the window"
    assert diagnosis["recommendation"]["title"] == "Target tail"


@pytest.mark.parametrize(("overlap", "focus"), [(0, "communication"), (80, "kernel")])
def test_collectives_are_ranked_only_by_exposed_time(
    tmp_path: Path, overlap: int, focus: str
) -> None:
    path = tmp_path / "collective.sqlite"
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript("""
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (deviceId, streamId, start, end, name);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (0, 1, 0, 100000, 'ncclAllReduce');
        """)
        if overlap:
            db.execute(
                "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (0, 2, 0, ?, 'gemm')",
                (1000 * overlap,),
            )
    result = inspect_nsight(str(path))
    diagnosis = result["diagnosis"]
    assert diagnosis["focus"] == diagnosis["recommendation"]["kind"] == focus
    assert [r["kind"] for r in result["opportunities"]] == (
        ["kernel", "communication"] if overlap else ["communication"]
    )
    assert result["opportunities"][-1]["target_us"] == 100 - overlap
    if overlap:
        assert diagnosis["hotspot"]["active_us"] == overlap
    else:
        assert diagnosis["hotspot"] is None
        assert "NCCL" in diagnosis["headline"]


def test_sequence_order_matters_even_with_the_same_kernel_names(tmp_path: Path) -> None:
    path = tmp_path / "order.sqlite"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (deviceId, streamId, start, end, name)")
        db.executemany(
            "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (0, 1, ?, ?, ?)",
            [
                (run * 100000 + 2000 * i, run * 100000 + 2000 * i + 1000, kernel)
                for run, seq in enumerate(["ABCD", "ACBD"] * 4)
                for i, kernel in enumerate(seq)
            ],
        )
    rows = inspect_nsight(str(path), view="patterns")["patterns"]
    assert [("".join(r["kernels"]), r["repeats"]) for r in rows] == [("ABCD", 4), ("ACBD", 4)]


def test_parallel_launches_of_same_kernel_count_once_against_gaps(tmp_path: Path) -> None:
    path = tmp_path / "parallel.sqlite"
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (deviceId, streamId, start, end, name);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
                (0, 1, 0, 10000, 'gemm'), (0, 2, 0, 10000, 'gemm'),
                (0, 1, 25000, 33000, 'tail');
        """)
    gemm, _ = inspect_nsight(str(path), view="kernels")["kernels"]
    assert gemm["total_ns"] == 20000
    assert gemm["active_us"] == 10
    result = inspect_nsight(str(path))
    assert result["timeline"]["kernel_us"] == 18
    assert result["timeline"]["idle_us"] == 15
    assert result["diagnosis"]["focus"] == "gap"
    assert result["opportunities"][0]["kind"] == "gaps"


def test_compare_reports_gap_share_in_each_measured_window(repeated: str, tmp_path: Path) -> None:
    path = tmp_path / "after.sqlite"
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (deviceId, streamId, start, end, name);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
                (0, 1, 0, 9000, 'a'), (0, 1, 11000, 20000, 'b');
        """)
    result = inspect_nsight(str(path), baseline_file=repeated)
    assert result["comparison"]["matched"] == 0
    before, after = result["comparison"]["windows"]
    assert before == {
        "duration_us": 26,
        "busy_us": 18,
        "idle_us": 8,
        "idle_pct": 30.769,
        "event_count": 9,
    }
    assert after == {
        "duration_us": 20,
        "busy_us": 18,
        "idle_us": 2,
        "idle_pct": 10,
        "event_count": 2,
    }
    text = result["summary"]
    assert "30.8% before" in text
    assert "10.0% after" in text
    assert "speedup" not in text.lower()
    assert max(map(len, text.splitlines())) <= 80


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("duration_us", 0),
        ("end_us", 22),
        ("busy_us", -1),
        ("idle_us", math.inf),
        ("idle_us", 1),
        ("event_count", True),
        ("event_count", 1.5),
    ],
)
def test_comparison_requires_two_valid_timelines(field: str, value: object) -> None:
    profile = {"tool": "nsys", "source": "trace", "kernels": []}
    timeline = {
        "start_us": 1,
        "end_us": 21,
        "duration_us": 20,
        "busy_us": 18,
        "idle_us": 2,
        "event_count": 2,
    }
    valid = {**profile, "timeline": timeline}
    invalid = {**profile, "timeline": {**timeline, field: value}}
    assert "windows" not in compare_profiles(valid, invalid)
    assert "windows" not in compare_profiles(profile, valid)


@pytest.mark.parametrize(
    ("launch_ns", "sync_thread", "expected"),
    [
        (18000, 16777217, "synchronization"),
        (18000, 16777218, "late_launch"),
        (500, 16777217, "gaps"),
    ],
)
def test_gap_advice_depends_on_submission_and_launch_thread(
    tmp_path: Path, launch_ns: int, sync_thread: int, expected: str
) -> None:
    path = tmp_path / "gap.sqlite"
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript("""
            CREATE TABLE StringIds (id, value);
            INSERT INTO StringIds VALUES (1, 'cudaLaunchKernel'), (2, 'cudaStreamSynchronize');
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL
                (deviceId, streamId, start, end, globalPid, correlationId, name);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
                (0, 1, 0, 2000, 16777216, 1, 'before'),
                (0, 1, 22000, 24000, 16777216, 2, 'after');
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start, end, globalTid, correlationId, nameId);
        """)
        db.executemany(
            "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, ?, ?, ?)",
            [(launch_ns, launch_ns + 500, 16777217, 2, 1), (3000, 17000, sync_thread, 3, 2)],
        )
        db.executemany(
            "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (0, 1, ?, ?, 16777216, NULL, ?)",
            [(24000 + 1000 * i, 25000 + 1000 * i, op) for i, op in enumerate(["x", "y"] * 3)],
        )
    page = inspect_nsight(str(path), view="gaps")
    (gap,) = page["gaps"]
    assert gap["api"]["start_us"] == launch_ns / 1000
    assert (gap["sync"] is not None) is (sync_thread == 16777217)
    assert page["host"]["matched_gaps"] == 1
    assert page["host"]["sync_calls"] == 1
    first, replay, *_ = inspect_nsight(str(path), view="opportunities")["opportunities"]
    assert first["kind"] == expected
    assert first["view"] == "gaps"
    assert replay["kind"] == "replay"
    assert "scenario" not in replay


@pytest.mark.parametrize("pct", [-0.1, 101, math.inf, math.nan, True])
def test_reject_invalid_reduction(repeated: str, pct: float) -> None:
    assert "error" in inspect_nsight(repeated, view="opportunities", reduction_pct=pct)


def test_reject_incompatible_filters(repeated: str) -> None:
    assert "error" in inspect_nsight(repeated, view="gaps", reduction_pct=0)
    assert "error" in inspect_nsight(repeated, view="opportunities", kernel="add")
    assert "error" in inspect_nsight(repeated, view="patterns", baseline_file=repeated)
    assert "error" in inspect_nsight(repeated, view="patterns", order_by="sm")


@pytest.mark.parametrize(
    ("row", "kind"),
    [
        ({}, "measure"),
        ({"metrics": {"dram_throughput_pct": 91, "sm_throughput_pct": 80}}, "memory"),
        ({"metrics": {"sm_throughput_pct": 90}}, "compute"),
        ({"top_stalls": [{"reason": "barrier", "share_pct": 42}]}, "stalls"),
        ({"top_stalls": [{"reason": "unknown", "share_pct": 85}]}, "measure"),
    ],
)
def test_compute_advice_has_no_wall_time_projection(
    tmp_path: Path, row: dict[str, Any], kind: str
) -> None:
    path = tmp_path / "profile.json"
    path.write_text(json.dumps({"tool": "ncu", "top": [{"name": "x", "duration_us": 50, **row}]}))
    result = inspect_nsight(str(path), view="opportunities")
    (experiment,) = result["opportunities"]
    assert experiment["kind"] == kind
    assert "scenario" not in experiment
    assert "error" in inspect_nsight(str(path), view="gaps")
    assert "error" in inspect_nsight(str(path), view="patterns")


async def _mcp(repeated: str) -> dict[str, Any]:
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "hotkernel.cli", "--offline"]
    )
    async with stdio_client(params) as (read, write), ClientSession(read, write) as client:
        await client.initialize()
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}
        options = tools["inspect_nsight"].input_schema["properties"]
        assert {"gaps", "patterns", "opportunities"} <= set(options["view"]["enum"])
        assert "reduction_pct" in options
        result = await client.call_tool(
            "inspect_nsight",
            {"result_file": repeated, "view": "opportunities", "limit": 1, "reduction_pct": 25},
        )
        assert isinstance(result, types.CallToolResult)
        assert not result.is_error
        data = result.structured_content
        assert data is not None
        text = result.content[0]
        assert isinstance(text, types.TextContent)
        assert text.text == data["summary"]
        return data


def test_cli_and_mcp_show_the_same_experiment_and_projection(repeated: str) -> None:
    command = [sys.executable, "-m", "hotkernel.cli", "--offline", "nsight", repeated]
    options = ["--view", "opportunities", "--limit", "1", "--reduction-pct", "25", "--json"]
    cli = subprocess.run([*command, *options], capture_output=True, check=True)  # noqa: S603
    data = json.loads(cli.stdout)
    assert data == asyncio.run(_mcp(repeated))
    (experiment,) = data["opportunities"]
    assert experiment["scenario"]["saved_us"] == 2
    assert experiment["title"] in data["summary"]
