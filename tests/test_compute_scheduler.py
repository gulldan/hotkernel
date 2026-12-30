"""Exercise scheduler evidence in offline Nsight Compute and MCP summaries."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest
from jsonschema import Draft202012Validator

from hotkernel.mcp_catalog import CATALOG, output_schema
from hotkernel.profiling.compute_advice import compute_advice
from hotkernel.profiling.insights import inspect_nsight

if TYPE_CHECKING:
    from pathlib import Path

_RAW = (
    "==WARNING== Profiling with unmodified clocks.\n"
    "==PROF== Connected to process 67\n"
    "ID,Process ID,Kernel Name,Device,CC,gpu__time_duration.sum,launch__grid_size,"
    "launch__sm_count,launch__waves_per_multiprocessor,launch__shared_mem_per_block_allocated,"
    "launch__occupancy_limit_registers,launch__occupancy_limit_shared_mem,"
    "sm__throughput.avg.pct_of_peak_sustained_elapsed,"
    "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed,"
    "sm__maximum_warps_per_active_cycle_pct,sm__warps_active.avg.pct_of_peak_sustained_active,"
    "smsp__issue_active.avg.pct_of_peak_sustained_active,"
    "smsp__warps_active.avg.per_cycle_active,smsp__warps_eligible.avg.per_cycle_active,"
    "smsp__warps_eligible.sum.per_cycle_active,"
    "smsp__average_warps_issue_stalled_selected_per_issue_active.ratio,"
    "smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio,"
    "smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio,"
    "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio\n"
    ",,,,,ns,,SM,,byte/block,block,block,%,%,%,%,%,warp,warp,warp,inst,inst,inst,inst\n"
)
_LEAD = (
    "0,67,projection,0,12.1,71040,144,48,1.5,34304,5,2,10.25,"
    "18.04,16.67,14.42,7.15,1.72,0.08,14.62,1,0.05,2.77,15.38\n"
)
_SHORT = (
    "1,67,projection,0,12.1,41952,32,48,0.67,70528,7,1,14.05,"
    "22.51,8.33,8.33,11.68,1.02,0.12,22.43,1,0,2.77,2.13\n"
)
_WAVE = (
    "2,67,projection,0,12.1,31456,48,48,0.50,34304,5,2,8.13,"
    "14.1,16.67,8.33,5.38,0.79,0.05,10.32,1,0,2.64,8.59\n"
)


def test_compact_compute_scheduler_ranking_and_trials(tmp_path: Path) -> None:
    path = tmp_path / "scheduler.csv"
    path.write_text(_RAW + _WAVE + _LEAD + _SHORT)
    result = inspect_nsight(str(path))
    Draft202012Validator(output_schema(CATALOG["inspect_nsight"])).validate(result)
    assert result["recorded_count"] == 3
    first, short, wave = result["ranking"]
    metrics = first["metrics"]
    assert metrics["eligible_warps_per_scheduler"] == 0.08
    assert metrics["active_warps_per_scheduler"] == 1.72
    assert metrics["issue_active_pct"] == 7.15
    assert metrics["shared_bytes_per_block"] == 34304
    assert metrics["memory_throughput_pct"] == 18.04
    assert "dram_throughput_pct" not in metrics
    assert first["top_stall"]["reason"] == "long_scoreboard"
    assert first["top_stall"]["share_pct"] == round(100 * 15.38 / (15.38 + 2.77), 1)
    assert short["top_stall"]["reason"] == "barrier"
    assert wave["metrics"]["waves_per_sm"] == 0.5
    assert "DRAM throughput was not recorded" in result["summary"]
    assert "14.42% achieved" in result["summary"]
    assert "16.67% theoretical" in result["summary"]
    assert "144 blocks for 48 SMs" in result["summary"]
    assert "#1" in result["summary"]
    assert "#2" not in result["summary"]
    load, barrier = result["opportunities"]
    assert load["kind"] == barrier["kind"] == "stalls"
    assert "asynchronous prefetch" in load["change"]
    assert "identical outputs" in load["verify"]
    assert "16 SMs" in barrier["evidence"]
    assert "shuffles" in barrier["change"]
    assert load["measurements"]["top_stall"] == first["top_stall"]
    assert all(item["target_us"] is None for item in result["opportunities"])
    page = inspect_nsight(str(path), view="opportunities", offset=1, limit=1)
    assert page["opportunities"] == [barrier]
    rows = inspect_nsight(str(path), view="kernels")["kernels"]
    assert all(row["triage"]["decision"] is None for row in rows)
    assert all("eligible warps" in str(row["triage"]["checks"]) for row in rows)


@pytest.mark.parametrize("cell", ["no data", "-1", "NaN", "inf"])
def test_unavailable_warps_cannot_establish_scheduler_pressure(tmp_path: Path, cell: str) -> None:
    path = tmp_path / "partial.csv"
    path.write_text(_RAW + _LEAD.replace("0.08", cell))
    result = inspect_nsight(str(path))
    json.dumps(result, allow_nan=False)
    assert "eligible_warps_per_scheduler" not in result["ranking"][0]["metrics"]
    assert result["diagnosis"]["recommendation"]["kind"] == "occupancy"


def test_scheduler_averages_and_units_across_layouts(tmp_path: Path) -> None:
    path = tmp_path / "details.csv"
    path.write_text(
        "ID,Kernel Name,Metric Name,Metric Unit,Metric Value\n"
        "0,scatter,Duration,us,17\n"
        "0,scatter,Eligible Warps Per Scheduler,warp,0.15\n"
        "0,scatter,Active Warps Per Scheduler,warp,2.25\n"
        "0,scatter,launch__shared_mem_per_block_allocated,Kibyte/block,32\n"
        "1,scatter,Duration,us,9\n"
        "1,scatter,smsp__warps_eligible.avg.per_cycle_active,%,55\n"
        "1,scatter,smsp__warps_eligible.sum.per_cycle_active,warp,5\n"
        "1,scatter,Waves Per SM,%,40\n"
    )
    first, second = inspect_nsight(str(path), view="kernels")["kernels"]
    assert first["metrics"]["eligible_warps_per_scheduler"] == 0.15
    assert first["metrics"]["active_warps_per_scheduler"] == 2.25
    assert first["metrics"]["shared_bytes_per_block"] == 32768
    assert "eligible_warps_per_scheduler" not in second["metrics"]
    assert "waves_per_sm" not in second["metrics"]


def test_issue_counter_and_target_identity_guard_scheduler_experiments(tmp_path: Path) -> None:
    path = tmp_path / "mixed.csv"
    path.write_text(_RAW + _LEAD + _SHORT.replace(",0,12.1,", ",1,12.1,"))
    assert len(inspect_nsight(str(path))["opportunities"]) == 1
    lead = inspect_nsight(str(path), view="kernels")["kernels"][0]
    del lead["metrics"]["issue_active_pct"]
    assert compute_advice(lead).kind == "occupancy"
    lead["metrics"]["issue_active_pct"] = 95
    assert compute_advice(lead).kind == "occupancy"
