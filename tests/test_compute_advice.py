"""Compute advice is scoped to a real counter or a named missing measurement."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from hotkernel.profiling.compute_advice import compute_advice
from hotkernel.profiling.insights import inspect_nsight
from hotkernel.results import load_result, normalize

if TYPE_CHECKING:
    from hotkernel.profiling.experiment import Experiment


def _launch(name: str, metrics: dict[str, float], **extra: object) -> Experiment:
    return compute_advice(
        {"name": name, "label": name, "duration_us": 42, "metrics": metrics, **extra}
    )


def test_raw_compute_capture_prioritizes_measured_access_over_partial_waves() -> None:
    path = str(Path(__file__).parent / "fixtures/ncu_raw.csv")
    transpose, gather = normalize(load_result(path), path)["kernels"]
    result = inspect_nsight(path)
    action = result["diagnosis"]["recommendation"]
    assert action == compute_advice(transpose).public()
    assert "92 conflicts" in action["evidence"]
    assert "padding" in action["change"]
    assert action["target_us"] is None
    assert "scenario" not in inspect_nsight(path, view="opportunities")["opportunities"][0]
    assert gather["metrics"]["waves_per_sm"] == 0.24
    gather_check = compute_advice(gather)
    assert gather_check.kind == "memory"
    assert "8 of 32 bytes" in gather_check.evidence
    assert "contiguous" in gather_check.change


def test_load_width_disambiguates_sectors_per_request() -> None:
    metrics = {"sectors_per_request": 16.0, "load_bytes_per_sector": 8.0}
    action = _launch("gather", metrics)
    assert "coalescing" in action.title
    assert "8 of 32 bytes" in action.evidence
    for used in (0, 24, 32):
        assert _launch("gather", {**metrics, "load_bytes_per_sector": used}).kind == "measure"


@pytest.mark.parametrize(
    ("name", "metric", "test"),
    [
        ("ampere_gemm", "tensor_pipe_pct", "cuBLASLt"),
        ("ampere_gemv", "sm_throughput_pct", "cuBLAS GEMV"),
        ("implicit_gemm_fprop_kernel", "sm_throughput_pct", "cuDNN"),
        ("reduce_kernel", "sm_throughput_pct", "warp reductions"),
        ("layer_norm", "dram_throughput_pct", "row on chip"),
        ("elementwise_kernel", "dram_throughput_pct", "temporary"),
    ],
)
def test_operation_specific_checks(name: str, metric: str, test: str) -> None:
    action = _launch(name, {metric: 83})
    assert test in action.change
    assert action.target_us is None
    assert "83%" in action.evidence


@pytest.mark.parametrize(
    ("limiter", "phrase"),
    [
        ("registers (2 blocks per SM)", "spills or arrays"),
        ("shared_mem (1 block per SM)", "shared tile"),
        ("registers/shared_mem (1 block per SM)", "both"),
    ],
)
def test_occupancy_near_a_low_ceiling_requires_a_measured_limiter(
    limiter: str, phrase: str
) -> None:
    metrics = {
        "achieved_occupancy_pct": 14.47,
        "theoretical_occupancy_pct": 16.67,
        "registers_per_thread": 234,
        "local_sectors": 128,
    }
    action = _launch("gemm", metrics, occupancy_limiter=limiter, id=7)
    assert action.kind == "occupancy"
    assert phrase in action.change
    assert "#7" in action.evidence
    assert "14.47%" in action.evidence
    assert "16.67%" in action.evidence
    assert _launch("gemm", metrics).kind == "measure"
    metrics["tensor_pipe_pct"] = 90
    assert _launch("gemm", metrics, occupancy_limiter=limiter).kind == "compute"
    metrics.update(tensor_pipe_pct=12, achieved_occupancy_pct=3)
    assert _launch("gemm", metrics, occupancy_limiter=limiter).kind == "measure"


@pytest.mark.parametrize(
    ("reason", "word"),
    [
        ("barrier", "barrier"),
        ("long_scoreboard", "load"),
        ("short_scoreboard", "bank"),
        ("mio_throttle", "shared"),
        ("math_pipe_throttle", "instruction"),
        ("lg_throttle", "local"),
        ("wait", "independent"),
    ],
)
def test_dominant_stall_names_a_followup(reason: str, word: str) -> None:
    row: dict[str, Any] = {"reason": reason, "share_pct": 72.1}
    action = _launch("op", {}, top_stalls=[row])
    assert action.kind == "stalls"
    assert "72.1% of stall cycles" in action.evidence
    assert word in action.change
    assert action.view == "instructions"
    row["share_pct"] = 10
    assert _launch("op", {}, top_stalls=[row]).kind == "measure"


def test_missing_or_inconsistent_evidence_requests_a_measurement() -> None:
    partial = _launch("op", {"memory_throughput_pct": 89, "l1_throughput_pct": 85})
    assert partial.kind == "measure"
    assert "DRAM throughput was not recorded" in partial.evidence
    assert _launch("op", {"sm_throughput_pct": 104}).kind == "measure"
    untimed = _launch("op", {"dram_throughput_pct": 95}, duration_us=None)
    assert untimed.kind == "measure"
    assert "gpu__time_duration.sum" in untimed.change
