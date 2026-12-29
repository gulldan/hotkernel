"""Check architecture advice and launch identity in offline Nsight Compute exports."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from hotkernel.profiling.compute_advice import compute_advice
from hotkernel.profiling.insights import inspect_nsight

if TYPE_CHECKING:
    from pathlib import Path


def _launch(cc: object, **counters: float) -> dict[str, Any]:
    return {
        "cc": cc,
        "name": "ampere_gemm",
        "label": "Matmul",
        "duration_us": 52,
        "metrics": {"tensor_pipe_pct": 90, "dram_throughput_pct": 20, **counters},
    }


@pytest.mark.parametrize(
    ("cc", "target", "plan"),
    [
        ("7.5", "sm_75", "tile sizes"),
        ("8.6", "sm_86", "BF16 inputs"),
        ("8.9", "sm_89", "FP8 plan"),
        ("sm_90a", "sm_90a", "FP8 plan"),
        ("10.3", "sm_103", "NVFP4"),
        ("12.1", "sm_121", "NVFP4"),
    ],
)
def test_launch_cc_overrides_the_kernel_name(cc: str, target: str, plan: str) -> None:
    action = compute_advice(_launch(cc))
    assert target in action.title
    assert plan in action.change
    assert action.measurements == {"sm": target, "tensor_pipe_pct": 90, "dram_throughput_pct": 20}
    assert "quality" in action.verify
    assert "conversions" in action.verify
    assert action.target_us is None


@pytest.mark.parametrize("cc", [None, 89, 8.9, "8", "sm_70", "sm_999", "RTX 4090"])
def test_unknown_or_ambiguous_target_preserves_the_generic_test(cc: object) -> None:
    action = compute_advice(_launch(cc))
    assert action.measurements is None
    assert "same shape" in action.change


def test_measured_zero_tensor_activity_is_distinct_from_missing() -> None:
    row = _launch("8.6", tensor_pipe_pct=0, sm_throughput_pct=83)
    plan = compute_advice(row)
    assert "TF32 math" in plan.change
    assert "83%" in plan.evidence
    assert "0% tensor pipe" in plan.evidence
    row["cc"] = "7.5"
    assert "TF32" not in compute_advice(row).change
    del row["metrics"]["tensor_pipe_pct"]
    assert compute_advice(row).measurements is None
    row = _launch("8.9")
    del row["metrics"]["dram_throughput_pct"]
    assert compute_advice(row).measurements is None


@pytest.mark.parametrize(
    ("metrics", "expected"),
    [
        ({"waves_per_sm": 0.4}, "compute"),
        ({"waves_per_sm": 0.4, "grid_blocks": 16, "sm_count": 40}, "compute"),
        ({"bank_conflict_pct": 21}, "memory"),
        ({"dram_throughput_pct": 95}, "memory"),
        ({"theoretical_occupancy_pct": 25, "achieved_occupancy_pct": 22}, "occupancy"),
        ({"sm_throughput_pct": 110}, "measure"),
    ],
)
def test_measured_limit_takes_precedence(metrics: dict[str, float], expected: str) -> None:
    row = _launch("8.9", **metrics)
    row["occupancy_limiter"] = "registers (1 block per SM)"
    assert compute_advice(row).kind == expected


def test_short_grid_needs_launch_counts_and_preserves_reduction_order() -> None:
    row = _launch("8.9", waves_per_sm=0.33, tensor_pipe_pct=0, sm_throughput_pct=12)
    missing = compute_advice(row)
    assert missing.kind == "measure"
    assert "launch__sm_count" in missing.change
    row["metrics"].update(grid_blocks=512, sm_count=128)
    assert compute_advice(row).kind != "grid"
    row["metrics"]["grid_blocks"] = 42
    short = compute_advice(row)
    assert short.kind == "grid"
    assert short.measurements == {"grid_blocks": 42, "sm_count": 128}
    assert "independent output tiles" in short.change
    assert "rounding" in short.change
    assert "merge" in short.verify
    row["metrics"]["dram_throughput_pct"] = 92
    assert compute_advice(row).kind == "memory"


def test_stalls_cache_pressure_and_non_gemm_kernels_prevent_precision_advice() -> None:
    row = _launch("8.9")
    row["top_stalls"] = [{"reason": "barrier", "share_pct": 74}]
    assert compute_advice(row).kind == "stalls"
    assert compute_advice(_launch("8.9", l2_throughput_pct=90)).measurements is None
    for name in ("ampere_gemv", "implicit_gemm_fprop_kernel", "reduce_kernel"):
        assert compute_advice({**_launch("8.9"), "name": name}).measurements is None


def _details(path: Path, launches: list[tuple[str, int]]) -> str:
    lines = ["ID,Process ID,Kernel Name,Device,CC,Metric Name,Metric Unit,Metric Value"]
    for cc, duration in launches:
        key = f"1,32,gemm,0,{cc}"
        lines.extend(
            [
                f"{key},Duration,us,{duration}",
                f"{key},gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed,%,20",
                f"{key},sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,%,90",
            ]
        )
    path.write_text("\n".join(lines))
    return str(path)


def test_mixed_targets_keep_their_own_counters_and_comparisons(tmp_path: Path) -> None:
    before = _details(tmp_path / "before.csv", [("8.6", 40), ("8.9", 60)])
    after = _details(tmp_path / "after.csv", [("8.9", 30), ("8.6", 50)])
    for path, cc, plan in [(before, "8.9", "FP8 plan"), (after, "8.6", "BF16 inputs")]:
        result = inspect_nsight(path)
        assert result["recorded_count"] == 2
        assert result["diagnosis"]["hotspot"]["cc"] == cc
        assert plan in result["summary"]
        assert (
            inspect_nsight(path, view="opportunities")["opportunities"] == result["opportunities"]
        )
    comparison = inspect_nsight(after, baseline_file=before)["comparison"]
    assert {row["cc"]: row["change_pct"] for row in comparison["rows"]} == {"8.6": 25, "8.9": -50}
    single = _details(tmp_path / "single.csv", [("8.9", 30)])
    assert "error" in inspect_nsight(single, baseline_file=before)
