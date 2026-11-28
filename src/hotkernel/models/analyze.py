"""Measure a prepared PyTorch workload in one worker and add its peaks and Hub leads."""

from __future__ import annotations

import math
import statistics
import time
from typing import Any

from hotkernel.device import calibration, info, specs
from hotkernel.hub import adapters
from hotkernel.measurement import verdict
from hotkernel.profiling import torch_profiler
from hotkernel.roofline import floors
from hotkernel.runtime import interpreter, process


def _model_roofline(
    device: str,
    flops_per_call: int,
    assumptions: object,
    sm: str | None = None,
    uuid: str | None = None,
) -> dict[str, Any]:
    """Peaks for the device the workload ran on, resolved as roofline() resolves them."""
    spec = specs.lookup(device)
    rows = info.gpu_info().get("gpus", []) if uuid is not None and uuid != "" else []
    row = next((r for r in rows if r.get("uuid") == uuid), None)
    measured, cache_file = calibration.cached_calibration(row)
    result = {
        "device_peaks": spec.as_dict() if spec else None,
        "sm": sm or (spec.sm if spec else None),
        "estimated_flops_for_profiled_ops": flops_per_call,
    }
    if cache_file:
        result["calibration_file"] = str(cache_file)
    if not isinstance(assumptions, dict):
        return {**result, "error": "ROOFLINE must be a dict"}
    dtype = assumptions.get("dtype")
    if not dtype:
        return result
    try:
        flops, min_bytes = None, None
        if "flops" in assumptions or "bytes" in assumptions:
            flops = float(assumptions.get("flops", -1))
            min_bytes = float(assumptions.get("bytes", 0))
            if not (
                math.isfinite(flops) and flops >= 0 and math.isfinite(min_bytes) and min_bytes > 0
            ):
                result["error"] = "ROOFLINE requires both nonnegative flops and positive bytes"
                return result
        estimate = floors.estimate(
            spec,
            flops,
            min_bytes,
            dtype,
            assumptions.get("measured_mem_gbs"),
            gpu=device,
            sm=sm,
            peak_tflops=assumptions.get("peak_tflops"),
            mem_gbs=assumptions.get("mem_gbs"),
            derived=row and row.get("derived_peaks"),
            measured=measured,
        )
        result["dtype_assumed"] = dtype
        result.update(
            {k: v for k, v in estimate.items() if k in ("missing_peaks", "sources", "note")}
        )
        for suffix in ("", "_measured"):
            peak = estimate.get(f"peak_tflops{suffix}")
            if peak and flops_per_call > 0:
                result[f"compute_floor_for_profiled_ops_ms{suffix}"] = round(
                    flops_per_call / (peak * 1e9), 6
                )
        if min_bytes is not None:
            result["declared_workload"] = estimate
    except (ValueError, TypeError) as error:
        result["error"] = str(error)
    return result


def _model_hub_candidates(aten_ops: set[str]) -> list[dict[str, Any]]:
    matches = []
    if "aten::rms_norm" in aten_ops:
        matches.append(("rmsnorm", "Check epsilon, weight, dtype and input shape."))
    if {"aten::silu", "aten::mul"} <= aten_ops:
        matches.append(
            ("silu_and_mul", "Check that SiLU feeds the multiply and uses a packed input.")
        )
    return [
        {
            "operation": operation,
            "check": check,
            "kernels": [entry.provenance() for entry in adapters.HUB_KERNELS[operation].values()],
        }
        for operation, check in matches
    ]


def analyze_model(  # noqa: PLR0913 -- each parameter is an MCP tool argument
    script: str,
    *,
    n: int = 20,
    top: int = 10,
    try_compile: bool = False,
    args: list[str] | None = None,
    cwd: str | None = None,
    timeout: int = process.DEFAULT_TIMEOUT,
) -> dict[str, Any]:
    """Run a repeatable single-GPU PyTorch inference workload in one interpreter.

    The script exports prepare_profile(), which prepares the model and representative inputs
    and returns a no-arg callable. Reports synchronized call latency, peak Torch VRAM,
    warmed CPU/CUDA hotspots, hardware peaks and compatible Hub kernel leads.
    try_compile adds a correctness check and interleaved timing against torch.compile.
    """
    if n < verdict.MIN_RUNS or top < 1:
        return {"error": f"Use n >= {verdict.MIN_RUNS} and top >= 1"}
    start = time.perf_counter()
    report = interpreter.run_torch_worker(
        "analyze", script, top, args=args, cwd=cwd, timeout=timeout, n=n, try_compile=try_compile
    )
    if "error" in report:
        return report

    trace = report["profile"]
    torch_profiler.shorten_profile_names(trace)
    samples = report.pop("samples_ms")
    report["latency"] = {
        **verdict.stats(samples),
        "p50_ms": round(statistics.median(samples), 5),
        "p95_ms": round(statistics.quantiles(samples, n=100, method="inclusive")[94], 5),
        "serial_calls_per_s": round(1000 / statistics.fmean(samples), 2),
    }
    report["roofline"] = _model_roofline(
        report["device"]["name"],
        trace["estimated_flops_per_call"],
        report.pop("roofline_assumptions"),
        report["device"].get("sm"),
        report["device"].get("uuid"),
    )
    report["hub_candidates"] = _model_hub_candidates(set(trace.pop("aten_ops")))
    checks = []
    if trace["tensor_copy_calls"]:
        checks.append("Inspect aten::copy_ input shapes and strides to identify avoidable copies.")
    if trace["kernels"]:
        name = trace["kernels"][0]["short_name"]
        checks.append(f"Use Nsight Compute on {name} for memory and compute counters.")
    checks.append("Use Nsight Systems to measure CPU launch gaps, transfers and overlap.")
    report["next_checks"] = checks
    if "compile" in report and "error" not in report["compile"]:
        trial = report["compile"]
        torch_profiler.shorten_profile_names(trial["profile"])
        trial["profile"].pop("aten_ops")
        trial["comparison"] = verdict.decide(
            trial.pop("eager_ms"),
            trial.pop("compiled_ms"),
            [True] * n,
            [True] * n,
            [],
            [],
        )
    report["time_to_report_s"] = round(time.perf_counter() - start, 3)
    return report
