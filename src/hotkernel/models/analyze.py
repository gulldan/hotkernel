"""Measure a prepared PyTorch workload in one worker and add its peaks and Hub leads."""

from __future__ import annotations

import math
import statistics
import time
from typing import Any

from hotkernel.device import calibration, info, specs
from hotkernel.hub import adapters
from hotkernel.measurement import verdict
from hotkernel.models.diagnosis import diagnose_model
from hotkernel.models.locations import attach_locations, stage_locations
from hotkernel.profiling import torch_profiler
from hotkernel.roofline import floors
from hotkernel.runtime import interpreter, process
from hotkernel.runtime.offline import is_offline


def _throughput(
    peaks: dict[str, Any], flops: float, min_bytes: float | None, p50_ms: float
) -> dict[str, float]:
    """Express work per full-model call at its unprofiled median latency."""
    result = {}
    for rate, work, scale, peak, measured in (
        ("tflops", flops, 1e9, "peak_tflops", "peak_tflops_measured"),
        ("gbs", min_bytes, 1e6, "mem_gbs", "mem_gbs_measured"),
    ):
        if work is None or work <= 0:
            continue
        achieved = work / (p50_ms * scale)
        result[f"effective_{rate}"] = round(achieved, 3)
        if peaks.get(peak):
            result[f"pct_of_peak_{rate}"] = round(100 * achieved / float(peaks[peak]), 2)
        if peaks.get(measured):
            result[f"pct_of_measured_{rate}"] = round(100 * achieved / float(peaks[measured]), 2)
    return result


def _peak_fields(estimate: dict[str, Any], flops_per_call: int) -> dict[str, Any]:
    result = {
        key: estimate[key]
        for key in ("peak_tflops", "mem_gbs", "missing_peaks", "sources", "note")
        if key in estimate
    }
    for key in ("peak_tflops_measured", "mem_gbs_measured"):
        if (estimate["sources"].get(key) or "").startswith("measured"):
            result[key] = estimate[key]
    for suffix in ("", "_measured"):
        peak = result.get(f"peak_tflops{suffix}")
        if peak and flops_per_call > 0:
            result[f"compute_floor_for_profiled_ops_ms{suffix}"] = round(
                flops_per_call / (peak * 1e9), 6
            )
    return result


def _model_roofline(  # noqa: PLR0913 -- resolves peaks for the workload GPU and timing
    device: str,
    flops_per_call: int,
    assumptions: object,
    sm: str | None = None,
    uuid: str | None = None,
    *,
    p50_ms: float | None = None,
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
    try:
        flops = float(assumptions["flops"]) if "flops" in assumptions else None
        min_bytes = float(assumptions["bytes"]) if "bytes" in assumptions else None
        if flops is not None and (not math.isfinite(flops) or flops < 0):
            return {**result, "error": "ROOFLINE flops must be finite and nonnegative"}
        if min_bytes is not None and (not math.isfinite(min_bytes) or min_bytes <= 0):
            return {**result, "error": "ROOFLINE bytes must be finite and positive"}
        work_flops = flops_per_call if flops is None else flops
        result["work_per_call"] = {
            "flops": work_flops,
            "flops_source": "torch.profiler" if flops is None else "declared",
            "bytes": min_bytes,
        }
        if dtype:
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
            result.update(_peak_fields(estimate, flops_per_call))
            if min_bytes is not None or flops is not None:
                result["declared_workload"] = estimate
        else:
            result["note"] = "Set ROOFLINE['dtype'] to compare with the GPU peaks for that type."
        if p50_ms is not None and p50_ms > 0:
            result["throughput_at_p50"] = _throughput(result, work_flops, min_bytes, p50_ms)
    except (ValueError, TypeError) as error:
        result["error"] = str(error)
    return result


def _model_hub_candidates(aten_ops: set[str]) -> list[dict[str, Any]]:
    if is_offline():
        return []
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
    warmed CPU/CUDA hotspots, effective throughput against GPU peaks, and Hub kernel leads
    unless HOTKERNEL_OFFLINE is enabled.
    diagnosis explains the leading CUDA event, what its timing can establish and which
    measurement to take next. Use record_function("preprocess"), "postprocess" or
    "roundtrip" on the corresponding parts of the model call for diagnosis.pipeline.
    gpu_state reports clock throttling and a count of other GPU processes observed before
    or after the worker, or null when the card cannot be matched to both readings.
    A profile.ops row whose call new_target() can rebuild from shapes alone carries its
    arguments as new_target. If the script also exports prepare_candidate(), the same workload
    with a change in place (a faster kernel put back into the model), `candidate` reports its
    output check against the first workload and `comparison`, the two timed interleaved with
    verify()'s verdict rule: the speedup of the whole model, not of one kernel.
    try_compile adds the same check and comparison for torch.compile, as `compile`.
    """
    if n < verdict.MIN_RUNS or top < 1:
        return {"error": f"Use n >= {verdict.MIN_RUNS} and top >= 1"}
    start = time.perf_counter()
    with process.gpu_lock():
        before = info.gpu_readings()
        report = interpreter.run_torch_worker(
            "analyze",
            script,
            top,
            args=args,
            cwd=cwd,
            timeout=timeout,
            n=n,
            try_compile=try_compile,
        )
        if "error" in report:
            return report
        after = info.gpu_readings()

    uuid = report["device"].get("uuid")
    state = info.gpu_state(before, after, {"gpu_uuid": uuid}) if uuid else None
    if state is not None:
        state["other_process_count"] = len(state.pop("other_processes"))
    report["gpu_state"] = state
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
        uuid,
        p50_ms=statistics.median(samples),
    )
    report["hub_candidates"] = _model_hub_candidates(set(trace.pop("aten_ops")))
    sources = stage_locations(script, cwd)
    attach_locations(trace, sources)
    for trial in (report.get("candidate"), report.get("compile")):
        if trial is not None and "error" not in trial:
            attach_locations(trial["profile"], sources)
            torch_profiler.shorten_profile_names(trial["profile"])
            trial["profile"].pop("aten_ops")
            trial["comparison"] = verdict.decide(
                trial.pop("baseline_ms"),
                trial.pop("candidate_ms"),
                [True] * n,
                [True] * n,
                [],
                [],
            )
    diagnosis = report["diagnosis"] = diagnose_model(report)
    checks = [diagnosis["next_step"]]
    if trace["tensor_copy_calls"]:
        copies_us = trace.get("tensor_copy_time_us", 0) / (trace.get("profiled_calls") or 1)
        checks.append(f"Inspect aten::copy_ shapes and strides ({copies_us:g} us per model call).")
    if diagnosis["kind"] in {"cuda_kernel", "unknown"}:
        checks.append("Use Nsight Systems to measure CPU launch gaps, transfers and overlap.")
    report["next_checks"] = checks
    report["time_to_report_s"] = round(time.perf_counter() - start, 3)
    return report
