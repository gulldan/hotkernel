"""Text output for local model analysis."""

from __future__ import annotations

from typing import Any

from hotkernel.diagnosis import diagnosis_lines
from hotkernel.models.diagnosis import diagnose_model
from hotkernel.models.review import trial_error


def _rate_lines(roofline: dict[str, Any]) -> list[str]:
    rates = roofline.get("throughput_at_p50", {})
    work = roofline.get("work_per_call", {})
    lines = []
    if "effective_tflops" in rates:
        source = work["flops_source"]
        lines.append(f"Compute {rates['effective_tflops']:g} TFLOP/s at model p50 ({source} FLOPs)")
        if source == "torch.profiler":
            lines.append("FLOP estimate covers the GPU operations counted by torch.profiler.")
    elif work.get("flops_source") == "torch.profiler":
        lines.append("Set ROOFLINE['flops'] if the model's backend hides its operation count.")
    if "effective_gbs" in rates:
        lines.append(f"Traffic {rates['effective_gbs']:g} GB/s at model p50 (declared bytes)")
    dtype = roofline.get("dtype_assumed")
    for peak, rate, label in (
        ("peak_tflops", "tflops", f"{dtype} compute"),
        ("mem_gbs", "gbs", "Memory bandwidth"),
    ):
        unit = "TFLOP/s" if rate == "tflops" else "GB/s"
        for suffix, kind in (("", "peak"), ("_measured", "measured reference")):
            if roofline.get(f"{peak}{suffix}") is not None:
                value = roofline[f"{peak}{suffix}"]
                pct = rates.get(f"pct_of_{'measured' if suffix else 'peak'}_{rate}")
                share = f"  ({pct:g}% at model p50)" if pct is not None else ""
                lines.append(f"{label} {kind} {value:g} {unit}{share}")
    if note := roofline.get("error") or roofline.get("note"):
        lines.append(str(note))
    return lines


def render_summary(report: dict[str, Any]) -> str:
    """Summarize a successful model analysis without an MCP or model client."""
    device, latency, trace = (report[name] for name in ("device", "latency", "profile"))
    steps = trace["profiled_calls"]
    diagnosis = report.get("diagnosis") or diagnose_model(report)
    lines = [
        f"{device['name']} ({device['sm']})",
        (
            f"Whole model  p50 {latency['p50_ms']:.3f} ms  p95 {latency['p95_ms']:.3f} ms"
            f"  ({latency['n']} timed calls)"
        ),
        "",
        *diagnosis_lines(diagnosis),
        "",
        (
            f"Peak PyTorch allocation {report['peak_allocated_mib']:g} MiB"
            f" / {device['memory_mib']} MiB GPU memory"
        ),
        *_rate_lines(report["roofline"]),
        "",
        (
            f"Profiled CUDA activity per call {trace['total_kernel_time_us'] / steps / 1e3:.3f} ms"
            f" in {trace['cuda_events'] / steps:g} events (summed, may overlap)"
        ),
    ]
    lines.extend(
        f"  {row['pct']:6.2f}%  {row['avg_us']:9.2f} us/event  {row['short_name']}"
        for row in trace["kernels"]
    )
    if trace["total_kernel_time_us"]:
        top_us = sum(row["device_time_us"] for row in trace["kernels"])
        share = 100 * top_us / trace["total_kernel_time_us"]
        lines.append(f"  Shown CUDA rows account for {share:.1f}% of summed CUDA time.")
    for key, time_key, heading in (
        ("cpu_stages", "cpu_time_us", "Annotated model stages by inclusive CPU time"),
        ("stages", "device_time_us", "Annotated model stages by inclusive CUDA time"),
        ("ops", "device_time_us", "PyTorch ops by inclusive CUDA time"),
        ("cpu_ops", "self_cpu_time_us", "PyTorch ops by self CPU time"),
    ):
        if trace.get(key):
            lines.extend(("", heading))
            lines.extend(
                f"  {row[time_key] / steps:9.2f} us/call  {row['name']}" for row in trace[key]
            )
    targets = [row["new_target"] for row in trace["ops"] if "new_target" in row]
    if targets:
        lines.extend(("", "Hot ops to isolate as they are"))
        lines.extend(
            f"  hotkernel new {t['target']} --from {t['from_']} --shape {t['shape']}"
            f" --dtype {t['dtype']}" + (f" --extra {' '.join(t['extra'])}" if t["extra"] else "")
            for t in targets
        )
    for key, label in (("candidate", "prepare_candidate()"), ("compile", "torch.compile")):
        if trial := report.get(key):
            lines.append("")
            if (error := trial_error(trial)) is not None:
                lines.append(f"{label}  {error}")
            else:
                pair = trial["comparison"]
                lines.append(
                    f"{label}  {pair['verdict']}  ({pair['speedup']:g}x mean speedup of the model)"
                )
    if leads := report["hub_candidates"]:
        lines.extend(("", "Hub candidates"))
        lines.extend(f"  {lead['operation']}  {lead['check']}" for lead in leads)
    checks = [check for check in report["next_checks"] if check != diagnosis["next_step"]]
    if checks:
        lines.extend(("", "Further checks"))
        lines.extend(f"  {check}" for check in checks)
    return "\n".join(lines)
