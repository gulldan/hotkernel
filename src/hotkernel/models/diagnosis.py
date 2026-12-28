"""Explain a warmed model trace from the report alone."""

from __future__ import annotations

import re
from typing import Any

from hotkernel.models.architecture import model_architecture
from hotkernel.models.review import model_review

_TRANSFER = re.compile(r"\[?(?:CUDA )?(memcpy|memset)\b", re.IGNORECASE)


def _timing_limits(state: dict[str, Any] | None) -> list[str]:
    if state is None:
        return ["GPU process and clock readings were unavailable for this run."]
    limits = []
    if count := state.get("other_process_count"):
        noun = "process" if count == 1 else "processes"
        limits.append(
            f"Observed {count} other GPU {noun} before or after the run. Timing may be affected. "
            "Repeat on an idle GPU before judging speed."
        )
    if state.get("throttled"):
        limits.append(
            "GPU clocks throttled between readings. Check cooling and power before retesting."
        )
    return limits


def _evidence(trace: dict[str, Any], steps: int, first: dict[str, Any]) -> list[str]:
    lines = []
    if first.get("device_time_us"):
        events = f" ({first['calls'] / steps:g} events/call)" if "calls" in first else ""
        lines.append(
            f"This group averages {first['device_time_us'] / steps:g} us per model call{events}."
        )
    for key, field, label in (
        ("stages", "device_time_us", "inclusive CUDA time among annotated stages"),
        ("cpu_ops", "self_cpu_time_us", "self CPU time among host operations"),
    ):
        if (rows := trace.get(key)) and rows[0][field] > 0:
            name = rows[0]["name"]
            lines.append(f"{name} leads in {label} at {rows[0][field] / steps:g} us per call.")
    return lines


def movement_line(trace: dict[str, Any]) -> str:
    """Summarize observed operations without conflating tensor views with data transfers."""
    movement = trace.get("movement")
    if not movement or not trace.get("cuda_events"):
        return ""
    if warning := movement.get("warning"):
        return f"Incomplete GPU trace. {warning}"
    transfers = movement["transfers"]
    copies = [
        f"{label} {transfers.get(direction, {}).get('calls_per_call', 0):.4g}"
        for direction, label in (("HtoD", "CPU→GPU"), ("DtoH", "GPU→CPU"), ("DtoD", "GPU→GPU"))
    ]
    if other := transfers.get("other"):
        copies.append(f"other copies {other['calls_per_call']:.4g}")
    if activity := movement.get("device"):
        copies.insert(0, f"kernels {activity.get('kernels', {}).get('calls_per_call', 0):.4g}")
        if fills := activity.get("memsets"):
            copies.append(f"memory fills {fills['calls_per_call']:.4g}")
    for key, label in (
        ("copy_kernels", "copy kernels"),
        ("synchronizations", "explicit syncs"),
        ("materializations", "copies/casts"),
        ("views", "views"),
    ):
        if key in movement:
            count = sum(row["calls_per_call"] for row in movement[key].values())
            copies.append(f"{label} {count:g}")
    return "Observed per call  " + " · ".join(copies)


def diagnose_model(report: dict[str, Any]) -> dict[str, Any]:
    """Keep annotated CPU experiments separate from the model's largest CUDA event."""
    diagnosis = _cuda_diagnosis(report)
    diagnosis.update(model_review(report))
    if movement := movement_line(report["profile"]):
        diagnosis["evidence"].append(movement)
    if report.get("kind") != "optimization" and not diagnosis.get("trials"):
        plan = model_architecture(report, diagnosis)
        if "advice" in plan:
            diagnosis["architecture"] = plan
            diagnosis.setdefault("recommendation", plan["advice"])
    return diagnosis


def _cuda_diagnosis(report: dict[str, Any]) -> dict[str, Any]:
    trace = report["profile"]
    first = trace["kernels"][0] if trace["kernels"] else {}
    steps = trace.get("profiled_calls")
    scope = (
        "Warmed development batch"
        if report.get("kind") == "optimization"
        else "Warmed baseline model"
    )
    evidence = []
    limitations = _timing_limits(report.get("gpu_state"))
    if steps:
        scope += f", {steps} profiled calls"
        evidence = _evidence(trace, steps, first)
    if not first.get("device_time_us") or not (first.get("name") or first.get("short_name")):
        return {
            "kind": "unknown",
            "status": "unavailable",
            "hotspot": None,
            "scope": scope,
            "headline": "No timed CUDA events to rank.",
            "evidence": evidence,
            "limitations": [
                "Missing CUDA timings cannot establish a CPU bottleneck.",
                *limitations,
            ],
            "next_step": (
                "Check that the prepared call runs on CUDA and torch.profiler can collect "
                "CUDA events with CUPTI, then repeat the analysis."
            ),
            "next_tool": "analyze_model",
        }

    name = first.get("short_name") or first.get("name") or "Unnamed CUDA event"
    share = f" ({first['pct']:g}% of summed CUDA time)" if "pct" in first else ""
    limitations.append(
        "CUDA events may overlap. Their shares cannot predict a change in model latency."
    )
    declared = report.get("roofline", {}).get("declared_workload", {})
    suffix = "_measured" if "bound_measured" in declared else ""
    memory = declared.get(f"memory_floor_ms{suffix}")
    compute = declared.get(f"compute_floor_ms{suffix}")
    if memory and compute:
        evidence.append(
            f"At reference rates, the declared whole model would take {memory:g} ms for "
            f"memory traffic and {compute:g} ms for computation considered separately."
        )
        limitations.append("These estimates cannot identify what limits an individual CUDA event.")
    if transfer := _TRANSFER.match(str(first.get("name") or name)):
        kind = "cuda_copy" if transfer[1].lower() == "memcpy" else "cuda_memset"
        next_step = (
            f"Use Nsight Systems (nsys) on the warmed model to check whether {name} overlaps work "
            "or leaves the next kernel waiting."
        )
    else:
        kind = "cuda_kernel"
        limitations.append("Timing alone cannot separate memory, computation and launch delays.")
        next_step = (
            f"Use Nsight Compute (ncu) to compare memory and compute throughput for {name} "
            "during a warmed model call."
        )
    return {
        "kind": kind,
        "status": "profiled",
        "hotspot": first,
        "scope": scope,
        "headline": f"{name} has the most CUDA event time{share}.",
        "evidence": evidence,
        "limitations": limitations,
        "next_step": next_step,
        "next_tool": "profile",
    }
