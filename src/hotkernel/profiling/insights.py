"""Shared evidence for local Nsight reports and bounded MCP queries."""

from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median
from typing import Any, Literal

from hotkernel.diagnosis import diagnosis_lines
from hotkernel.profiling.capture import exported_profile
from hotkernel.profiling.reports import short_kernel_name, timed_kernels, top_kernels
from hotkernel.profiling.timeline import read_timeline
from hotkernel.report.labels import kernel_label

Result = dict[str, Any]
_NATIVE = {".nsys-rep", ".ncu-rep", ".ncu-repz"}
_SQLITE = {".sqlite", ".sqlite3"}
_MAX_PAGE = 100
_MAX_EVENTS = 100_000
_MS = 1000
_COUNTERS = {
    "dram_throughput_pct": "DRAM",
    "sm_throughput_pct": "SM",
    "memory_throughput_pct": "Memory",
    "tensor_pipe_pct": "Tensor",
    "achieved_occupancy_pct": "Occupancy",
    "theoretical_occupancy_pct": "Occupancy limit",
    "dram_bytes": "Traffic",
}


def _csv(path: Path) -> Result:
    with path.open(encoding="utf-8-sig") as f:
        header = next(
            (line for line in f if line.lstrip('"').startswith(("ID", "Time (%)", "NVTX Range"))),
            "",
        )
    if "NVTX Range" in header:
        timed = timed_kernels(str(path), sys.maxsize, "hotkernel:timed")
        if timed is None:
            msg = "No hotkernel:timed range in the NVTX kernel summary."
            raise ValueError(msg)
        return {"tool": "nsys", **timed}
    tool = "ncu" if "Kernel Name" in header else "nsys"
    return top_kernels(str(path), sys.maxsize, tool)


def _label(row: Result) -> str:
    name = row["name"]
    short = row.get("short_name") or short_kernel_name(name)
    known = {"fused_kernel": "Fused", "conv_kernel": "Conv"}
    label = str(kernel_label(name) or known.get(short) or short)
    return (
        label.replace("Matrix multiplication · ", "Matmul ")
        .replace(" \N{MULTIPLICATION SIGN} ", "\N{MULTIPLICATION SIGN}")
        .removesuffix(" operation")
    )


def _number(value: object) -> bool:
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
    )


def _validate(row: Result, tool: str) -> None:
    if not isinstance(row, dict) or not isinstance(row.get("name"), str):
        msg = "Expected a kernel name on each row."
        raise TypeError(msg)
    if tool == "nsys":
        if not all(_number(row.get(k)) for k in ("calls", "time_pct", "total_ns")):
            msg = "Missing kernel time, share or count in Systems summary."
            raise ValueError(msg)
    else:
        metrics = row.get("metrics", {})
        if not isinstance(metrics, dict) or any(
            k in metrics and not _number(metrics[k]) for k in _COUNTERS
        ):
            msg = "Invalid Compute counter."
            raise ValueError(msg)
        if row.get("duration_us") is not None and not _number(row["duration_us"]):
            msg = "Invalid launch duration."
            raise ValueError(msg)


def normalize(data: Result, source: str) -> Result:
    """Accept both HotKernel capture responses and saved top_kernels results."""
    if data.get("error") or data.get("parse_error"):
        raise ValueError(str(data.get("error") or data["parse_error"]))
    tool = data.get("tool")
    if tool not in ("ncu", "nsys"):
        msg = "Expected a saved Nsight Compute or Systems profile."
        raise ValueError(msg)
    # An NVTX range excludes startup; whole-capture copy counts do not belong to that range.
    body = (data.get("timed") or data) if tool == "nsys" else data
    rows = body.get("kernels", body.get("top"))
    timeline = body.get("timeline")
    if not isinstance(rows, list) or (not rows and not (tool == "nsys" and timeline)):
        msg = "No kernel rows or CUDA events. Supply a profile, not a summary or an empty trace."
        raise ValueError(msg)
    for row in rows:
        _validate(row, tool)
    field = "duration_us" if tool == "ncu" else "total_ns"
    labelled: list[Result] = [{**r, "label": _label(r)} for r in rows]
    labelled.sort(key=lambda r: -(r.get(field) or 0))
    keys = (
        "timeline",
        "device",
        "memory_transfers",
        "range",
        "n_launches",
        "n_kernels_total",
        "total_gpu_time_ns",
        "metrics_absent",
    )
    result = {k: body[k] for k in keys if k in body}
    if timeline is not None:
        if tool != "nsys" or not _number(body.get("device")):
            msg = "Expected a Systems device number for the timeline."
            raise ValueError(msg)
        _validate_timeline(timeline)
    return {**result, "tool": tool, "source": source, "kernels": labelled}


def _validate_timeline(t: Result) -> None:
    fields = ("start_us", "end_us", "busy_us", "idle_us", "overlap_us", "event_count")
    if not all(_number(t.get(k)) for k in fields) or t["end_us"] <= t["start_us"]:
        msg = "Invalid timeline bounds or totals."
        raise ValueError(msg)
    if not isinstance(t.get("events"), list) or not all(
        _number(e.get("start_us"))
        and _number(e.get("end_us"))
        and t["start_us"] <= e["start_us"] < e["end_us"] <= t["end_us"]
        and e.get("kind") in ("kernel", "copy", "memset")
        for e in t["events"]
    ):
        msg = "Invalid timeline events."
        raise ValueError(msg)


def load_result(
    file: str,
    *,
    device: int = 0,
    start_us: float | None = None,
    end_us: float | None = None,
    event_limit: int = 2000,
) -> Result:
    """Read only the explicit path. Never follow paths or commands embedded in JSON."""
    path = Path(file).expanduser()
    suffix = path.suffix.lower()
    if suffix in _NATIVE:
        with exported_profile(path) as export:
            data = load_result(
                str(export),
                device=device,
                start_us=start_us,
                end_us=end_us,
                event_limit=event_limit,
            )
            data["source"] = file
            return data
    if suffix in _SQLITE:
        data = read_timeline(
            str(path), device=device, start_us=start_us, end_us=end_us, limit=event_limit
        )
        if "memory_transfers" in data:
            data["memory_transfers"].pop("sqlite_file", None)
    else:
        if device or start_us is not None or end_us is not None:
            msg = "Device and time selection require Systems SQLite or .nsys-rep."
            raise ValueError(msg)
        if suffix == ".csv":
            data = _csv(path)
        else:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
            if not isinstance(data, dict):
                msg = "Expected a JSON object."
                raise TypeError(msg)
            if data.get("tool") not in ("nsys", "ncu"):
                return data
    return normalize(data, file)


def _time(us: float) -> str:
    return f"{us / 1000:,.3f} ms" if us >= _MS else f"{us:,.3f} µs"


def _launch_step(row: Result, missing: list[str]) -> str:
    if missing:
        names = {
            "duration_us": "duration",
            "sm_throughput_pct": "compute throughput",
            "dram_throughput_pct": "DRAM throughput",
        }
        absent = ", ".join(names[k] for k in missing)
        return f"Collect {absent} for this launch before identifying a bottleneck."
    if row.get("triage", {}).get("decision") == "3":
        if row.get("top_stalls"):
            return "Use source counters to locate the instructions with the most stalls."
        return "Collect warp stall reasons to see why the GPU is waiting."
    return "Check call count and overlap in a warmed Nsight Systems trace."


def _compute(rows: list[Result]) -> Result:
    first = rows[0]
    metrics = first.get("metrics", {})
    label = first["label"]
    if first.get("id") is not None:
        label += f" #{first['id']}"
    missing = [key for key in ("sm_throughput_pct", "dram_throughput_pct") if key not in metrics]
    limits = ["Profiler replays cannot establish a whole-model speedup."]
    headline = label
    duration = first.get("duration_us")
    if duration is not None:
        headline += f" took {_time(duration)}"
    else:
        headline += " has no recorded duration"
        missing.append("duration_us")
        limits.append("Launch durations are missing. No time ranking is possible.")
    if any(row.get("duration_us") is None for row in rows) and duration is not None:
        limits.append("Some launches lack durations. Ranking covers timed launches only.")
    evidence = [
        f"{_COUNTERS[k]} {metrics[k]:g}% of peak"
        for k in ("dram_throughput_pct", "sm_throughput_pct")
        if k in metrics
    ]
    if "dram_bytes" in metrics:
        evidence.append(f"{metrics['dram_bytes']:,.0f} bytes transferred")
    if stalls := first.get("top_stalls"):
        top = stalls[0]
        evidence.append(f"{top['reason']} · {top['share_pct']:g}% of stall cycles")
    if limiter := first.get("occupancy_limiter"):
        evidence.append(f"Occupancy limited by {limiter}")
    if not missing and (hint := first.get("triage", {}).get("next")):
        evidence.append(f"Triage hypothesis: {hint}")
    return {
        "kind": "launch",
        "headline": headline,
        "scope": "Nsight Compute · "
        + ("1 recorded launch" if len(rows) == 1 else f"{len(rows)} recorded launches"),
        "evidence": evidence,
        "missing": missing,
        "limitations": limits,
        "next_step": _launch_step(first, missing),
        "next_tool": "profile",
        "hotspot": _compact(first),
    }


def _systems(data: Result) -> Result:
    rows = data["kernels"]
    t = data.get("timeline")
    limits = ["Kernel durations can overlap. Their sum is not elapsed time."]
    evidence = []
    first = rows[0] if rows else None
    headline = "No kernels in this window"
    focus = "kernel"
    if first:
        headline = f"{first['label']} · {first['time_pct']:.1f}% of kernel time"
        calls = first["calls"]
        launches = "1 launch" if calls == 1 else f"{calls:,} launches"
        evidence.append(f"{first['label']} · {launches} · {_time(first['total_ns'] / 1000)} summed")
    scope = "Nsight Systems · " + (data.get("range") or "recorded kernels")
    step = "Measure SM and DRAM throughput for the leading kernel in Nsight Compute."
    if (
        first
        and first.get("med_ns")
        and first["calls"] > 1
        and ((first.get("max_ns") or 0) * 2 > first["total_ns"])
    ):
        headline = f"One {first['label']} launch took {_time(first['max_ns'] / 1000)}"
        evidence.insert(0, f"Median {_time(first['med_ns'] / 1000)} for this kernel")
        step = "Repeat on an idle GPU and check whether the long launch recurs."
    if t:
        span = t["end_us"] - t["start_us"]
        scope = f"GPU {data['device']} · {_time(span)} window · {t['event_count']:,} CUDA events"
        evidence.extend(
            [
                f"{_time(t['idle_us'])} without recorded work",
                f"{_time(t['overlap_us'])} of simultaneous kernels and copies",
            ]
        )
        limits.append("Gaps describe the captured streams, not device-wide idleness.")
        if t["idle_us"] and (not first or t["idle_us"] > first["total_ns"] / 1000):
            focus = "gap"
            headline = f"{100 * t['idle_us'] / span:.1f}% of the window has no recorded work"
            if gap := t.get("longest_gap"):
                evidence.insert(
                    0, f"Longest gap · {_time(gap['duration_us'])} at {_time(gap['start_us'])}"
                )
            step = "Check CPU launch times and synchronization across the gaps in Nsight Systems."
        elif not first:
            step = "Check transfer direction and synchronization in the trace."
    else:
        limits.append("Export a Systems timeline to measure gaps and overlap.")
    return {
        "kind": "kernel_time",
        "focus": focus,
        "headline": headline,
        "scope": scope,
        "evidence": evidence,
        "limitations": limits,
        "next_step": step,
        "next_tool": "profile",
        "hotspot": _compact(first) if first else None,
    }


def _compact(r: Result) -> Result:
    keys = (
        "id",
        "process_id",
        "label",
        "duration_us",
        "calls",
        "total_ns",
        "time_pct",
        "avg_ns",
        "med_ns",
        "max_ns",
    )
    out = {k: r[k] for k in keys if k in r}
    if metrics := r.get("metrics"):
        out["metrics"] = {k: metrics[k] for k in _COUNTERS if k in metrics}
    if stalls := r.get("top_stalls"):
        out["top_stall"] = stalls[0]
    if limiter := r.get("occupancy_limiter"):
        out["occupancy_limiter"] = limiter
    return out


def brief(data: Result) -> Result:
    """Build the same bounded finding for terminal, MCP and the HTML agent view."""
    rows = data["kernels"]
    d = _compute(rows) if data["tool"] == "ncu" else _systems(data)
    count = data.get("n_launches", data.get("n_kernels_total", len(rows)))
    if count > len(rows):
        d["limitations"].append(f"Only {len(rows)} of {count} rows are present in this export.")
    out = {"tool": data["tool"], "source": data["source"], "row_count": len(rows), "diagnosis": d}
    out["ranking"] = [_compact(row) for row in rows[:5]]
    if t := data.get("timeline"):
        out["device"] = data["device"]
        out["timeline"] = {
            key: t[key]
            for key in (
                "start_us",
                "end_us",
                "duration_us",
                "busy_us",
                "idle_us",
                "event_count",
                "kernel_us",
                "copy_us",
                "overlap_us",
                "memset_us",
                "longest_gap",
            )
            if key in t
        }
    if rows and data["tool"] == "ncu":
        peak = max(rows, key=lambda r: r.get("metrics", {}).get("dram_throughput_pct", -1))
        if peak is not rows[0] and "dram_throughput_pct" in peak.get("metrics", {}):
            out["peak_dram"] = _compact(peak)
            d["evidence"].append(
                f"Highest DRAM throughput · {peak['label']} #{peak.get('id', '?')} · "
                f"{peak['metrics']['dram_throughput_pct']:g}% of peak"
            )
    out["summary"] = "\n".join(diagnosis_lines(d))
    return out


def _groups(data: Result) -> dict[tuple[str, ...], list[float]]:
    groups: dict[tuple[str, ...], list[float]] = defaultdict(list)
    for row in data["kernels"]:
        if data["tool"] == "nsys":
            groups[(row["name"],)].append(row["total_ns"] / 1000)
        elif row.get("duration_us") is not None:
            key = (row["name"], str(row.get("grid_size", "")), str(row.get("block_size", "")))
            groups[key].append(row["duration_us"])
    return groups


def compare_profiles(before: Result, after: Result) -> Result:
    """Compare measured times for matched kernels, never infer a model speedup."""
    if before["tool"] != after["tool"] or before.get("range") != after.get("range"):
        msg = "Compare profiles from the same tool and range."
        raise ValueError(msg)
    left, right = _groups(before), _groups(after)
    systems = before["tool"] == "nsys"
    reduce_time = sum if systems else median
    rows: list[Result] = []
    for key in left.keys() & right.keys():
        base = reduce_time(left[key])
        now = reduce_time(right[key])
        rows.append(
            {
                "name": key[0],
                "label": _label({"name": key[0]}),
                "configuration": list(key[1:]),
                "before_us": base,
                "after_us": now,
                "change_pct": round((now / base - 1) * 100, 3) if base else None,
                "delta_us": now - base,
            }
        )
    rows.sort(key=lambda r: (-abs(r["delta_us"]), r["name"], r["configuration"]))
    return {
        "baseline": before["source"],
        "scope": "Summed kernel durations"
        if systems
        else "Median replay per kernel, grid and block",
        "matched": len(rows),
        "only_before": len(left.keys() - right.keys()),
        "only_after": len(right.keys() - left.keys()),
        "rows": rows,
    }


def _page(rows: list[Result], offset: int, limit: int) -> Result:
    end = offset + limit
    return {"offset": offset, "next_offset": end if end < len(rows) else None, "matched": len(rows)}


def _query(  # noqa: PLR0913, PLR0917
    data: Result, view: str, kernel: str, order_by: str, offset: int, limit: int
) -> Result:
    out = brief(data)
    if view == "summary":
        return out
    del out["ranking"]
    if view == "timeline":
        if "timeline" not in data:
            msg = "Timeline needs an Nsight Systems SQLite export or .nsys-rep."
            raise ValueError(msg)
        t = data["timeline"]
        count = t["event_count"]
        out["timeline"]["events"] = t["events"][offset : offset + limit]
        out["next_offset"] = offset + limit if offset + limit < min(count, _MAX_EVENTS) else None
        out["timeline"]["truncated"] = len(t["events"]) < count
        out["offset"] = offset
        return out
    if view != "kernels":
        msg = "Choose summary, kernels or timeline."
        raise ValueError(msg)
    rows = [r for r in data["kernels"] if kernel.casefold() in r["name"].casefold()]
    if order_by != "time":
        metric = {
            "dram": "dram_throughput_pct",
            "traffic": "dram_bytes",
            "sm": "sm_throughput_pct",
        }[order_by]
        if not any(metric in r.get("metrics", {}) for r in rows):
            msg = f"No {metric} measured for the matching rows."
            raise ValueError(msg)
        rows.sort(key=lambda r: -r.get("metrics", {}).get(metric, -1))
    out.update(_page(rows, offset, limit))
    out["kernels"] = rows[offset : offset + limit]
    return out


def inspect_nsight(  # noqa: PLR0913
    result_file: str,
    *,
    view: Literal["summary", "kernels", "timeline"] = "summary",
    kernel: str = "",
    order_by: Literal["time", "dram", "traffic", "sm"] = "time",
    offset: int = 0,
    limit: int = 5,
    device: int = 0,
    start_us: float | None = None,
    end_us: float | None = None,
    baseline_file: str | None = None,
) -> Result:
    """Explain a saved Nsight report without running its workload.

    Accept .sqlite, .csv, profile/top_kernels JSON, or native reports via local nsys/ncu.
    Start with summary. For exact counters use kernels, optional kernel substring and
    order_by (time, dram, traffic or sm). Diagnosis covers the entire requested window.
    For Systems events use timeline. Bounds in us start at this device's first event.
    Follow next_offset or narrow the time window. Pages contain 1..100 rows.
    Pass baseline_file with summary for matched timing deltas, not a speedup verdict.
    """
    try:
        if not 0 < limit <= _MAX_PAGE or offset < 0:
            return {"error": "Require limit in 1..100 and a nonnegative offset."}
        if (view != "kernels" and (kernel or order_by != "time")) or (
            baseline_file is not None and view != "summary"
        ):
            return {"error": "Use kernels for filtering/sorting, summary for baseline_file."}
        if view == "timeline" and offset >= _MAX_EVENTS:
            return {"error": "Narrow start_us and end_us to inspect beyond 100000 events."}
        if view == "timeline":
            limit = min(limit, _MAX_EVENTS - offset)
        options = {
            "device": device,
            "start_us": start_us,
            "end_us": end_us,
            "event_limit": offset + limit if view == "timeline" else 1,
        }
        data = load_result(result_file, **options)
        if data.get("tool") not in ("ncu", "nsys"):
            return {"error": "Expected a saved Nsight report."}
        out = _query(data, view, kernel, order_by, offset, limit)
        if baseline_file is not None:
            comparison = compare_profiles(load_result(baseline_file, **options), data)
            rows = comparison["rows"]
            comparison["rows"] = rows[offset : offset + limit]
            out.update(_page(rows, offset, limit))
            out["comparison"] = comparison
    except (
        OSError,
        ValueError,
        TypeError,
        ArithmeticError,
        LookupError,
        AttributeError,
        RecursionError,
        csv.Error,
    ) as exc:
        return {"error": f"Cannot inspect Nsight profile: {exc}"}
    return out
