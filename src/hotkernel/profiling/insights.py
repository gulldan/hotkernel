"""Findings, comparisons and paginated queries for saved Nsight profiles."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from math import isclose, isfinite
from pathlib import Path
from statistics import median
from typing import Any, Literal, get_args

from hotkernel.diagnosis import diagnosis_lines
from hotkernel.profiling import capture
from hotkernel.profiling.compute_advice import scheduler_metrics
from hotkernel.profiling.copy_comparison import compare_copies
from hotkernel.profiling.labels import nsight_label
from hotkernel.profiling.opportunities import Analysis, analysis_page, analyze, has_outlier
from hotkernel.profiling.reports import grid_shortfall
from hotkernel.profiling.requests import request_page
from hotkernel.results import (
    COUNTERS,
    FULL_WINDOW,
    INPUT_ERRORS,
    Window,
    instruction_groups,
    load_result,
    nonnegative,
    normalize,
    read_json,
)
from hotkernel.terminal import render_terminal

Result = dict[str, Any]
View = Literal[
    "summary",
    "kernels",
    "timeline",
    "requests",
    "instructions",
    "opportunities",
    "gaps",
    "patterns",
    "pipeline",
]
Order = Literal["time", "dram", "traffic", "sm"]
MAX_PAGE = 100
_MS = 1000
_ORDER_METRIC = {"dram": "dram_throughput_pct", "traffic": "dram_bytes", "sm": "sm_throughput_pct"}


def _time(us: float) -> str:
    return f"{us / 1000:,.3f} ms" if us >= _MS else f"{us:,.3f} µs"


def _launch_step(row: Result, missing: list[str]) -> str:
    if "eligible_warps_per_scheduler" in scheduler_metrics(row) and row.get("top_stalls"):
        return "Use source counters to locate stalls and time the full step without profiling."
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


def _scheduler_evidence(rows: list[Result]) -> list[str]:
    first = rows[0]
    metrics = first.get("metrics", {})
    m = scheduler_metrics(first)
    lines = []
    if "eligible_warps_per_scheduler" in m:
        active = m.get("active_warps_per_scheduler")
        warps = f"{m['eligible_warps_per_scheduler']:g} eligible"
        if active is not None:
            warps += f" / {active:g} active"
        issue = f" · {m['issue_active_pct']:g}% issue activity" if "issue_active_pct" in m else ""
        lines.append(f"{warps} warps per scheduler per active cycle{issue}")
    occupancy = [
        f"{metrics[key]:g}% {label}"
        for key, label in (
            ("achieved_occupancy_pct", "achieved"),
            ("theoretical_occupancy_pct", "theoretical"),
        )
        if key in metrics
    ]
    if limiter := first.get("occupancy_limiter"):
        occupancy.append(str(limiter).replace("shared_mem", "shared memory"))
    if occupancy:
        lines.append("Occupancy · " + " · ".join(occupancy))
    launch = []
    if "grid_blocks" in m and "sm_count" in m:
        launch.append(f"{m['grid_blocks']:g} blocks for {m['sm_count']:g} SMs")
    if "waves_per_sm" in m:
        launch.append(f"{m['waves_per_sm']:g} waves per SM")
    if launch:
        lines.append(" · ".join(launch))
    short = [r for r in rows if grid_shortfall(scheduler_metrics(r))]
    if short:
        ids = ", ".join(f"#{r['id']}" for r in short[:5] if r.get("id") is not None)
        lines.append(
            f"Fewer blocks than SMs in {len(short)} launches" + (f" · {ids}" if ids else "")
        )
    return lines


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
        f"{label} {metrics[k]:g}% of peak"
        for k, label in (("dram_throughput_pct", "DRAM"), ("sm_throughput_pct", "SM"))
        if k in metrics
    ]
    if "dram_bytes" in metrics:
        evidence.append(f"{metrics['dram_bytes']:,.0f} bytes transferred")
    if stalls := first.get("top_stalls"):
        top = stalls[0]
        rate = f" · {top['warps_per_issue']:g} per issue" if "warps_per_issue" in top else ""
        evidence.append(f"{top['reason']} · {top['share_pct']:g}% of stall cycles recorded{rate}")
    evidence.extend(_scheduler_evidence(rows))
    if "dram_throughput_pct" in missing:
        limits.append("DRAM throughput was not recorded. Cache counters cannot establish it.")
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


def _coverage(t: Result) -> Result:
    """Estimate optimistic limits from interval unions across the selected streams."""
    if not t:
        return {}
    busy, idle = t["busy_us"], t["idle_us"]
    span = busy + idle
    if not span or not isclose(span, t["end_us"] - t["start_us"], abs_tol=1e-9):
        return {}

    def ideal(remaining: float) -> float | None:
        ratio = span / remaining if remaining > 0 else None
        return round(ratio, 6) if ratio is not None and isfinite(ratio) else None

    limits = {"gaps": ideal(busy)}
    result: Result = {
        "idle_pct": round(idle / span * 100, 3),
        "ideal_speedup_x": limits,
        "scope": "Selected trace window only. Gaps can hide other work. SM utilization is unknown.",
    }
    kernel = t.get("kernel_us")
    if nonnegative(kernel) and kernel <= busy:
        result["kernel_pct"] = round(kernel / span * 100, 3)
    copies, overlap = t.get("copy_us"), t["overlap_us"]
    if nonnegative(copies) and overlap <= copies <= busy:
        exposed = round(copies - overlap, 6)
        if "kernel_pct" in result and (overlap > kernel or exposed > round(busy - kernel, 6)):
            return result
        result["exposed_copy_us"] = exposed
        result["exposed_copy_pct"] = round(exposed / span * 100, 3)
        if exposed and t.get("memset_us", True):
            result["scope"] += " Copies outside kernels can still overlap memsets."
        limits["exposed_copies"] = ideal(round(span - exposed, 6))
        limits["gaps_and_exposed_copies"] = ideal(round(busy - exposed, 6))
    return result


def _coverage_evidence(t: Result, coverage: Result) -> list[str]:
    if not coverage:
        return [f"{_time(t['idle_us'])} without recorded work"]
    parts = [f"Gaps {_time(t['idle_us'])} ({coverage['idle_pct']:g}%)"]
    if "kernel_pct" in coverage:
        parts.insert(0, f"Kernels {coverage['kernel_pct']:g}%")
    limits = coverage["ideal_speedup_x"]
    ratio = limits["gaps"]
    target = "gaps" if t["idle_us"] else ""
    if coverage.get("exposed_copy_us"):
        parts.append(f"Copies outside kernels {coverage['exposed_copy_pct']:g}%")
        target = "gaps and exposed copies" if target else "exposed copies"
        ratio = limits["gaps_and_exposed_copies"]
    lines = [" · ".join(parts)]
    if ratio is not None and target:
        lines.append(
            f"Ideal trace speedup from removing {target} · {ratio:.4f}\N{MULTIPLICATION SIGN}"
        )
    return lines


def _systems(data: Result, analysis: Analysis, coverage: Result) -> Result:
    t = data.get("timeline")
    limits = ["Kernel durations can overlap. Their sum is not elapsed time."]
    evidence = []
    first = analysis.kernel
    headline = "No kernels in this window"
    focus = analysis.focus
    if first is not None:
        headline = f"{first['label']} · {first['time_pct']:.1f}% of kernel time"
        calls = first["calls"]
        launches = "1 launch" if calls == 1 else f"{calls:,} launches"
        evidence.append(f"{first['label']} · {launches} · {_time(first['total_ns'] / 1000)} summed")
    scope = "Nsight Systems · " + (data.get("range") or "recorded kernels")
    step = "Measure SM and DRAM throughput for the leading kernel in Nsight Compute."
    if first is not None and has_outlier(first):
        headline = f"One {first['label']} launch took {_time(first['max_ns'] / 1000)}"
        evidence.insert(0, f"Median {_time(first['med_ns'] / 1000)} for this kernel")
        step = "Repeat on an idle GPU and check whether the long launch recurs."
    if t:
        span = t["end_us"] - t["start_us"]
        if (
            first is not None
            and first is not data["kernels"][0]
            and "active_us" in first
            and not has_outlier(first)
        ):
            headline = (
                f"{first['label']} ran during {100 * first['active_us'] / span:.1f}% of the window"
            )
        scope = f"GPU {data['device']} · {_time(span)} window · {t['event_count']:,} CUDA events"
        evidence.extend(_coverage_evidence(t, coverage))
        limits.append(coverage.get("scope", "Gaps describe only the captured streams."))
        if focus == "gap":
            headline = f"{100 * t['idle_us'] / span:.1f}% of the window has no recorded work"
            if gap := t.get("longest_gap"):
                evidence.insert(
                    0, f"Longest gap · {_time(gap['duration_us'])} at {_time(gap['start_us'])}"
                )
            step = "Check CPU launch times and synchronization across the gaps in Nsight Systems."
        elif focus in ("copy", "communication"):
            duration = _time(t["patterns"][f"exposed_{focus}_us"])
            headline = (
                f"Copies occupied {duration} outside kernel execution"
                if focus == "copy"
                else f"NCCL ran for {duration} outside computation"
            )
            step = analysis.choices[0].change
        elif first is None:
            step = "Check transfer direction and synchronization in the trace."
    else:
        limits.append("Export a Systems timeline to measure gaps and overlap.")
        if analysis.choices[0].kind == "communication":
            step = analysis.choices[0].change
    return {
        "kind": "kernel_time",
        "focus": focus,
        "headline": headline,
        "scope": scope,
        "evidence": evidence,
        "limitations": limits,
        "next_step": step,
        "next_tool": "profile",
        "hotspot": _compact(first) if first is not None else None,
    }


def _compact(r: Result) -> Result:
    keys = (
        "id",
        "process_id",
        "device",
        "cc",
        "label",
        "duration_us",
        "calls",
        "total_ns",
        "active_us",
        "time_pct",
        "avg_ns",
        "med_ns",
        "max_ns",
    )
    out = {k: r[k] for k in keys if k in r}
    if metrics := r.get("metrics"):
        out["metrics"] = {k: metrics[k] for k in COUNTERS if k in metrics} | scheduler_metrics(r)
    if stalls := r.get("top_stalls"):
        out["top_stall"] = stalls[0]
    if limiter := r.get("occupancy_limiter"):
        out["occupancy_limiter"] = limiter
    return out


def _compact_timeline(t: Result, coverage: Result) -> Result:
    window = {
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
    if coverage:
        window["coverage"] = coverage
    return window


def brief(data: Result, limit: int = 5) -> Result:
    """Build the same bounded finding for terminal, MCP and the HTML agent view."""
    rows = data["kernels"]
    analysis = analyze(data)
    coverage = _coverage(data.get("timeline", {}))
    d = _compute(rows) if data["tool"] == "ncu" else _systems(data, analysis, coverage)
    count = data.get("n_launches", data.get("n_kernels_total", len(rows)))
    if count > len(rows):
        d["limitations"].append(f"Only {len(rows)} of {count} rows are present in this export.")
    out = {
        "tool": data["tool"],
        "source": data["source"],
        "row_count": len(rows),
        "recorded_count": count,
        "diagnosis": d,
    }
    if data["tool"] == "ncu" and count > len(rows):
        d["scope"] = f"Nsight Compute · {len(rows)} of {count} recorded launches"
    if samples := data.get("hot_instructions"):
        out["instruction_count"] = sum(len(group["instructions"]) for group in samples)
        if out["instruction_count"]:
            d["next_tool"] = "inspect_nsight"
            d["next_args"] = {"result_file": data["source"], "view": "instructions"}
            d["next_step"] = (
                "Check the leading stall reason at the selected instruction in Nsight Compute."
            )
            d["limitations"].append(
                "Instruction samples cover the first recorded launch per kernel."
            )
    if limit:
        out["ranking"] = [_compact(row) for row in rows[:limit]]
    if t := data.get("timeline"):
        out["device"] = data["device"]
        out["timeline"] = _compact_timeline(t, coverage)
    if rows and data["tool"] == "ncu":
        peak = max(rows, key=lambda r: r.get("metrics", {}).get("dram_throughput_pct", -1))
        if peak is not rows[0] and "dram_throughput_pct" in peak.get("metrics", {}):
            out["peak_dram"] = _compact(peak)
            d["evidence"].append(
                f"Highest DRAM throughput · {peak['label']} #{peak.get('id', '?')} · "
                f"{peak['metrics']['dram_throughput_pct']:g}% of peak"
            )
    if limit:
        experiments = analysis.opportunities()
        d["pipeline"] = [item.public() for item in analysis.pipeline]
        d["recommendation"] = next(iter(experiments), None)
        out["opportunities"] = experiments
        out["summary"] = "\n".join(diagnosis_lines(d))
    return out


@dataclass
class _Group:
    calls: int = 0
    times: list[float] = field(default_factory=list)


def _compute_device(row: Result) -> tuple[str, str]:
    """Keep targets separate when a combined export reuses one device ordinal."""
    ordinal = row.get("device")
    return "" if ordinal is None else str(ordinal), str(row.get("cc") or "").strip()


def _groups(data: Result) -> dict[tuple[str, ...], _Group]:
    groups = defaultdict(_Group)
    for row in data["kernels"]:
        if data["tool"] == "nsys":
            group = groups[(row["name"],)]
            group.times.append(row["total_ns"] / 1000)
            group.calls += row["calls"]
        elif row.get("duration_us") is not None:
            key = (
                row["name"],
                str(row.get("grid_size", "")),
                str(row.get("block_size", "")),
                *_compute_device(row),
            )
            group = groups[key]
            group.times.append(row["duration_us"])
            group.calls += 1
    return dict(groups)


def comparison_key(data: Result) -> tuple[str, str, str]:
    """Separate devices and capture scopes before matching individual kernel configurations."""
    device = data.get("device")
    if data["tool"] == "ncu":
        device = sorted({_compute_device(k) for k in data["kernels"]})
    return str(data["tool"]), str(data.get("range", "")), str(device)


def compare_profiles(before: Result, after: Result) -> Result:
    """Compare measured times for matched kernels, never infer a model speedup."""
    if comparison_key(before) != comparison_key(after):
        msg = "Compare profiles from the same tool, device, compute capability and range."
        raise ValueError(msg)
    left, right = _groups(before), _groups(after)
    systems = before["tool"] == "nsys"
    reduce_time = sum if systems else median
    rows: list[Result] = []
    for key in sorted(left.keys() & right.keys()):
        base = reduce_time(left[key].times)
        now = reduce_time(right[key].times)
        rows.append(
            {
                "name": key[0],
                "label": nsight_label(key[0]),
                "configuration": list(key[1:3]),
                **({"device": key[3]} if not systems and key[3] else {}),
                **({"cc": key[4]} if not systems and key[4] else {}),
                "before_calls": left[key].calls,
                "after_calls": right[key].calls,
                "before_us": base,
                "after_us": now,
                "change_pct": round((now / base - 1) * 100, 3) if base else None,
                "delta_us": now - base,
            }
        )
    rows.sort(key=lambda r: (-abs(r["delta_us"]), r["name"], r["configuration"]))
    result: Result = {
        "baseline": before["source"],
        "scope": "Summed kernel durations"
        if systems
        else "Median replay per kernel, grid and block",
        "matched": len(rows),
        "count_changes": sum(r["before_calls"] != r["after_calls"] for r in rows),
        "only_before": len(left.keys() - right.keys()),
        "only_after": len(right.keys() - left.keys()),
        "rows": rows,
    }
    if not systems:
        return result
    if changes := compare_copies(before, after):
        result["transfers"] = changes
    if windows := _windows(before, after):
        result["windows"] = windows
    return result


def _windows(before: Result, after: Result) -> list[Result]:
    fields = ("duration_us", "busy_us", "idle_us", "event_count")
    windows = []
    for profile in (before, after):
        t = profile.get("timeline")
        if not isinstance(t, dict) or not all(nonnegative(t.get(k)) for k in fields):
            return []
        duration, busy, idle = t["duration_us"], t["busy_us"], t["idle_us"]
        if "start_us" in t or "end_us" in t:
            if not all(nonnegative(t.get(k)) for k in ("start_us", "end_us")):
                return []
            if not isclose(t["start_us"] + duration, t["end_us"]):
                return []
        if (
            type(t["event_count"]) is not int
            or duration <= 0
            or max(busy, idle) > duration
            or not isclose(busy + idle, duration)
        ):
            return []
        window = {k: t[k] for k in fields}
        window["idle_pct"] = round(idle / duration * 100, 3)
        windows.append(window)
    return windows


def _page(rows: list[Result], offset: int, limit: int) -> Result:
    end = offset + limit
    return {"offset": offset, "next_offset": end if end < len(rows) else None, "matched": len(rows)}


def _kernels(data: Result, kernel: str, order_by: Order) -> list[Result]:
    name = kernel.casefold()
    rows = [
        r for r in data["kernels"] if name in r["name"].casefold() or name in r["label"].casefold()
    ]
    if order_by != "time" and rows:
        metric = _ORDER_METRIC[order_by]
        if not any(metric in r.get("metrics", {}) for r in rows):
            msg = f"No {metric} measured for the matching rows."
            raise ValueError(msg)
        rows.sort(key=lambda r: -r.get("metrics", {}).get(metric, -1))
    return rows


def _instructions(file: str, kernel: str, offset: int, limit: int) -> Result:
    path = Path(file).expanduser()
    if path.suffix.lower() in {".ncu-rep", ".ncu-repz"}:
        groups = capture.source_counters(path)
    elif path.suffix.lower() == ".json":
        groups = read_json(path).get("hot_instructions")
    else:
        groups = None
    if groups is None or len(groups) == 0:
        msg = "Use a Compute capture or saved profile JSON collected with ncu_source=True."
        raise ValueError(msg)
    rows = [
        {
            **inst,
            "kernel": group.get("name") or group["kernel"],
            "label": group["label"],
            "kernel_samples": group["stall_samples"],
        }
        for group in instruction_groups(groups)
        if kernel.casefold() in (group.get("name") or group["kernel"]).casefold()
        or kernel.casefold() in group["label"].casefold()
        for inst in group["instructions"]
    ]
    rows.sort(key=lambda r: -r["stall_samples"])
    return {
        "tool": "ncu",
        "source": file,
        "instructions": rows[offset : offset + limit],
        **_page(rows, offset, limit),
    }


def _timeline(data: Result) -> Result:
    if "next_offset" not in data.get("timeline", {}):
        msg = "Timeline needs an Nsight Systems SQLite export or .nsys-rep."
        raise ValueError(msg)
    t = data["timeline"]
    out = brief(data, limit=0)
    out["timeline"].update(events=t["events"], truncated=t["truncated"])
    out.update(offset=t["offset"], next_offset=t["next_offset"])
    return out


def _profile_page(
    data: Result, view: View, offset: int, limit: int, reduction_pct: float
) -> Result:
    if view == "timeline":
        return _timeline(data)
    return analysis_page(data, view, offset, limit, reduction_pct)


def _validate_query(view: str, kernel: str, order_by: str, offset: int, limit: int) -> None:
    if type(limit) is not int or type(offset) is not int or not 0 < limit <= MAX_PAGE or offset < 0:
        msg = "Require limit in 1..100 and a nonnegative offset."
        raise ValueError(msg)
    if view not in get_args(View) or order_by not in get_args(Order):
        msg = "Unknown Nsight view or sorting metric."
        raise ValueError(msg)
    if (view != "kernels" and order_by != "time") or (
        view not in ("kernels", "instructions") and kernel
    ):
        msg = "Filter kernels or instructions by name. Only kernels can be sorted."
        raise ValueError(msg)


def _validate_window(view: View, window: Window) -> None:
    if view == "instructions" and window != FULL_WINDOW:
        msg = "Device and time selection require Systems SQLite or .nsys-rep."
        raise ValueError(msg)
    if view == "requests" and (window.start_us is not None or window.end_us is not None):
        msg = "Use the requests view on a complete pass without time filters."
        raise ValueError(msg)


def inspect_nsight(  # noqa: PLR0913
    result_file: str,
    *,
    view: View = "summary",
    kernel: str = "",
    order_by: Order = "time",
    offset: int = 0,
    limit: int = 5,
    device: int = 0,
    start_us: float | None = None,
    end_us: float | None = None,
    baseline_file: str | None = None,
    reduction_pct: float | None = None,
) -> Result:
    """Explain a saved Nsight report without running its workload.

    Read SQLite, CSV, profile/top_kernels JSON or a native file via local nsys/ncu.
    Choose summary for the main finding, kernels for counters, instructions for sampled
    stalls with ncu_source=True, or timeline for Systems events. Filter kernels and
    instructions by name. Sort kernels by time, dram, traffic or sm. Diagnosis covers
    the whole selected window. Times in µs start at this device's first event.
    Choose requests for a full serving SQLite export with HotKernel NVTX markers.
    Follow trace_index to inspect anonymous request timing on the GPU timeline.
    Systems timeline.coverage gives time shares and ideal speedups within this trace
    only. Use Compute counters for SM utilization.
    Choose pipeline for possible fusion chains and GPU pre/postprocessing. Same-stream
    order cannot prove data flow. Copy direction alone cannot identify CPU operations.
    Choose opportunities for ranked experiments. Optional reduction_pct models a
    shorter target interval with other work fixed (default 50%). Choose gaps for
    the five longest gaps with correlated CUDA APIs, patterns for repeated sequences,
    overlap, categories and the ten busiest streams. Never sum projected savings.
    Use sqlite_file for repeated timeline queries. Follow next_offset for pages of
    1..100 rows. Compare matching timings with baseline_file in the summary view.
    """
    try:
        _validate_query(view, kernel, order_by, offset, limit)
        if baseline_file is not None and view != "summary":
            return {"error": "Use summary with baseline_file."}
        if reduction_pct is not None and view != "opportunities":
            msg = "Use reduction_pct with the opportunities view."
            raise ValueError(msg)
        window = Window(device, start_us, end_us)
        _validate_window(view, window)
        if view == "requests":
            return request_page(result_file, device, offset, limit)
        if view == "instructions":
            out = _instructions(result_file, kernel, offset, limit)
        else:
            raw = load_result(
                result_file,
                window=window,
                event_limit=limit if view == "timeline" else 1,
                event_offset=offset if view == "timeline" else 0,
            )
            data = normalize(raw, result_file)
            if view in ("timeline", "gaps", "patterns", "pipeline", "opportunities"):
                out = _profile_page(
                    data, view, offset, limit, 50 if reduction_pct is None else reduction_pct
                )
            elif view == "kernels":
                rows = _kernels(data, kernel, order_by)
                out = brief(data, limit=0)
                out.update(_page(rows, offset, limit), kernels=rows[offset : offset + limit])
            elif baseline_file is not None:
                before = load_result(baseline_file, window=window, event_limit=1)
                comparison = compare_profiles(normalize(before, baseline_file), data)
                rows = comparison["rows"]
                comparison["rows"] = rows[offset : offset + limit]
                out = brief(data, limit=0)
                out.update(_page(rows, offset, limit), comparison=comparison)
            elif offset:
                return {"error": "Use kernels, instructions, timeline or a comparison with offset."}
            else:
                return brief(data, limit=limit)
        out["summary"] = render_terminal(out)
    except INPUT_ERRORS as exc:
        return {"error": f"Cannot inspect Nsight profile: {exc}"}
    return out
