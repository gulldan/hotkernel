"""Compact terminal views for live measurements and their local replays."""

from __future__ import annotations

import math
import re
import textwrap
from typing import Any

from hotkernel.diagnosis import location_text, model_experiments, trial_lines
from hotkernel.models.diagnosis import movement_line
from hotkernel.models.review import trial_error
from hotkernel.profiling.labels import kernel_label, nsight_label

Result = dict[str, Any]
_VERDICTS = {
    "faster": "Faster",
    "slower": "Slower",
    "inconclusive": "No clear difference",
    "incorrect": "Outputs differ",
    "invalid": "Comparison failed",
    "confirmed": "Speedup confirmed",
    "unconfirmed": "Keep the baseline  ·  Speedup unconfirmed",
    "rejected": "Keep the baseline  ·  Candidate rejected",
    "running": "Search in progress",
    "error": "Search stopped",
}
_STAGES = {
    "read_ms": "Reading input",
    "open_ms": "Opening files",
    "generate_ms": "Generating input",
    "parse_ms": "Parsing",
    "compute_ms": "Computation",
    "infer_ms": "Inference",
    "write_ms": "Writing output",
    "release_ms": "Freeing memory",
    "decode_ms": "Decoding",
    "model_ms": "Running the model",
    "utf8_ms": "Text conversion",
    "transfer_ms": "Data transfer",
}
_WIDTH = 14
_MICROS_PER_MS = 1000
_MISSING = "—"
_TIMES = "\N{MULTIPLICATION SIGN}"
_DASH = "\N{EN DASH}"


def _bar(fraction: float) -> str:
    if not math.isfinite(fraction):
        return " " * _WIDTH
    steps = round(_WIDTH * 8 * min(1, max(0, fraction)))
    whole, part = divmod(max(1, steps) if fraction > 0 else 0, 8)
    return ("█" * whole + (" ▏▎▍▌▋▊▉"[part] if part else "")).ljust(_WIDTH, "░")


def _short(label: str, limit: int = 52) -> str:
    if len(label) <= limit:
        return label
    return label[: limit - 19] + "…" + label[-18:]


def _share(pct: float, label: str, *, lead: bool = True) -> str:
    marker = "▸" if lead else " "
    return f"{marker} {_bar(pct / 100)}  {pct:>5.4g}%  {_short(label)}"


def _verdict(data: Result) -> str:
    status = data.get("verdict") or data.get("status")
    label = _VERDICTS.get(status, "No verdict")
    if not data.get("speedup") or status in {"invalid", "incorrect", "rejected"}:
        return label
    ratio = f"{data['speedup']:.4g}{_TIMES}"
    if status in {"unconfirmed", "inconclusive"}:
        return f"{label}  ·  Observed ratio {ratio}"
    return f"{label}  ·  {ratio}"


def _timing(data: Result) -> list[str]:
    medians = data.get("holdout_median_ms", {})
    times = [
        medians.get(side) or data.get(f"{side}_ms") or data.get(side, {}).get("median_ms")
        for side in ("baseline", "candidate")
    ]
    lines = []
    if all(times):
        scope = " on held-out inputs" if medians else ""
        lines.extend(("", f"Median time for the whole command{scope}"))
        for label, ms in zip(("Baseline", "Candidate"), times, strict=True):
            lines.append(f"  {label:<9} {_bar(ms / max(times))}  {ms:.4g} ms")
    ranges = [
        f"{lo:.4g}{_DASH}{hi:.4g}{_TIMES}"
        for row in data.get("checks", [data])
        if row.get("speedup_ci95")
        for lo, hi in [row["speedup_ci95"]]
    ]
    if ranges:
        title = "95% intervals by series" if "checks" in data else "95% confidence interval"
        lines.append(f"  {title}  " + "  ·  ".join(ranges))
    return lines


def _verify(data: Result) -> list[str]:
    lines = [f"CPU candidate  ·  {_verdict(data)}"]
    if data.get("reason"):
        lines.append(f"! {data['reason']}")
    size = data.get("output_bytes") or data.get("output", {}).get("bytes")
    if size and data.get("speedup"):
        lines.append(f"  {data['pairs_requested']} pairs  ·  Output matched on all {size:,} bytes")
    lines.extend(_timing(data))
    step = {
        "faster": "Repeat twice on representative inputs before switching.",
        "incorrect": "Keep the baseline and check the candidate's output.",
        "invalid": "Check that the baseline gives the same output on every run.",
    }.get(data["verdict"], "Keep the baseline.")
    return [*lines, "", f"→ {step}"]


def _search(data: Result) -> list[str]:
    unit = "candidate" if data["tested"] == 1 else "candidates"
    lines = [_verdict(data), f"  CPU search  ·  {data['tested']} {unit} tested"]
    if "selected" in data:
        choices = [
            ", ".join(f"{k}={v}" for k, v in data[key].items()) for key in ("baseline", "selected")
        ]
        lines.append(f"  Baseline  {choices[0]}    Finalist  {choices[1]}")
    lines.extend(_timing(data))
    status = data["status"]
    audit = data.get("audit", {})
    if audit.get("speedup"):
        lines.append(f"  Full input  {audit['speedup']:.4g}{_TIMES}  ·  two pairs only")
    if status == "running":
        return [*lines, "", "→ Reopen the saved result when the search finishes."]
    if status in {"error", "rejected"}:
        last = audit or (data["checks"] or [{}])[-1]
        if reason := last.get("reason") or last.get("error"):
            lines.append(f"! {reason}")
        return [*lines, "", "→ Check the output and compare the baseline against itself."]
    return lines + _focus(data["diagnosis"], confirmed=status == "confirmed")


def _stage_name(stage: Result) -> str:
    name, label = str(stage["name"]), str(stage.get("label") or "")
    if label and not re.search(r"[\u0400-\u04ff]", label):
        return label
    return _STAGES.get(name, name)


def _focus(diagnosis: Result, *, confirmed: bool) -> list[str]:
    side = "candidate" if confirmed else "baseline"
    row = diagnosis["focus"][side]
    lines = [""]
    if row:
        lines.append(f"{side.capitalize()} profile  ·  separate measurements")
    stage, spot = row.get("stage"), row.get("hotspot")
    if stage:
        name = f"{_stage_name(stage)}  ·  {stage['ms']:.4g} ms"
        lines.append(_share(stage["stage_pct"], f"of stage time  ·  {name}"))
    if spot:
        lines.append(_share(spot["cycles_pct"], f"of sampled CPU cycles  ·  {spot['symbol']}"))
    if stage:
        lines.extend(
            ("", "→ Time the steps inside the largest stage, then retest the full command.")
        )
    elif spot:
        lines.extend(("", _perf_step(diagnosis, row.get("samples"))))
    else:
        lines.append("→ Measure individual stages or run cpu-profile to locate the hot code.")
    return lines


def _perf_step(diagnosis: Result, samples: int | None) -> str:
    if samples == 1:
        return "→ One sample is too few. Profile a longer run."
    if diagnosis.get("kind") == "cpu_address":
        return "→ Keep function names in the build and profile again."
    if diagnosis.get("next_tool") == "profile_cpu":
        return "→ Check why the second perf run failed, then profile again."
    return "→ Check the top function for repeated work. Test one change with cpu-verify."


def _profile(data: Result) -> list[str]:
    diag = data["diagnosis"]
    samples = data.get("samples")
    if not (lead := diag.get("hotspot")):
        if diag.get("next_tool") == "verify_cpu":
            return ["→ Compare full commands with cpu-verify. It works without perf."]
        return ["→ Check the command and profile a longer run."]
    title = "Unresolved address" if diag.get("kind") == "cpu_address" else "Top CPU function"
    lines = [f"{title}  ·  {_short(lead['symbol'])}"]
    if samples:
        unit = "sample" if samples == 1 else "samples"
        lines.append(f"  CPU {data['core']}  ·  {samples:,} {unit}")
    lines.extend(("", "Share of sampled user-space cycles"))
    for i, row in enumerate((data.get("hotspots") or [lead])[:5]):
        name = f"{row['symbol']}  ·  {row['dso']}"
        lines.append(_share(row["cycles_pct"], name, lead=i == 0))
    return [*lines, "", _perf_step(diag, samples)]


def _kernel(row: Result) -> str:
    name = str(row.get("name") or "")
    return kernel_label(name) or str(row.get("short_name") or name or "Unnamed kernel")


def _gpu_warnings(state: Result) -> list[str]:
    lines = []
    if (count := state.get("other_process_count")) is None:
        lines.append("! No GPU process data available.")
    elif count:
        unit = "process" if count == 1 else "processes"
        lines.append(f"! Observed {count} other GPU {unit}. Repeat on an idle GPU.")
    if state.get("throttled"):
        lines.append("! GPU clocks dropped. Check cooling and power.")
    return lines


def _model_actions(diag: Result) -> list[str]:
    lines = []
    if trials := diag.get("trials"):
        lines.extend(line for row in trial_lines(trials) for line in textwrap.wrap(row, 76))
        lines.append("")
    for tip in model_experiments(diag):
        if trials:
            lines.append(f"Baseline  {tip['evidence']}{location_text(tip)}")
            continue
        lines.extend(
            [
                f"→ {tip['title']}{location_text(tip)}",
                *textwrap.wrap(tip["evidence"], 76),
                *textwrap.wrap(tip["change"], 76),
                *textwrap.wrap(tip["verify"], 76),
                "",
            ]
        )
    if trials and diag.get("pipeline"):
        lines.append("")
    return lines


def _model(data: Result) -> list[str]:
    timing, diag = data["latency"], data["diagnosis"]
    lead = diag.get("hotspot")
    lines = []
    for key, label in (("candidate", "Modified model"), ("compile", "torch.compile")):
        if trial := data.get(key):
            verdict = trial_error(trial) or _verdict(trial["comparison"])
            lines.append(f"{label}  ·  {verdict}")
    if not lines:
        lines.append(
            f"Most CUDA time  ·  {_short(_kernel(lead))}" if lead else "No timed CUDA events"
        )
    lines.extend(
        [
            f"  {data['device']['name']}  ·  {timing['n']} baseline calls",
            f"  Median  {timing['p50_ms']:.4g} ms  ·  95th percentile  {timing['p95_ms']:.4g} ms",
            *_gpu_warnings(data.get("gpu_state") or {}),
            "",
        ]
    )
    if movement := movement_line(data.get("profile", {})):
        lines.extend([*textwrap.wrap(movement, 76), ""])
    lines.extend(_model_actions(diag))
    if not lead:
        return [*lines, "→ Check GPU execution and access to CUDA profiling tools (CUPTI)."]
    lines.append("Share of total CUDA event time  ·  baseline events can overlap")
    for i, row in enumerate((data.get("profile", {}).get("kernels") or [lead])[:5]):
        if "pct" in row:
            lines.append(_share(row["pct"], _kernel(row), lead=i == 0))
        else:
            lines.append(f"  {_short(_kernel(row))}  ·  {row['device_time_us']:.4g} µs total")
    step = (
        "Check whether memory operations delay computation in Nsight Systems."
        if diag["kind"] in {"cuda_copy", "cuda_memset"}
        else "Compare memory and compute throughput for the top kernel in Nsight Compute."
    )
    return [*lines, "", f"→ {step}"]


def _duration(us: float | None) -> str:
    if us is None:
        return _MISSING
    return f"{us / _MICROS_PER_MS:.4g} ms" if us >= _MICROS_PER_MS else f"{us:.4g} µs"


def _traffic(size: float | None) -> str:
    if size is None:
        return _MISSING
    for unit, factor in (("TB", 1e12), ("GB", 1e9), ("MB", 1e6), ("kB", 1e3)):
        if size >= factor:
            return f"{size / factor:.3g} {unit}"
    return f"{size:g} B"


def _nsight_label(row: Result, width: int = 18) -> str:
    name = str(row.get("name") or "")
    label = str(row.get("label") or (nsight_label(name) if name else row.get("kind")) or "Kernel")
    suffix = f" #{row['id']}" if row.get("id") is not None else ""
    if len(label) + len(suffix) > width:
        label = label[: max(1, width - len(suffix) - 1)] + "…"
    return (label + suffix)[:width]


def _compute_table(rows: list[Result]) -> list[str]:
    counters = (
        ("DRAM", "dram_throughput_pct"),
        ("SM", "sm_throughput_pct"),
        ("Tensor", "tensor_pipe_pct"),
    )
    if len(rows) == 1:
        row = rows[0]
        metrics = row.get("metrics") or {}
        values = [_nsight_label(row, 32)]
        if row.get("duration_us") is not None:
            values.append(_duration(row["duration_us"]) + " replay")
        if metrics.get("dram_bytes") is not None:
            values.append(_traffic(metrics["dram_bytes"]) + " moved")
        lines = ["  ·  ".join(values)]
        for label, key in (
            *counters,
            ("Memory", "memory_throughput_pct"),
            ("Occupancy", "achieved_occupancy_pct"),
        ):
            if (pct := metrics.get(key)) is not None:
                lines.append(f"  {label:<10} {_bar(pct / 100)}  {pct:>6.4g}%")
        return lines
    maximum = max((r.get("duration_us") or 0 for r in rows), default=0)
    lines = [
        f"  {'Launch':18} {'Replay time':24} {'DRAM':>7} {'SM':>7} {'Tensor':>7} {'Traffic':>9}"
    ]
    for i, row in enumerate(rows):
        metrics = row.get("metrics") or {}
        us = row.get("duration_us")
        bar = _bar(us / maximum) if us is not None and maximum else " " * _WIDTH
        columns = [
            f"{pct:.4g}%" if (pct := metrics.get(key)) is not None else _MISSING
            for _, key in counters
        ]
        readings = " ".join(f"{value:>7}" for value in columns)
        lines.append(
            f"{'▸' if i == 0 else ' '} {_nsight_label(row):18} {bar} {_duration(us):>9} {readings} "
            f"{_traffic(metrics.get('dram_bytes')):>9}"
        )
    return lines


def _systems_table(rows: list[Result]) -> list[str]:
    lines = ["  Kernel time (summed)       Total      Calls   Kernel"]
    for i, row in enumerate(rows):
        pct = row["time_pct"]
        duration = _duration(row["total_ns"] / 1000)
        lines.append(
            f"{'▸' if i == 0 else ' '} {_bar(pct / 100)} {pct:>6.4g}%  {duration:>9}  "
            f"{row['calls']:>8,}   "
            f"{_nsight_label(row, 26)}"
        )
    return lines


def _window(t: Result) -> list[str]:
    span = t["end_us"] - t["start_us"]
    lines = [
        (
            f"  {_duration(span)} window  ·  {_duration(t['idle_us'])} gaps"
            f"  ·  {_duration(t['overlap_us'])} kernel/copy overlap"
        )
    ]
    if "events" not in t:
        return lines
    lines.extend(("", "  Event span          Start     Duration   Stream  Operation"))
    for event in t["events"]:
        start, end = event["start_us"], event["end_us"]
        left = min(_WIDTH - 1, math.floor(_WIDTH * (start - t["start_us"]) / span))
        right = max(left + 1, math.ceil(_WIDTH * (end - t["start_us"]) / span))
        bar = "░" * left + "█" * (right - left) + "░" * (_WIDTH - right)
        stream = event.get("lane", event.get("stream"))
        lines.append(
            f"  {bar} {_duration(start):>10}  {_duration(end - start):>10}  "
            f"{stream if stream is not None else _MISSING:>7}  {_nsight_label(event, 26)}"
        )
    return lines


def _nsight_diff(data: Result) -> list[str]:
    rows = data["rows"]
    lines = [f"{data['scope']}  ·  {data['matched']} matched"]
    if windows := data.get("windows"):
        before, after = windows
        lines.append(
            f"  Gaps in recorded activity  ·  {before['idle_pct']:.1f}% before"
            f"  →  {after['idle_pct']:.1f}% after"
        )
    lines.extend(f"  {item['summary']}" for item in data.get("transfers", []))
    if data["only_before"] or data["only_after"]:
        lines.append(f"  Only before  {data['only_before']}  ·  Only after  {data['only_after']}")
    if data.get("count_changes"):
        lines.append("  Launch counts differ. Check call counts before comparing times.")
    if not rows:
        return lines
    size = max(abs(row["delta_us"]) for row in rows) or 1
    lines.extend(("", f"  {'Kernel':22} {'Before':>10}  {'After':>10}  {'Change':>8}  Absolute Δ"))
    for row in rows:
        pct = row.get("change_pct")
        change = _MISSING if pct is None else (f"{pct:+.2f}%" if pct else "0%")
        lines.append(
            f"  {_nsight_label(row, 22):22} {_duration(row['before_us']):>10}  "
            f"{_duration(row['after_us']):>10}  {change:>8}  {_bar(abs(row['delta_us']) / size)}"
        )
        if row.get("before_calls") != row.get("after_calls"):
            lines.append(f"    Launches  {row['before_calls']:,} → {row['after_calls']:,}")
    return lines


def _instruction_table(data: Result) -> list[str]:
    lines = [f"Nsight Compute  ·  {data['matched']} sampled instructions"]
    if not data["instructions"]:
        lines.append("  No rows on this page.")
    for row in data["instructions"]:
        share = row["share_pct"]
        lines.append(
            f"  {_bar(share / 100)} {share:.1f}%  {row['stall_samples']:,} samples  "
            f"{_short(row['label'], 32)}"
        )
        lines.append(f"    {row.get('address', '')}  {_short(row['sass'], 40)}")
        if reason := row.get("top_stall"):
            lines.append(f"    Leading stall  {reason}")
        if source := row.get("line"):
            lines.append(f"    {_short(source, 76)}")
    return lines


def _nsight_summary(diag: Result) -> list[str]:
    lead = diag.get("hotspot") or {}
    if diag.get("kind") == "launch":
        if missing := diag.get("missing"):
            names = {
                "dram_throughput_pct": "DRAM throughput",
                "sm_throughput_pct": "SM throughput",
                "duration_us": "replay time",
            }
            metrics = ", ".join(names[k] for k in missing if k in names)
            return [f"→ Measure {metrics} for this launch."]
        return [f"→ {diag['next_step']}"] if diag.get("next_step") else []
    lines = []
    if lead.get("med_ns") and lead.get("max_ns") and lead.get("calls", 0) > 1:
        longest = _duration(lead["max_ns"] / 1000)
        median = _duration(lead["med_ns"] / 1000)
        lines.append(f"  Leading kernel  ·  Median {median}  ·  Longest call {longest}")
    if step := diag.get("next_step"):
        lines.append(f"→ {step}")
    return lines


def _nsight_rows(data: Result, title: str) -> list[str]:
    timeline = data.get("timeline") or {}
    diag = data.get("diagnosis") or {}
    page = "kernels" in data or "events" in timeline
    rows = data["kernels"] if "kernels" in data else data.get("ranking", [])
    if not rows and not page and diag.get("hotspot"):
        rows = [diag["hotspot"]]
    compute = data["tool"] == "ncu"
    if timeline and "kernels" not in data:
        events = timeline["event_count"]
        unit = "event" if events == 1 else "events"
        lines = [f"{title}  ·  GPU {data['device']}  ·  {events:,} recorded {unit}"]
        lines.extend(_window(timeline))
    else:
        count = data.get("matched", data.get("row_count", len(rows)))
        unit = (
            ("launch" if count == 1 else "launches")
            if compute
            else ("kernel" if count == 1 else "kernels")
        )
        lines = [f"{title}  ·  {count} {unit}"]
    if rows and "events" not in timeline:
        lines.extend(("", *(_compute_table(rows) if compute else _systems_table(rows))))
    if page and not (data.get("kernels") or timeline.get("events")):
        lines.append("  No rows on this page.")
    if not page and diag:
        if action := diag.get("recommendation"):
            lines.extend(("", f"→ {action['title']}", *textwrap.wrap(action["change"], 76)))
        else:
            lines.extend(("", *_nsight_summary(diag)))
    return lines


def _experiment_rows(data: Result) -> list[str]:
    lines: list[str] = []
    for step in data.get("opportunities", data.get("pipeline", [])):
        lines.extend([f"→ {step['title']}", step["evidence"], step["change"], step["verify"]])
        if model := step.get("scenario"):
            lines.append(f"  What if {model['target']} fell by {model['reduction_pct']:g}%?")
            lines.append(
                f"  {_duration(model['saved_us'])} less in this window with other work fixed."
            )
    return lines


def _analysis_rows(data: Result) -> list[str]:
    lines = _experiment_rows(data)
    for gap in data.get("gaps", []):
        lines.append(f"  {_duration(gap['duration_us'])} gap at {_duration(gap['start_us'])}")
        if api := gap.get("api"):
            lines.append(f"    {api['name']} · {_duration(api['gpu_delay_us'])} from entry to GPU")
            if stage := api.get("nvtx"):
                lines.append(f"    Range  {stage}")
        else:
            lines.append("    No matched launch API")
        if sync := gap.get("sync"):
            lines.append(f"    {sync['name']} · {_duration(sync['overlap_us'])} overlap")
    if "pipeline" in data and not data["matched"]:
        lines.append("No recurring fusion or transfer patterns in this window.")
    if "gaps" in data:
        lines.append("  Overlap alone cannot establish the cause.")
    if stats := data.get("breakdown"):
        lines.extend(
            f"  {r['category']} · {r['time_pct']:.1f}% of kernel time" for r in stats["categories"]
        )
        for seq in data["patterns"]:
            labels = " → ".join(nsight_label(name) for name in seq["kernels"])
            lines.append(f"  {seq['repeats']}{_TIMES}  {_short(labels, 62)}")
    return lines or ["  No matching rows."]


def _nsight(data: Result) -> list[str]:
    title = "Nsight Compute" if data["tool"] == "ncu" else "Nsight Systems"
    if "view" in data:
        lines = [title, *(line for row in _analysis_rows(data) for line in textwrap.wrap(row, 78))]
    elif "instructions" in data:
        lines = _instruction_table(data)
    elif comparison := data.get("comparison"):
        lines = [title, *_nsight_diff(comparison)]
    else:
        lines = _nsight_rows(data, title)
    if data.get("next_offset") is not None:
        lines.append(f"→ Next page  --offset {data['next_offset']}")
    return lines


def render_terminal(result: Result, *, color: bool = False) -> str:
    """Render a compact local report, allowing only our own terminal escapes."""
    lines = []
    if (
        "actions" in result
        or result.get("view") == "requests"
        or result.get("benchmark") == "cuda_graph"
        or result.get("kind") in ("optimization", "serving", "retrieval")
    ):
        lines = [
            part
            for row in result["summary"].splitlines()
            for part in textwrap.wrap(row, 78) or [""]
        ]
    elif result.get("tool") in ("ncu", "nsys"):
        lines = _nsight(result)
    elif "latency" in result:
        lines = _model(result)
    elif result.get("event") == "cycles:u" or result.get("source") == "profile_cpu":
        lines = _profile(result)
    elif "checks" in result:
        lines = _search(result)
    elif "verdict" in result:
        lines = _verify(result)
    if error := result.get("error"):
        lines.insert(0, f"! Error  {error}")
    if path := result.get("report"):
        lines.append(f"HTML report  {path}")
    for i, line in enumerate(lines):
        clean = "".join(c if c.isprintable() else " " for c in line)
        accent = {"!": "1;33", "▸": "1;36", "→": "1;32"}.get(clean[:1], "1" if i == 0 else "")
        lines[i] = f"\033[{accent}m{clean}\033[0m" if color and accent else clean
    return "\n".join(lines)
