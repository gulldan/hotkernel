"""Compact terminal views for live measurements and their local replays."""

from __future__ import annotations

import math
import re
from typing import Any

from hotkernel.report.labels import kernel_label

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


def _model(data: Result) -> list[str]:
    timing, diag = data["latency"], data["diagnosis"]
    lead = diag.get("hotspot")
    lines = []
    for key, label in (("candidate", "Modified model"), ("compile", "torch.compile")):
        if trial := data.get(key):
            verdict = trial.get("error") or _verdict(trial["comparison"])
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


def render_terminal(result: Result, *, color: bool = False) -> str:
    """Render a compact local report, allowing only our own terminal escapes."""
    lines = []
    if "latency" in result:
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
