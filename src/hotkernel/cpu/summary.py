"""Summarize CPU evidence without executing commands from a saved run."""

from __future__ import annotations

import math
import statistics
from typing import Any

from hotkernel.cpu.profile import diagnose_profile
from hotkernel.diagnosis import diagnosis_lines

Result = dict[str, Any]


def _leading_stage(metrics: Result) -> Result | None:
    stages = {
        k: v
        for k, v in metrics.items()
        if k.endswith("_ms") and type(v) in (int, float) and math.isfinite(v) and v > 0
    }
    if not stages:
        return None
    name, ms = max(stages.items(), key=lambda item: item[1])
    return {"name": name, "ms": ms, "stage_pct": round(100 * ms / sum(stages.values()), 2)}


def _focus(data: Result, side: str) -> Result:
    diag = data["diagnostics"].get(side, {})
    result: Result = {}
    if (stage := _leading_stage(diag.get("stages", {}))) is not None:
        if label := data["plan"].get("stage_labels", {}).get(stage["name"]):
            stage["label"] = label
        result["stage"] = stage
    perf = diag.get("perf", {})
    if perf.get("hotspots"):
        result["hotspot"] = perf["hotspots"][0]
        result["samples"] = perf["samples"]
    return result


def _findings(focus: Result) -> list[str]:
    lines = []
    for side, row in focus.items():
        if stage := row.get("stage"):
            lines.append(
                f"{side}  {stage['name']}  {stage['ms']:g} ms "
                f"({stage['stage_pct']:g}% of reported stage time)"
            )
        if spot := row.get("hotspot"):
            lines.append(
                f"{side}  {spot['symbol']} in {spot['dso']}  "
                f"{spot['cycles_pct']:g}% of sampled user-space cycles ({row['samples']} samples)"
            )
    return lines


def _search_diagnosis(data: Result) -> Result:
    status = data["status"]
    if status not in {"confirmed", "unconfirmed"}:
        last = data.get("audit") or (data["checks"] or [{}])[-1]
        reason = data.get("error") or last.get("reason") or last.get("error")
        running = status == "running"
        return {
            "kind": "unknown",
            "headline": f"Search in progress ({data['phase']})."
            if running
            else "No usable comparison.",
            "scope": "CPU search",
            "limitations": [reason] if reason else [],
            "next_tool": "explain_result" if running else "verify_cpu",
            "next_step": "Read the snapshot again after completion."
            if running
            else "Keep the baseline. Check output stability and the baseline against itself.",
        }

    focus = {side: _focus(data, side) for side in ("baseline", "candidate")}
    notes = [
        f"{side} {source}  {diag['error']}"
        for side, sources in data["diagnostics"].items()
        for source, diag in sources.items()
        if isinstance(diag, dict) and diag.get("error")
    ]
    side = "candidate" if status == "confirmed" else "baseline"
    chosen = focus[side]
    evidence = _findings(focus)
    if stage := chosen.get("stage"):
        kind = "cpu_stage"
        headline = f"Largest reported stage in {side}  {stage['name']} ({stage['stage_pct']:g}%)."
        step = f"Break down {stage['name']} and verify one change on fresh representative inputs."
        tool = "verify_cpu"
    elif chosen.get("hotspot"):
        lead = diagnose_profile(data["diagnostics"][side]["perf"])
        notes.extend(
            note
            for note in lead["limitations"]
            if note != data["diagnostics"][side]["perf"].get("error")
        )
        kind, headline = lead["kind"], f"{side}  {lead['headline']}"
        tool, step = lead["next_tool"], lead["next_step"]
    else:
        kind, headline = "unknown", f"No hotspot measured for the {side}."
        tool, step = "profile_cpu", "Sample the command with perf or collect nonoverlapping stages."
    if status == "unconfirmed":
        notes.insert(0, "Keep the baseline. The holdout or audit did not confirm the gain.")
    return {
        "kind": kind,
        "headline": headline,
        "scope": "Separate runs. Neither stage sums nor cycle shares measure whole-command time.",
        "focus": focus,
        "evidence": evidence,
        "limitations": notes,
        "next_step": step,
        "next_tool": tool,
    }


def summarize_search(data: Result) -> Result:
    """Keep the confirmation intervals and the remaining hotspot in a short response."""
    result = {
        key: data[key]
        for key in ("status", "phase", "selected", "speedup", "elapsed_s", "error")
        if key in data
    }
    result.update(
        tested=len(data["trials"]),
        baseline=data["baseline"],
        checks=[
            {
                k: row[k]
                for k in ("verdict", "speedup", "speedup_ci95", "reason", "error")
                if k in row
            }
            for row in data["checks"]
        ],
        diagnosis=_search_diagnosis(data),
    )
    if data.get("speedup") and all(
        "median_ms" in row.get(side, {})
        for row in data["checks"]
        for side in ("baseline", "candidate")
    ):
        result["holdout_median_ms"] = {
            side: statistics.median(row[side]["median_ms"] for row in data["checks"])
            for side in ("baseline", "candidate")
        }
    if "audit" in data:
        result["audit"] = {
            k: data["audit"][k] for k in ("verdict", "speedup", "reason") if k in data["audit"]
        }
    return result


def _ratio(row: Result) -> str:
    if not row.get("speedup"):
        return str(row.get("reason") or row.get("error") or row.get("verdict", "unavailable"))
    value = f"{row['speedup']:.3f}x"
    if interval := row.get("speedup_ci95"):
        value += f" (95% interval {interval[0]:.3f} to {interval[1]:.3f})"
    return value


def render_search_summary(result: Result) -> str:
    """Describe the decision before presenting separate diagnostic measurements."""
    if "diagnosis" not in result:
        return str(result["error"])
    lines = [f"CPU search  {result['status']}  {result['tested']} tested"]
    if "selected" in result:
        base, selected = (
            ", ".join(f"{k}={v}" for k, v in row.items())
            for row in (result["baseline"], result["selected"])
        )
        lines.append(f"Baseline {base}  finalist {selected}")
    if times := result.get("holdout_median_ms"):
        lines.append(
            f"Holdout medians  {times['baseline']:.4g} ms baseline  "
            f"{times['candidate']:.4g} ms finalist"
        )
    if result.get("speedup"):
        lines.append(f"Whole command  {_ratio(result)} median paired ratio across holdout series")
    lines.extend(
        f"  Holdout {i}  {check.get('verdict', 'error')}  {_ratio(check)}"
        for i, check in enumerate(result["checks"], 1)
    )
    if audit := result.get("audit"):
        lines.append(f"Audit  {audit['verdict']}  {_ratio(audit)} (two pairs, descriptive only)")
    lines.extend(diagnosis_lines(result["diagnosis"]))
    if "report" in result:
        lines.extend((f"Report  {result['report']}", f"Data  {result['results']}"))
    return "\n".join(lines)


def render_verify_summary(result: Result) -> str:
    """Report whole-process ratios only for matching outputs."""
    if "error" in result:
        return str(result["error"])
    if not result.get("speedup"):
        return f"{result['verdict']}  {result['reason']}\nKeep the baseline and check the output."
    return "\n".join(
        [
            f"Whole command  {result['verdict']}  {_ratio(result)}",
            (
                f"Median  {result['baseline']['median_ms']:g} ms baseline  "
                f"{result['candidate']['median_ms']:g} ms candidate"
            ),
            (
                f"{result['pairs_requested']} pairs on CPU {result['cpu']['core']}  "
                f"Output matched ({result['output']['bytes']} bytes per run)."
            ),
            "Repeat twice on representative inputs before keeping the change."
            if result["verdict"] == "faster"
            else "Keep the baseline.",
        ]
    )
