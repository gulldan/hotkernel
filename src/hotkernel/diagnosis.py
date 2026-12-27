"""Shared text form of the evidence and next measurement returned to MCP clients."""

from __future__ import annotations

from typing import Any


def location_text(item: dict[str, Any]) -> str:
    """Point to a unique annotation in the original workload, when recorded."""
    loc = item.get("location")
    if isinstance(loc, dict) and loc.get("file") and type(loc.get("line")) is int:
        return f"  ·  {loc['file']}:{loc['line']}"
    return ""


def trial_evidence(name: str, trial: dict[str, Any]) -> list[str]:
    """Summarize a trial without attributing its gain to one measured event."""
    lines = []
    if times := trial.get("mean_ms"):
        lines.append(f"{name} mean latency  {times['before']:.4g} → {times['after']:.4g} ms")
    if n := trial.get("pairs"):
        lines.append(f"{name} shorter in {trial['faster_pairs']} of {n} pairs.")
    if limits := trial.get("median_saved_ci95_ms"):
        lines.append(
            f"Median time saved  {trial['median_saved_ms']:.3g} ms"
            f" · 95% interval {limits[0]:.3g} to {limits[1]:.3g} ms"
        )
    for transfer in trial["copies"]:
        a, b = transfer["before"], transfer["after"]
        copies = ""
        if a["copies_per_call"] != b["copies_per_call"]:
            copies = f" · copies {a['copies_per_call']:.3g} → {b['copies_per_call']:.3g}"
        lines.append(
            f"{transfer['direction']} per call  {a['us_per_call']:,.2f} → "
            f"{b['us_per_call']:,.2f} µs{copies}"
        )
    if not trial["copies"] and (events := trial.get("cuda_events_per_call")):
        lines.append(f"CUDA events per call  {events['before']:g} → {events['after']:g}")
    return lines


def trial_lines(trials: dict[str, Any]) -> list[str]:
    """Describe paired model timings separately from instrumented copy events."""
    lines = []
    for key, trial in trials.items():
        name = "Candidate" if key == "candidate" else "torch.compile"
        lines.extend(trial_evidence(name, trial))
        lines.append(f"{name}  {trial['next_check']}")
    return lines


def model_experiments(diagnosis: dict[str, Any]) -> list[dict[str, Any]]:
    """Show the GPU experiment alongside measured CPU stages and transfers."""
    ideas = list(diagnosis.get("pipeline", []))
    if advice := diagnosis.get("architecture", {}).get("advice"):
        ideas.insert(1, advice)
    return ideas


def diagnosis_lines(diagnosis: dict[str, Any]) -> list[str]:
    """Keep the scope and uncertainty alongside the finding in text reports."""
    tool = diagnosis.get("next_tool")
    action = f"Next ({tool})" if tool else "Next"
    experiment = diagnosis.get("recommendation")
    test = (
        [
            experiment["evidence"],
            f"Try  {experiment['title']}{location_text(experiment)} · {experiment['change']}",
            f"Verify  {experiment['verify']}",
        ]
        if experiment
        else []
    )
    trials = diagnosis.get("trials", {})
    ideas = [
        f"Baseline  {item['evidence']}{location_text(item)}"
        if trials
        else (
            f"Pipeline  {item['title']}{location_text(item)} · {item['evidence']} {item['change']}"
        )
        for item in diagnosis.get("pipeline", [])
        if not experiment or item["evidence"] != experiment["evidence"]
    ]
    return [
        diagnosis["headline"],
        diagnosis["scope"],
        *diagnosis.get("evidence", []),
        *test,
        *trial_lines(trials),
        *ideas[:2],
        *(f"Limit  {note}" for note in diagnosis["limitations"]),
        *([] if experiment else [f"{action}  {diagnosis['next_step']}"]),
    ]
