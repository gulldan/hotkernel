"""Shared text form of the evidence and next measurement returned to MCP clients."""

from __future__ import annotations

from typing import Any


def diagnosis_lines(diagnosis: dict[str, Any]) -> list[str]:
    """Keep the scope and uncertainty alongside the finding in text reports."""
    tool = diagnosis.get("next_tool")
    action = f"Next ({tool})" if tool else "Next"
    experiment = diagnosis.get("recommendation")
    test = (
        [
            experiment["evidence"],
            f"Try  {experiment['title']} · {experiment['change']}",
            f"Verify  {experiment['verify']}",
        ]
        if experiment
        else []
    )
    ideas = [
        f"Pipeline  {item['title']} · {item['evidence']} {item['change']}"
        for item in diagnosis.get("pipeline", [])
        if item != experiment
    ]
    return [
        diagnosis["headline"],
        diagnosis["scope"],
        *diagnosis.get("evidence", []),
        *test,
        *ideas[:2],
        *(f"Limit  {note}" for note in diagnosis["limitations"]),
        *([] if experiment else [f"{action}  {diagnosis['next_step']}"]),
    ]
