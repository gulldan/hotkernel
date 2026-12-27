"""Shared text form of the evidence and next measurement returned to MCP clients."""

from __future__ import annotations

from typing import Any


def diagnosis_lines(diagnosis: dict[str, Any]) -> list[str]:
    """Keep the scope and uncertainty alongside the finding in text reports."""
    tool = diagnosis.get("next_tool")
    action = f"Next ({tool})" if tool else "Next"
    return [
        diagnosis["headline"],
        diagnosis["scope"],
        *diagnosis.get("evidence", []),
        *(f"Limit  {note}" for note in diagnosis["limitations"]),
        f"{action}  {diagnosis['next_step']}",
    ]
