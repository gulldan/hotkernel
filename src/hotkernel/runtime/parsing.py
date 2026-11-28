"""Read numbers and JSON lines out of what tools and target scripts print."""

from __future__ import annotations

import json
from typing import Any


def last_json_line(text: str) -> dict[str, Any] | None:
    """Return the last line of text that parses as a JSON object, or None."""
    for raw in reversed(text.splitlines()):
        line = raw.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue
    return None


def num(s: str | None) -> float | None:
    """Parse a number from a CSV cell; blank, n/a, - and [N/A] cells are None."""
    if s is None:
        return None
    s = s.strip().replace(",", "")
    if s in ("", "n/a", "N/A", "-"):
        return None
    try:
        return float(s)
    except ValueError:
        return None
