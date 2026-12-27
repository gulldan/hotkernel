"""Locate literal profiler labels in the workload explicitly passed to analyze_model."""

from __future__ import annotations

import ast
from collections import defaultdict
from pathlib import Path
from typing import Any

_MAX_SCRIPT_BYTES = 2 * 1024 * 1024


def _label(expr: ast.expr) -> str | None:
    if not isinstance(expr, ast.Call) or not expr.args:
        return None
    func = expr.func
    if not (
        (isinstance(func, ast.Name) and func.id == "record_function")
        or (isinstance(func, ast.Attribute) and func.attr == "record_function")
    ):
        return None
    arg = expr.args[0]
    return arg.value if isinstance(arg, ast.Constant) and isinstance(arg.value, str) else None


def stage_locations(script: str, cwd: str | None) -> dict[str, dict[str, Any]]:
    """Index unique 'with record_function' declarations without saving source text."""
    path = Path(cwd or ".") / script
    try:
        if not path.is_file() or path.stat().st_size > _MAX_SCRIPT_BYTES:
            return {}
        tree = ast.parse(path.read_bytes(), filename=script)
    except (OSError, ValueError, SyntaxError, RecursionError):
        return {}
    lines: dict[str, list[int]] = defaultdict(list)
    for node in ast.walk(tree):
        if isinstance(node, ast.With):
            for item in node.items:
                if (name := _label(item.context_expr)) is not None:
                    lines[name].append(item.context_expr.lineno)
    return {
        name: {"file": script, "line": rows[0]} for name, rows in lines.items() if len(rows) == 1
    }


def attach_locations(trace: dict[str, Any], locations: dict[str, dict[str, Any]]) -> None:
    """Keep only labels seen in this profile, including labels on repeated transfers."""
    observed = {
        row["name"]
        for key in ("cpu_stages", "stages", "roundtrips", "downloads", "scalar_reads")
        for row in trace.get(key, [])
        if isinstance(row, dict) and "name" in row
    }
    if matches := {k: v for k, v in locations.items() if k in observed}:
        trace["stage_locations"] = matches
