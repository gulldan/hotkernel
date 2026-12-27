"""Generate a self-contained CPU report with no server or external resources."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any


def write_report(runs: list[dict[str, Any]], output: Path) -> None:
    """Embed data as inert JSON. Never embed user-provided HTML."""
    assets = Path(__file__).parent
    template = (assets / "report.html").read_text(encoding="utf-8")
    for token, filename in (("STYLE", "report.css"), ("SCRIPT", "report.js")):
        template = template.replace(
            f"__HOTKERNEL_{token}__", (assets / filename).read_text(encoding="utf-8")
        )
    payload = json.dumps(runs, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    with TemporaryDirectory(dir=output.parent) as tmp:
        temp = Path(tmp) / "report.html"
        temp.write_text(template.replace("__HOTKERNEL_DATA__", payload), encoding="utf-8")
        temp.replace(output)


def report_cpu(results: list[str], output: str) -> dict[str, Any]:
    """Render one or several search.json files as a portable interactive HTML report."""
    try:
        path = Path(output).resolve()
        if path.suffix.lower() != ".html" or path.exists():
            return {"error": "choose an unused .html output path"}
        runs = [json.loads(Path(f).read_text(encoding="utf-8")) for f in results]
        if not runs or not all(
            isinstance(d, dict)
            and d.get("schema") == 1
            and isinstance(d.get("plan"), dict)
            and isinstance(d["plan"].get("name"), str)
            and isinstance(d.get("trials"), list)
            and isinstance(d.get("checks"), list)
            and all(isinstance(t, dict) for t in (*d["trials"], *d["checks"]))
            for d in runs
        ):
            return {"error": "expected one or more hotkernel search.json files"}
        path.parent.mkdir(parents=True, exist_ok=True)
        write_report(runs, path)
    except (ValueError, OSError) as exc:
        return {"error": str(exc)}
    return {"report": str(path), "workloads": len(runs)}
