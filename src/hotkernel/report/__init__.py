"""Offline reports for measured CPU commands and CUDA models."""

from __future__ import annotations

import base64
import csv
import json
import math
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from hotkernel.profiling import insights
from hotkernel.report.labels import kernel_label

Result = dict[str, Any]
_ASSETS = Path(__file__).parent


def _rows(value: object) -> bool:
    return isinstance(value, list) and all(isinstance(row, dict) for row in value)


def _number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
    )


def _model(data: Result) -> bool:
    latency, profile = data.get("latency"), data.get("profile")
    return (
        isinstance(data.get("device"), dict)
        and isinstance(latency, dict)
        and all(_number(latency.get(k)) for k in ("p50_ms", "p95_ms", "n"))
        and isinstance(latency.get("samples_ms", []), list)
        and all(_number(v) for v in latency.get("samples_ms", []))
        and isinstance(profile, dict)
        and _rows(profile.get("kernels"))
        and all(_rows(profile.get(k, [])) for k in ("ops", "cpu_ops", "stages"))
    )


def _kind(data: Result) -> str:
    if data.get("tool") in ("nsys", "ncu"):
        return "nsight"
    if (
        data.get("schema") == 1
        and isinstance(data.get("plan"), dict)
        and isinstance(data["plan"].get("name"), str)
        and _rows(data.get("trials"))
        and _rows(data.get("checks"))
    ):
        return "search"
    if _model(data):
        return "model"
    if data.get("event") == "cycles:u" and (_rows(data.get("hotspots")) or data.get("error")):
        return "profile"
    if (
        "pairs_requested" in data
        and isinstance(data.get("cpu"), dict)
        and ("verdict" in data or "error" in data)
    ):
        return "verify"
    msg = "Expected a CPU search.json, cpu-profile, cpu-verify or analyze JSON result."
    raise ValueError(msg)


@cache
def _font_css() -> str:
    """Keep font data and redistribution notices inside the offline document."""
    faces = []
    for name, weight in (("inter", "100 900"), ("plex-mono", "500")):
        directory = _ASSETS / "fonts"
        license_text = (directory / f"{name}-LICENSE.txt").read_text(encoding="utf-8")
        data = base64.b64encode((directory / f"{name}.woff2").read_bytes()).decode("ascii")
        faces.append(
            f"/* {license_text} */\n"
            f"@font-face{{font-family:{name};font-style:normal;font-weight:{weight};"
            f"src:url(data:font/woff2;base64,{data}) format('woff2')}}"
        )
    return "\n".join(faces)


def _page(runs: list[Result], kinds: list[str]) -> str:
    styles = [_ASSETS / "report.css"]
    scripts = [_ASSETS / "format.js"]
    if "nsight" in kinds:
        scripts.append(_ASSETS / "nsight.js")
        styles.append(_ASSETS / "nsight.css")
    if "search" in kinds:
        scripts.append(_ASSETS.parent / "cpu/report.js")
        styles.append(_ASSETS.parent / "cpu/report.css")
    if "model" in kinds:
        scripts.append(_ASSETS.parent / "models/report.js")
        styles.append(_ASSETS.parent / "models/report.css")
    if {"profile", "verify"}.intersection(kinds):
        scripts.append(_ASSETS.parent / "cpu/comparison.js")
        styles.append(_ASSETS.parent / "cpu/comparison.css")
    scripts.append(_ASSETS / "tabs.js")
    template = (_ASSETS / "report.html").read_text(encoding="utf-8")
    template = template.replace("__HOTKERNEL_FONTS__", _font_css())
    for token, paths in (("STYLE", styles), ("SCRIPT", scripts)):
        content = "\n".join(path.read_text(encoding="utf-8") for path in paths)
        template = template.replace(f"__HOTKERNEL_{token}__", content)
    template = template.replace("__HOTKERNEL_KINDS__", json.dumps(kinds))
    if "model" in kinds:
        labels = [
            [kernel_label(str(row.get("name"))) for row in run["profile"]["kernels"]]
            if kind == "model"
            else []
            for run, kind in zip(runs, kinds, strict=True)
        ]
        template = template.replace("__HOTKERNEL_LABELS__", json.dumps(labels))
    payload = json.dumps(runs, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    return template.replace("__HOTKERNEL_DATA__", payload)


def write_report(runs: list[Result], output: Path) -> None:
    """Atomically refresh a search checkpoint owned by the active run."""
    with TemporaryDirectory(dir=output.parent) as tmp:
        temp = Path(tmp) / "report.html"
        temp.write_text(_page(runs, ["search"] * len(runs)), encoding="utf-8")
        temp.replace(output)


def check_output(output: str) -> str | None:
    """Catch invalid destinations before starting a potentially expensive measurement."""
    path = Path(output)
    try:
        if path.suffix.lower() == ".html" and not path.exists() and not path.is_symlink():
            return None
    except (ValueError, OSError) as exc:
        return str(exc)
    return "choose an unused .html output path"


def _nsight_views(runs: list[Result], kinds: list[str]) -> list[Result]:
    views = []
    first: dict[tuple[str, str], Result] = {}
    for data, kind in zip(runs, kinds, strict=True):
        if kind != "nsight":
            views.append(data)
            continue
        capture = insights.normalize(data, data.get("source") or data.get("report") or "Profile")
        capture["brief"] = insights.brief(capture)
        key = capture["tool"], str(capture.get("range", ""))
        if key in first:
            capture["comparison"] = insights.compare_profiles(first[key], capture)
        else:
            first[key] = capture
        views.append(capture)
    return views


def render_report(runs: list[Result], output: str, *, searches_only: bool = False) -> Result:
    """Render a fresh report without overwriting existing files or executing saved commands."""
    try:
        path = Path(output).absolute()
        if (error := check_output(output)) is not None:
            return {"error": error}
        if not runs or not all(isinstance(run, dict) for run in runs):
            return {"error": "expected one or more hotkernel results"}
        kinds = [_kind(run) for run in runs]
        if searches_only and set(kinds) != {"search"}:
            return {"error": "expected one or more hotkernel search.json files"}
        html = _page(_nsight_views(runs, kinds), kinds)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as file:
            file.write(html)
    except (
        TypeError,
        ValueError,
        ArithmeticError,
        OSError,
        RecursionError,
        LookupError,
        AttributeError,
    ) as exc:
        return {"error": str(exc)}
    return {"report": str(path), "workloads": len(runs)}


def from_files(results: list[str], output: str, *, searches_only: bool = False) -> Result:
    """Load all inputs before creating the output file."""
    try:
        runs = [
            json.loads(Path(f).read_text(encoding="utf-8"))
            if searches_only
            else insights.load_result(f)
            for f in results
        ]
    except (
        TypeError,
        ValueError,
        ArithmeticError,
        OSError,
        RecursionError,
        LookupError,
        AttributeError,
        csv.Error,
    ) as exc:
        return {"error": str(exc)}
    return render_report(runs, output, searches_only=searches_only)


def report_results(results: list[str], output: str) -> Result:
    """Turn saved results into an offline interactive HTML report without running workloads.

    Supply CPU or model JSON, profile/top_kernels JSON, Nsight CSV or SQLite exports,
    or native reports via local nsys/ncu, in tab order. Compare like captures against
    the first of their kind. Use an unused .html path. Give the user the local path.
    The file embeds the supplied measurements and may include paths and commands.
    """
    return from_files(results, output)
