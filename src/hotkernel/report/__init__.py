"""Offline reports for measured CPU commands and CUDA models."""

from __future__ import annotations

import base64
import json
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from hotkernel.diagnosis import model_experiments
from hotkernel.models.diagnosis import diagnose_model
from hotkernel.profiling import insights
from hotkernel.profiling.benchmark import summarize_graph
from hotkernel.profiling.labels import kernel_label
from hotkernel.report.optimization import validate_optimization
from hotkernel.report.retrieval import validate_retrieval
from hotkernel.report.serving import validate_serving
from hotkernel.results import (
    FULL_WINDOW,
    INPUT_ERRORS,
    Window,
    load_result,
    nonnegative,
    normalize,
    read_json,
)
from hotkernel.serving.advice import recommendations
from hotkernel.serving.summary import describe_serving
from hotkernel.suggestions import rank_optimizations

Result = dict[str, Any]
_ASSETS = Path(__file__).parent


def _rows(value: object) -> bool:
    return isinstance(value, list) and all(isinstance(row, dict) for row in value)


def _model(data: Result) -> bool:
    latency, profile = data.get("latency"), data.get("profile")
    return (
        isinstance(data.get("device"), dict)
        and isinstance(latency, dict)
        and all(nonnegative(latency.get(k)) for k in ("p50_ms", "p95_ms", "n"))
        and isinstance(latency.get("samples_ms", []), list)
        and all(nonnegative(v) for v in latency.get("samples_ms", []))
        and isinstance(profile, dict)
        and _rows(profile.get("kernels"))
        and all(_rows(profile.get(k, [])) for k in ("ops", "cpu_ops", "stages"))
    )


def _kind(data: Result) -> str:  # noqa: PLR0911 -- one branch per supported measurement
    if data.get("kind") == "retrieval":
        validate_retrieval(data)
        return "retrieval"
    if data.get("kind") == "serving":
        validate_serving(data)
        return "serving"
    if data.get("kind") == "optimization":
        validate_optimization(data)
        return "optimization"
    if data.get("benchmark") == "cuda_graph":
        return "benchmark"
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
    msg = "Expected a HotKernel CPU, model, optimization, serving, CUDA Graph or Nsight result."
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


def _model_view(run: Result) -> Result:
    diagnosis = diagnose_model(run)
    review = {k: diagnosis[k] for k in ("recommendation", "trials") if k in diagnosis}
    review["pipeline"] = model_experiments(diagnosis)
    source = {**run, "source": "analyze_model", "diagnosis": diagnosis}
    briefs = {
        key: rank_optimizations(source, key)["summary"]
        for key in ("baseline", "candidate", "compile")
        if key == "baseline" or key in review.get("trials", {})
    }
    profiles = {"baseline": run["profile"]}
    for key in review.get("trials", {}):
        profile = run[key]["profile"]
        if _rows(profile.get("kernels")):
            profiles[key] = profile
    labels = {
        key: [
            kernel_label(str(row.get("name") or row.get("short_name") or ""), compact=True)
            for row in profile["kernels"]
        ]
        for key, profile in profiles.items()
    }
    return {**review, "labels": labels, "briefs": briefs}


def _assets(kinds: list[str]) -> tuple[list[Path], list[Path]]:
    styles = [_ASSETS / "report.css"]
    scripts = [_ASSETS / "format.js"]
    if "serving" in kinds:
        scripts.extend((_ASSETS / "serving-findings.js", _ASSETS / "serving-passes.js"))
    for view in ("retrieval", "serving", "optimization", "benchmark"):
        if view in kinds:
            scripts.append(_ASSETS / f"{view}.js")
            styles.append(_ASSETS / f"{view}.css")
    if {"nsight", "model"}.intersection(kinds):
        scripts.append(_ASSETS / "pipeline.js")
        styles.append(_ASSETS / "pipeline.css")
    if "nsight" in kinds:
        scripts.append(_ASSETS / "experiments.js")
        styles.append(_ASSETS / "experiments.css")
        scripts.append(_ASSETS / "nsight.js")
        styles.append(_ASSETS / "nsight.css")
    if "search" in kinds:
        scripts.append(_ASSETS.parent / "cpu/report.js")
        styles.append(_ASSETS.parent / "cpu/report.css")
    if "model" in kinds:
        scripts.append(_ASSETS.parent / "models/report.js")
        styles.extend([_ASSETS.parent / "models/report.css", _ASSETS.parent / "models/trials.css"])
        scripts.append(_ASSETS.parent / "models/trials.js")
    if {"profile", "verify"}.intersection(kinds):
        scripts.append(_ASSETS.parent / "cpu/comparison.js")
        styles.append(_ASSETS.parent / "cpu/comparison.css")
    scripts.append(_ASSETS / "tabs.js")
    return styles, scripts


def _serving_tests(run: Result) -> list[list[Result] | None]:
    """Keep alternate configurations available offline without expanding MCP responses."""
    return [
        recommendations(run, trial)
        if trial["name"] != run["diagnosis"]["reviewed_configuration"]
        else None
        for trial in run.get("trials", [])
        if trial["status"] != "failed"
    ]


def _page(runs: list[Result], kinds: list[str]) -> str:
    styles, scripts = _assets(kinds)
    template = (_ASSETS / "report.html").read_text(encoding="utf-8")
    template = template.replace("__HOTKERNEL_FONTS__", _font_css())
    for token, paths in (("STYLE", styles), ("SCRIPT", scripts)):
        content = "\n".join(path.read_text(encoding="utf-8") for path in paths)
        template = template.replace(f"__HOTKERNEL_{token}__", content)
    template = template.replace("__HOTKERNEL_KINDS__", json.dumps(kinds))
    if "model" in kinds:
        models = [
            _model_view(run) if kind == "model" else None
            for run, kind in zip(runs, kinds, strict=True)
        ]
        metadata = json.dumps(models, allow_nan=False).replace("<", "\\u003c")
        template = template.replace("__HOTKERNEL_MODELS__", metadata)
    if "serving" in kinds:
        tests = [
            _serving_tests(run) if kind == "serving" else None
            for run, kind in zip(runs, kinds, strict=True)
        ]
        metadata = json.dumps(tests, allow_nan=False).replace("<", "\\u003c")
        template = template.replace("__HOTKERNEL_SERVING__", metadata, 1)
    payload = json.dumps(runs, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    return template.replace("__HOTKERNEL_DATA__", payload, 1)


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


def _report_views(runs: list[Result], kinds: list[str]) -> list[Result]:
    views = []
    first: dict[tuple[str, str, str], Result] = {}
    for data, kind in zip(runs, kinds, strict=True):
        if kind == "serving":
            views.append(describe_serving(data))
            continue
        if kind == "benchmark":
            views.append({**summarize_graph(data), "pairs": data["pairs"]})
            continue
        if kind != "nsight":
            views.append(data)
            continue
        capture = normalize(data, data.get("source") or data.get("report") or "Profile")
        capture["brief"] = insights.brief(capture)
        key = insights.comparison_key(capture)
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
        html = _page(_report_views(runs, kinds), kinds)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as file:
            file.write(html)
    except INPUT_ERRORS as exc:
        return {"error": str(exc)}
    return {"report": str(path), "workloads": len(runs)}


def from_files(
    results: list[str],
    output: str,
    *,
    searches_only: bool = False,
    window: Window = FULL_WINDOW,
    include_source: bool = False,
) -> Result:
    """Check the output before invoking an expensive native export."""
    if (error := check_output(output)) is not None:
        return {"error": error}
    try:
        runs = [
            read_json(Path(file))
            if searches_only
            else load_result(file, window=window, include_source=include_source)
            for file in results
        ]
    except INPUT_ERRORS as exc:
        return {"error": str(exc)}
    return render_report(runs, output, searches_only=searches_only)


def report_results(  # noqa: PLR0913 -- keyword arguments are exposed as individual MCP fields
    results: list[str],
    output: str,
    *,
    device: int = 0,
    start_us: float | None = None,
    end_us: float | None = None,
    include_source: bool = False,
) -> Result:
    """Turn saved results into an offline interactive HTML report without running workloads.

    Use CPU, model, optimize_model, serving, optimize_retrieval, CUDA Graph or profile JSON,
    Nsight CSV or SQLite exports,
    or native reports via local nsys/ncu, in tab order. Use device and time bounds
    only for Systems SQLite or .nsys-rep files. Times start at the device's first
    event. Set include_source=True to read sampled instructions in native Compute
    reports. Saved profile JSON already carries any collected samples.
    Compare similar captures against the first of their kind. Use an unused
    local .html path. The file may include paths, source snippets and commands.
    """
    return from_files(
        results, output, window=Window(device, start_us, end_us), include_source=include_source
    )
