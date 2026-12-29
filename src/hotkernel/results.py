"""File boundary for offline HotKernel measurements and Nsight exports."""

from __future__ import annotations

import csv
import json
import math
import sys
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hotkernel.profiling.capture import exported_profile, source_counters
from hotkernel.profiling.geometry import valid_geometry
from hotkernel.profiling.labels import nsight_label
from hotkernel.profiling.reports import top_kernels
from hotkernel.profiling.timeline import read_timeline

Result = dict[str, Any]
INPUT_ERRORS = (
    OSError,
    ValueError,
    TypeError,
    ArithmeticError,
    LookupError,
    AttributeError,
    RecursionError,
    csv.Error,
)
_NATIVE = {".nsys-rep", ".ncu-rep", ".ncu-repz"}
_SQLITE = {".sqlite", ".sqlite3"}
_PERCENT = 100
COUNTERS = (
    "dram_throughput_pct",
    "sm_throughput_pct",
    "memory_throughput_pct",
    "tensor_pipe_pct",
    "achieved_occupancy_pct",
    "theoretical_occupancy_pct",
    "dram_bytes",
)


@dataclass(frozen=True)
class Window:
    """A shared device and time selection relative to its first recorded event."""

    device: int = 0
    start_us: float | None = None
    end_us: float | None = None


FULL_WINDOW = Window()


def read_json(path: Path) -> Result:
    """Read a single JSON object, without resolving any paths stored inside."""
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        msg = "Expected a JSON object."
        raise TypeError(msg)
    return data


def load_result(
    file: str,
    *,
    window: Window = FULL_WINDOW,
    include_source: bool = False,
    event_limit: int = 2000,
    event_offset: int = 0,
) -> Result:
    """Load a raw result. Only an explicit native capture can invoke the local profiler."""
    path = Path(file).expanduser()
    native = path.suffix.lower() in _NATIVE
    with exported_profile(path) if native else nullcontext(path) as export:
        suffix = export.suffix.lower()
        if suffix in _SQLITE:
            data = read_timeline(
                str(export),
                device=window.device,
                start_us=window.start_us,
                end_us=window.end_us,
                limit=event_limit,
                offset=event_offset,
            )
            if "memory_transfers" in data:
                data["memory_transfers"].pop("sqlite_file", None)
        elif window != FULL_WINDOW:
            msg = "Device and time selection require Systems SQLite or .nsys-rep."
            raise ValueError(msg)
        elif suffix == ".csv":
            data = top_kernels(str(export), sys.maxsize, tool="auto")
        else:
            data = read_json(export)
            if data.get("tool") not in ("nsys", "ncu"):
                return data
    if data.get("error"):
        raise ValueError(str(data["error"]))
    if include_source and native and data.get("tool") == "ncu":
        data["hot_instructions"] = source_counters(path)
    data["source"] = file
    return data


def nonnegative(value: object) -> bool:
    """Accept only finite, nonnegative JSON numbers."""
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
    )


def _validate(row: Result, tool: str) -> None:
    if not isinstance(row, dict) or not isinstance(row.get("name"), str):
        msg = "Expected a kernel name on each row."
        raise TypeError(msg)
    if tool == "nsys":
        if not all(nonnegative(row.get(k)) for k in ("calls", "time_pct", "total_ns")):
            msg = "Missing kernel time, share or count in Systems summary."
            raise ValueError(msg)
        if not valid_geometry(row):
            msg = "Invalid kernel launch geometry in Systems summary."
            raise ValueError(msg)
    else:
        metrics = row.get("metrics", {})
        if not isinstance(metrics, dict) or any(
            k in metrics and not nonnegative(metrics[k]) for k in COUNTERS
        ):
            msg = "Invalid Compute counter."
            raise ValueError(msg)
        if row.get("duration_us") is not None and not nonnegative(row["duration_us"]):
            msg = "Invalid launch duration."
            raise ValueError(msg)


def instruction_groups(groups: object) -> list[Result]:
    """Validate source evidence before presenting it in reports or MCP pages."""
    if not isinstance(groups, list):
        msg = "Expected a list of sampled kernels."
        raise TypeError(msg)
    prepared = []
    for group in groups:
        if (
            not isinstance(group, dict)
            or not isinstance(group.get("kernel"), str)
            or not isinstance(group.get("instructions"), list)
            or not nonnegative(group.get("stall_samples"))
        ):
            msg = "Expected a kernel and its sampled instructions."
            raise TypeError(msg)
        for inst in group["instructions"]:
            if (
                not isinstance(inst, dict)
                or not isinstance(inst.get("sass"), str)
                or not nonnegative(inst.get("stall_samples"))
                or not nonnegative(inst.get("share_pct"))
                or inst["share_pct"] > _PERCENT
            ):
                msg = "Invalid instruction sample."
                raise ValueError(msg)
        prepared.append({**group, "label": nsight_label(group.get("name") or group["kernel"])})
    return prepared


def _label_rows(rows: list[Result], tool: str) -> list[Result]:
    labelled: list[Result] = []
    for row in rows:
        _validate(row, tool)
        labelled.append({**row, "label": nsight_label(row["name"])})
    field = "duration_us" if tool == "ncu" else "total_ns"
    return sorted(labelled, key=lambda r: (r.get(field) is None, -(r.get(field) or 0)))


def normalize(data: Result, source: str) -> Result:
    """Accept both HotKernel capture responses and saved top_kernels results."""
    if "offset" in data or "diagnosis" in data:
        msg = "This is an inspection result. Use the original profile for charts or queries."
        raise ValueError(msg)
    if data.get("error") or data.get("parse_error"):
        raise ValueError(str(data.get("error") or data["parse_error"]))
    tool = data.get("tool")
    if tool not in ("ncu", "nsys"):
        msg = "Expected a saved Nsight Compute or Systems profile."
        raise ValueError(msg)
    # An NVTX range excludes startup; whole-capture copy counts do not belong to that range.
    body = (data.get("timed") or data) if tool == "nsys" else data
    rows = body.get("kernels", body.get("top"))
    timeline = body.get("timeline")
    if not isinstance(rows, list) or (not rows and not (tool == "nsys" and timeline)):
        msg = "No kernel rows or CUDA events. Supply a profile, not a summary or an empty trace."
        raise ValueError(msg)
    labelled = _label_rows(rows, tool)
    keys = (
        "timeline",
        "device",
        "memory_transfers",
        "range",
        "n_launches",
        "n_kernels_total",
        "total_gpu_time_ns",
        "metrics_absent",
    )
    result = {k: body[k] for k in keys if k in body}
    if tool == "ncu" and "hot_instructions" in body:
        result["hot_instructions"] = instruction_groups(body["hot_instructions"])
    for key in ("n_launches", "n_kernels_total"):
        if key in body and (type(body[key]) is not int or body[key] < len(rows)):
            msg = "Invalid total number of recorded rows."
            raise ValueError(msg)
    if timeline is not None:
        if tool != "nsys" or not nonnegative(body.get("device")):
            msg = "Expected a Systems device number for the timeline."
            raise ValueError(msg)
        _validate_timeline(timeline)
    return {**result, "tool": tool, "source": source, "kernels": labelled}


def _validate_timeline(t: Result) -> None:
    fields = ("start_us", "end_us", "busy_us", "idle_us", "overlap_us", "event_count")
    if not all(nonnegative(t.get(k)) for k in fields) or t["end_us"] <= t["start_us"]:
        msg = "Invalid timeline bounds or totals."
        raise ValueError(msg)
    if not isinstance(t.get("events"), list) or not all(
        nonnegative(e.get("start_us"))
        and nonnegative(e.get("end_us"))
        and t["start_us"] <= e["start_us"] < e["end_us"] <= t["end_us"]
        and e.get("kind") in ("kernel", "copy", "memset")
        for e in t["events"]
    ):
        msg = "Invalid timeline events."
        raise ValueError(msg)
