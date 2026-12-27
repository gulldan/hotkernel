"""Experiments grounded in timed model annotations and linked transfers."""

from __future__ import annotations

import math
import re
from typing import Any

Row = dict[str, Any]
_PHASE = re.compile(
    r"(?:cpu[:/ ._-]+)?(pre|post)[ _-]?process(?:ing)?(?:$|[:/ ._-])", re.IGNORECASE
)
_LABEL_LIMIT = 48
_MICROSECONDS_PER_MS = 1000
_CPU_TESTS = {
    "preprocess": (
        "Test GPU preprocessing",
        "Upload compact inputs before converting or normalizing them on the GPU.",
        "Compare prepared inputs and end-to-end latency at the same batch size.",
    ),
    "postprocess": (
        "Reduce CPU postprocessing",
        "Try a batched transform or filter on the GPU before downloading results.",
        "Compare final outputs, transfer volume and end-to-end latency.",
    ),
}


def _positive(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and 0 < value < math.inf


def _label(name: str) -> str:
    return " ".join(name.split())[:_LABEL_LIMIT]


def _duration(us: float) -> str:
    value, unit = (us / 1000, "ms") if us >= _MICROSECONDS_PER_MS else (us, "µs")
    return f"{value:,.2f}".rstrip("0").rstrip(".") + " " + unit


def _experiment(kind: str, operations: list[str]) -> tuple[str, str, str]:
    if kind == "postprocess":
        selection = next((op for op in operations if op in {"argmax", "topk"}), None)
        if selection is not None:
            result = "indices" if selection == "argmax" else "selected values and indices"
            return (
                f"Run {selection} before download",
                f"Select on the GPU and copy only the {result} to the CPU.",
                "Check ties and output order, then compare transfer volume and call latency.",
            )
    else:
        names = {op.removesuffix("_") for op in operations}
        if (
            names & {"to", "_to_copy", "float"}
            and names & {"sub", "add"}
            and names & {"mul", "div"}
        ):
            return (
                "Fuse the cast and normalization",
                (
                    "If these operations normalize the input, upload compact values and combine "
                    "conversion, offset and scaling in one GPU kernel."
                ),
                "Compare normalized tensors, final outputs and end-to-end latency.",
            )
    return _CPU_TESTS[kind]


def _cpu_check(row: Row, calls: int) -> Row | None:
    name = row.get("name")
    if not isinstance(name, str) or row.get("device_time_us") != 0:
        return None
    match = _PHASE.match(name.strip())
    if not match or not _positive(row.get("cpu_time_us")):
        return None
    kind = match[1].lower() + "process"
    raw = row.get("operations")
    operations = (
        [_label(op.removeprefix("aten::")) for op in raw[:8] if isinstance(op, str) and op.strip()]
        if isinstance(raw, list)
        else []
    )
    title, change, verify = _experiment(kind, operations)
    stage = _label(name)
    average = row["cpu_time_us"] / calls
    return {
        "kind": kind,
        "title": title,
        "evidence": f"{stage} averaged {_duration(average)} on the CPU per model call.",
        "measurements": {"cpu_us_per_call": average},
        "change": change,
        "verify": verify,
        "operations": operations or [stage],
    }


def _transfer_check(row: Row, calls: int) -> Row | None:
    pairs = row.get("pairs")
    if (
        type(pairs) is not int
        or pairs <= 0
        or not isinstance(row.get("name"), str)
        or not all(_positive(row.get(field)) for field in ("cpu_time_us", "dtoh_us", "htod_us"))
    ):
        return None
    name = _label(row["name"])
    average = (row["dtoh_us"] + row["htod_us"]) / calls
    unit = "pair" if pairs == 1 else "pairs"
    return {
        "kind": "roundtrip",
        "title": "Keep intermediate results on the GPU",
        "evidence": f"{name} recorded {pairs} GPU → CPU → GPU copy {unit}. "
        f"Copies averaged {_duration(average)} per model call.",
        "measurements": {"copy_us_per_call": average, "pairs": pairs},
        "change": "If the downloaded data feeds the upload, try that transform on the GPU.",
        "verify": "Match the outputs, confirm fewer copies and compare end-to-end latency.",
        "operations": ["GPU to CPU", "CPU to GPU"],
    }


def pipeline_checks(trace: Row) -> list[Row]:
    """Rank one example per kind by inclusive host time, without summing nested regions."""
    calls = trace.get("profiled_calls")
    if type(calls) is not int or calls <= 0:
        return []
    best: dict[str, tuple[float, Row]] = {}
    for key, check in (
        ("cpu_stages", _cpu_check),
        ("stages", _cpu_check),
        ("roundtrips", _transfer_check),
    ):
        rows = trace.get(key)
        if not isinstance(rows, list):
            continue
        for row in rows:
            if not isinstance(row, dict) or (item := check(row, calls)) is None:
                continue
            kind = item["kind"]
            duration = row["cpu_time_us"]
            if kind not in best or duration > best[kind][0]:
                best[kind] = duration, item
    return [item for _, item in sorted(best.values(), key=lambda pair: -pair[0])]
