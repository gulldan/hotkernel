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
_MAX_EXPERIMENTS = 5
_MICROSECONDS_PER_MS = 1000
_MIN_SCALAR_READS = 2
_MIN_DOWNLOADS = 3  # A single top-k result can have one values and one indices tensor.
_RESAMPLE = re.compile(r"_?upsample_(?:nearest(?:_exact)?|bilinear|bicubic)2d(?:_aa)?$")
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


def _operations(row: Row) -> list[str]:
    raw = row.get("operations")
    if not isinstance(raw, list):
        return []
    return [
        _label(op.removeprefix("aten::").partition(".")[0])
        for op in raw[:8]
        if isinstance(op, str) and op.strip()
    ]


def _input_experiment(operations: list[str]) -> tuple[str, str, str]:
    if any(_RESAMPLE.fullmatch(op) for op in operations):
        return (
            "Compare batched image resizing on GPU",
            "Test GPU interpolation at the same resolution. Larger uploads may offset the gain.",
            "Match the filter, pixel alignment and antialiasing. Check pixels and call latency.",
        )
    names = {op.removesuffix("_") for op in operations}
    if names & {"permute", "transpose", "movedim"} and "contiguous" in names:
        return (
            "Check the input layout",
            "If contiguous makes a copy, try producing the required layout in the input loader.",
            "Inspect strides and allocations, then compare outputs and end-to-end latency.",
        )
    if names & {"to", "_to_copy", "float"} and names & {"sub", "add"} and names & {"mul", "div"}:
        return (
            "Fuse the cast and normalization",
            (
                "If these operations normalize the input, upload compact values and combine "
                "conversion, offset and scaling in one GPU kernel."
            ),
            "Compare normalized tensors, final outputs and end-to-end latency.",
        )
    return _CPU_TESTS["preprocess"]


def _experiment(kind: str, operations: list[str]) -> tuple[str, str, str]:
    if kind == "preprocess":
        return _input_experiment(operations)
    selection = next((op for op in operations if op in {"argmax", "topk"}), None)
    if selection is not None:
        result = "indices" if selection == "argmax" else "selected values and indices"
        return (
            f"Run {selection} before download",
            f"If the scores come from the GPU, select there and copy only the {result}.",
            "Check ties and output order, then compare transfer volume and call latency.",
        )
    if "masked_select" in operations:
        return (
            "Filter results before download",
            "If the mask is available on the GPU, transfer only the selected values.",
            "Check empty masks, output order and latency including synchronization.",
        )
    return _CPU_TESTS[kind]


def _example(kind: str, operations: list[str]) -> str | None:
    """Provide a template only when the named ATen operations constrain the transform."""
    if kind == "postprocess":
        for op in operations:
            if op == "argmax":
                return "labels = scores.argmax(dim=axis)\nlabels = labels.cpu()"
            if op == "topk":
                return (
                    "values, ids = scores.topk(\n    k, dim=axis\n)\n"
                    "values = values.cpu()\nids = ids.cpu()"
                )
    names = [op.removesuffix("_") for op in operations]
    if (
        kind == "preprocess"
        and names[-3:] == ["to", "sub", "mul"]
        and set(names[:-3]) <= {"flatten", "reshape", "view"}
    ):
        return (
            "@torch.compile\n"
            "def normalize(x, offset, scale):\n"
            "    y = x.to(dtype) - offset\n"
            "    return y * scale\n\n"
            "batch = normalize(\n    raw.cuda(), offset, scale\n)"
        )
    return None


def _cpu_check(row: Row, calls: int) -> Row | None:
    name = row.get("name")
    if not isinstance(name, str) or row.get("device_time_us") != 0 or row.get("gpu_operations"):
        return None
    match = _PHASE.match(name.strip())
    if not match or not _positive(row.get("cpu_time_us")):
        return None
    kind = match[1].lower() + "process"
    operations = _operations(row)
    title, change, verify = _experiment(kind, operations)
    example = _example(kind, operations)
    stage = _label(name)
    average = row["cpu_time_us"] / calls
    return {
        "kind": kind,
        "title": title,
        "evidence": f"{stage} averaged {_duration(average)} on the CPU per model call.",
        "measurements": {"stage": name, "cpu_us_per_call": average},
        "change": change,
        "verify": verify,
        "operations": operations or [stage],
        **({"example": example} if example is not None else {}),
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
    operations = _operations(row)
    transform = ", ".join(operations[:3]) if operations else "the intermediate transform"
    return {
        "kind": "roundtrip",
        "title": "Keep intermediate results on the GPU",
        "evidence": f"{name} recorded {pairs} GPU → CPU → GPU copy {unit}. "
        f"Copies averaged {_duration(average)} per model call.",
        "measurements": {"stage": row["name"], "copy_us_per_call": average, "pairs": pairs},
        "change": f"If the downloaded data feeds the upload, test {transform} on the GPU.",
        "verify": "Match the outputs, confirm fewer copies and compare end-to-end latency.",
        "operations": ["GPU to CPU", *operations, "CPU to GPU"],
    }


def _download_check(row: Row, calls: int) -> Row | None:
    scalar = "reads" in row
    key = "reads" if scalar else "copies"
    count = row.get(key)
    minimum = _MIN_SCALAR_READS if scalar else _MIN_DOWNLOADS
    if (
        type(count) is not int
        or count < minimum * calls
        or not _positive(row.get("cpu_time_us"))
        or not _positive(row.get("dtoh_us"))
    ):
        return None
    cpu = row["cpu_time_us"] / calls
    transfers = row["dtoh_us"] / calls
    measurements = {
        key: count,
        f"{key}_per_call": count / calls,
        "cpu_us_per_call": cpu,
        "copy_us_per_call": transfers,
    }
    stage = row.get("name")
    if isinstance(stage, str) and stage.strip():
        measurements["stage"] = stage
    if scalar:
        return {
            "kind": "scalar_read",
            "title": "Batch scalar reads",
            "evidence": f"{count} item() calls triggered GPU downloads. "
            f"CPU time in item() averaged {_duration(cpu)} per model call.",
            "measurements": measurements,
            "operations": ["item", "GPU to CPU"],
            "example": "host = scalars.detach().cpu()\nvalues = host.tolist()",
            "change": "If these values can wait, read a vector of GPU scalars in one transfer.",
            "verify": "Check control flow, scalar values, stream waits and end-to-end latency.",
        }
    if not isinstance(stage, str) or not stage.strip():
        return None
    return {
        "kind": "postprocess",
        "title": "Batch output downloads",
        "evidence": f"{count} GPU downloads in {_label(stage)}. "
        f"Copy time averaged {_duration(transfers)} per model call.",
        "measurements": measurements,
        "operations": ["GPU to CPU"],
        "change": "If outputs are consumed together, pack them on the GPU and copy once.",
        "verify": "Preserve output order and include packing time when comparing latency.",
    }


def pipeline_checks(trace: Row) -> list[Row]:
    """Lead with distinct phases and keep separate transforms within a phase as follow-ups."""
    calls = trace.get("profiled_calls")
    if type(calls) is not int or calls <= 0:
        return []
    best: dict[tuple[str, str], tuple[float, Row]] = {}
    annotated: set[str] = set()
    for key, check in (
        ("cpu_stages", _cpu_check),
        ("stages", _cpu_check),
        ("roundtrips", _transfer_check),
        ("scalar_reads", _download_check),
        ("downloads", _download_check),
    ):
        rows = trace.get(key)
        if not isinstance(rows, list):
            continue
        for row in rows:
            if not isinstance(row, dict) or (item := check(row, calls)) is None:
                continue
            if key == "cpu_stages":
                annotated.add(row["name"])
            elif key == "stages" and row["name"] in annotated:
                continue
            action = item["kind"], item["title"]
            duration = row["cpu_time_us"]
            if action not in best or duration > best[action][0]:
                best[action] = duration, item
    return _rank(best)


def _rank(best: dict[tuple[str, str], tuple[float, Row]]) -> list[Row]:
    primary: dict[str, Row] = {}
    other = []
    for _, item in sorted(best.values(), key=lambda pair: -pair[0]):
        if item["kind"] not in primary:
            primary[item["kind"]] = item
        else:
            other.append(item)
    return [*primary.values(), *other][:_MAX_EXPERIMENTS]
