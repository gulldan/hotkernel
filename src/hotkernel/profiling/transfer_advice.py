"""Suggest one measurable transfer experiment per direction in a Systems window."""

from __future__ import annotations

import math
from typing import Any

from hotkernel.profiling.experiment import Experiment

Result = dict[str, Any]
UPLOADS = ("Host-to-Device", "HtoD")
DOWNLOADS = ("Device-to-Host", "DtoH")
_KIB = 1024
_MIB = 1024 * _KIB
SMALL_COPY_BYTES = 64 * _KIB
_MIN_COPIES = 2
_MIN_SMALL_COPIES = 16
_MS = 1000


def _amount(size: float) -> str:
    if size < _KIB:
        return f"{size:,.0f} B"
    return f"{size / _MIB:,.2f} MiB" if size >= _MIB else f"{size / _KIB:,.1f} KiB"


def _nonnegative(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and 0 <= value < math.inf


def _timing(data: Result, direction: str) -> Result:
    copies = data["memory_transfers"]
    timing = copies.get("timings", {}).get(direction, {})
    active, exposed = timing.get("active_us"), timing.get("exposed_us")
    # A window-wide total belongs to this direction only if there was no other kind of copy.
    if not timing and len(copies["copies"]) == 1:
        window = data.get("timeline", {})
        active = window.get("copy_us")
        exposed = window.get("patterns", {}).get("exposed_copy_us")
    if not (_nonnegative(active) and _nonnegative(exposed) and exposed <= active):
        return {}
    result = {"active_us": active, "exposed_us": exposed}
    exclusive = timing.get("exclusive_us")
    if _nonnegative(exclusive) and exclusive <= exposed:
        result["exclusive_us"] = exclusive
    for key in ("pageable_events", "pinned_events"):
        n = timing.get(key)
        if type(n) is int and n >= 0:
            result[key] = n
    return result


def _plan(metrics: Result, *, upload: bool) -> tuple[str, str, str]:
    route = "uploads" if upload else "downloads"
    if metrics["avg_bytes"] < SMALL_COPY_BYTES:
        return (
            f"Batch small {route}",
            "If the copies are ready together, pack them into one contiguous buffer per batch.",
            "Check output order, copy count and step time including packing.",
        )
    change = (
        "If CPU normalization expands inputs, upload raw bytes and normalize on the GPU."
        if upload
        else "If the CPU only needs argmax or filtered values, select them on the GPU first."
    )
    if metrics.get("pageable_events") == metrics["events"] and metrics.get("exposed_us"):
        change += " Then test a pinned host buffer. Wait for copy completion before reuse."
    return (
        "Check for expanded inputs" if upload else "Check which outputs are used",
        change,
        "Check the CPU stage and outputs. Compare bytes per step and full step time.",
    )


def _experiment(data: Result, row: Result) -> Experiment | None:
    direction, count, size = row.get("direction"), row.get("events"), row.get("bytes")
    if (
        direction not in (*UPLOADS, *DOWNLOADS)
        or type(count) is not int
        or type(size) is not int
        or size <= 0
        or count < _MIN_COPIES
        or (size < count * SMALL_COPY_BYTES and count < _MIN_SMALL_COPIES)
    ):
        return None
    metrics = _timing(data, direction)
    metrics.update(direction=direction, events=count, bytes=size, avg_bytes=size / count)
    duration = data.get("timeline", {}).get("duration_us")
    if _nonnegative(duration) and duration > 0:
        metrics["events_per_ms"] = count * _MS / duration
    upload = direction in UPLOADS
    endpoints = ("CPU", "GPU") if upload else ("GPU", "CPU")
    route = " → ".join(endpoints)
    facts = [
        f"{count:,} {route} copies",
        f"{_amount(size)} total",
        f"{_amount(size / count)} average",
    ]
    if (us := metrics.get("exposed_us")) is not None:
        elapsed = f"{us / _MS:,.2f} ms" if us >= _MS else f"{us:,.2f} µs"
        facts.append(f"{elapsed} outside kernels")
    if metrics.get("pageable_events") == count:
        facts.append("pageable host memory")
    title, change, verify = _plan(metrics, upload=upload)
    return Experiment(
        "preprocess" if upload else "postprocess",
        title,
        " · ".join(facts),
        change,
        "pipeline",
        verify,
        operations=endpoints,
        measurements=metrics,
    )


def transfer_experiments(data: Result) -> list[Experiment]:
    """Inspect complete copy groups without inferring host transformations from traffic."""
    rows = data.get("memory_transfers", {}).get("copies", [])
    tips = {tip.kind: tip for row in rows if (tip := _experiment(data, row))}
    return [tips[k] for k in ("preprocess", "postprocess") if k in tips]
