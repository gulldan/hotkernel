"""Join anonymous client NVTX markers on the Nsight Systems device clock."""

from __future__ import annotations

import re
import sqlite3
from contextlib import closing
from itertools import accumulate
from pathlib import Path
from statistics import quantiles
from typing import Any

from hotkernel.profiling.timeline import _activities

Result = dict[str, Any]
Row = dict[str, float]
_MARKER = re.compile(r"hotkernel:request:(0|[1-9][0-9]*):(start|first|end)")
_MISSING = "No HotKernel request markers. Capture a serving pass with request tracing enabled."


def _markers(db: sqlite3.Connection, tables: set[str]) -> dict[int, dict[str, int]]:
    columns = {c[1] for c in db.execute("PRAGMA table_info(NVTX_EVENTS)")}
    if not columns:
        raise ValueError(_MISSING)
    registered = "textId" in columns and "StringIds" in tables
    if "start" not in columns or not (registered or "text" in columns):
        msg = "Expected NVTX start times and either text or registered strings."
        raise ValueError(msg)
    label = "e.text"
    join = ""
    if registered:
        join = "LEFT JOIN StringIds s ON s.id = e.textId"
        label = "coalesce(nullif(e.text, ''), s.value)" if "text" in columns else "s.value"
    cursor = db.execute(
        f"SELECT e.start, {label} FROM NVTX_EVENTS e {join} "  # noqa: S608 -- fixed SQL fragments
        f"WHERE {label} GLOB 'hotkernel:request:*'"
    )
    groups: dict[int, dict[str, int]] = {}
    for stamp, text in cursor:
        match = _MARKER.fullmatch(text)
        if not match or type(stamp) is not int:
            msg = "Invalid HotKernel request marker or timestamp."
            raise ValueError(msg)
        index, phase = match.groups()
        points = groups.setdefault(int(index), {})
        if phase in points:
            msg = "Duplicate request marker. Use a capture of one serving pass."
            raise ValueError(msg)
        points[phase] = stamp
    if not groups:
        raise ValueError(_MISSING)
    return groups


def _rows(groups: dict[int, dict[str, int]], origin: int) -> tuple[list[Row], int]:
    rows: list[Row] = []
    edges = []
    previous = None
    for i in range(len(groups)):
        marks = groups.get(i)
        if marks is None or marks.keys() != {"start", "first", "end"}:
            msg = "Incomplete request markers. Expect consecutive indices starting at zero."
            raise ValueError(msg)
        start, first, end = marks["start"], marks["first"], marks["end"]
        if not start <= first <= end or end == start or (previous is not None and start < previous):
            msg = "Request markers are out of order or have zero duration."
            raise ValueError(msg)
        previous = start
        edges.extend(((start, 1), (end, -1)))
        rows.append(
            {
                "trace_index": i,
                "start_us": (start - origin) / 1000,
                "first_us": (first - origin) / 1000,
                "end_us": (end - origin) / 1000,
                "ttft_us": (first - start) / 1000,
                "elapsed_us": (end - start) / 1000,
            }
        )
    # Ends precede starts at a shared timestamp, so touching intervals never overlap.
    return rows, max(accumulate(delta for _, delta in sorted(edges)))


def _p95(rows: list[Row], field: str) -> float:
    if len(rows) == 1:
        return rows[0][field]
    return quantiles([row[field] for row in rows], n=20, method="inclusive")[-1]


def request_page(file: str, device: int, offset: int, limit: int) -> Result:
    """Read one marked serving pass without opening a workload or invoking a profiler."""
    path = Path(file).expanduser()
    if path.suffix.lower() not in {".sqlite", ".sqlite3"} or not path.is_file():
        msg = "The requests view needs a local Nsight Systems SQLite export."
        raise ValueError(msg)
    if type(device) is not int or device < 0:
        msg = "Select a nonnegative integer GPU device."
        raise ValueError(msg)
    try:
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            db.execute("PRAGMA trusted_schema=OFF")
            db.execute("BEGIN")
            tables = {
                row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
            }
            groups = _markers(db, tables)
            activity = _activities(db, tables, device, layouts=False)
            origin = db.execute(
                f"SELECT min(start) FROM ({activity})",  # noqa: S608 -- same query as timeline
                {"device": device},
            ).fetchone()[0]
    except sqlite3.Error as exc:
        msg = "Cannot read NVTX markers and device events from the SQLite export."
        raise ValueError(msg) from exc
    if origin is None:
        msg = f"No recorded CUDA activity for device {device}."
        raise ValueError(msg)
    rows, peak = _rows(groups, origin)
    first, elapsed = _p95(rows, "ttft_us"), _p95(rows, "elapsed_us")
    stop = offset + limit
    page = rows[offset:stop]
    lines = [
        f"{len(rows):,} requests · peak {peak} active · GPU {device} timeline",
        f"First token p95 {first / 1000:,.3f} ms · Response p95 {elapsed / 1000:,.3f} ms",
        "Overlapping requests share GPU work. Timing alone cannot assign kernels to a request.",
    ]
    if page:
        lines.append("   Index     Start ms     TTFT ms    Total ms")
        lines.extend(
            f"{r['trace_index']:8} {r['start_us'] / 1000:12.3f} "
            f"{r['ttft_us'] / 1000:11.3f} {r['elapsed_us'] / 1000:11.3f}"
            for r in page
        )
    else:
        lines.append("No rows on this page.")
    if stop < len(rows):
        lines.append(f"Next page · offset {stop}")
    return {
        "tool": "nsys",
        "view": "requests",
        "source": file,
        "device": device,
        "request_stats": {"peak_active": peak, "ttft_p95_us": first, "elapsed_p95_us": elapsed},
        "matched": len(rows),
        "requests": page,
        "offset": offset,
        "limit": limit,
        "next_offset": stop if stop < len(rows) else None,
        "summary": "\n".join(lines),
    }
