"""Read the recorded CUDA activity of one device from an Nsight Systems SQLite export."""

from __future__ import annotations

import math
import sqlite3
import statistics
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hotkernel.profiling.reports import short_kernel_name

Result = dict[str, Any]
_MAX_EVENTS = 100_000
_TABLES = {
    "CUPTI_ACTIVITY_KIND_KERNEL": "kernel",
    "CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL": "kernel",
    "CUPTI_ACTIVITY_KIND_MEMCPY": "copy",
    "CUPTI_ACTIVITY_KIND_MEMSET": "memset",
}
_OPTIONAL = (
    "streamId",
    "copyKind",
    "bytes",
    "demangledName",
    "name",
    "mangledName",
    "shortName",
)


def _activities(db: sqlite3.Connection, tables: set[str], device: int) -> str:
    """Use the canonical kernel table or its alternate, never both for the same device."""
    parts = []
    have_kernel = False
    for table, kind in _TABLES.items():
        if table not in tables or (kind == "kernel" and have_kernel):
            continue
        columns = {r[0] for r in db.execute("SELECT name FROM pragma_table_info(?)", (table,))}
        if not {"start", "end", "deviceId"} <= columns:
            msg = f"{table} requires start, end and deviceId"
            raise ValueError(msg)
        fields = ", ".join(col if col in columns else "NULL" for col in _OPTIONAL)
        query = (
            f"SELECT start, end, '{kind}', {fields} FROM {table} "  # noqa: S608 -- fixed names above
            "WHERE deviceId = :device AND typeof(start) = 'integer' AND typeof(end) = 'integer' "
            "AND end > start"
        )
        if kind == "kernel":
            if not db.execute(query + " LIMIT 1", {"device": device}).fetchone():
                continue
            have_kernel = True
        parts.append(query)
    if not parts:
        msg = f"No usable CUDA activity for device {device} in this Nsight Systems SQLite export"
        raise ValueError(msg)
    return " UNION ALL ".join(parts)


def _offset(us: float | None, default: int) -> int:
    if us is None:
        return default
    if type(us) not in (int, float) or not math.isfinite(us) or us < 0:
        msg = "Window offsets must be finite nonnegative microseconds"
        raise ValueError(msg)
    return round(us * 1000)


@dataclass
class _Coverage:
    """Account for the union of half-open intervals arriving in start order."""

    last: int = 0
    total: int = 0

    def add(self, start: int, end: int) -> None:
        self.total += max(0, end - max(start, self.last))
        self.last = max(end, self.last)


@dataclass
class _Gap:
    start: int = 0
    end: int = 0

    def consider(self, start: int, end: int) -> None:
        if end - start > self.end - self.start:
            self.start, self.end = start, end

    def summary(self) -> Result | None:
        if self.start == self.end:
            return None
        return {
            "start_us": self.start / 1000,
            "end_us": self.end / 1000,
            "duration_us": (self.end - self.start) / 1000,
        }


@dataclass
class _Copies:
    count: int = 0
    duration: int = 0
    size: int | None = 0

    def add(self, duration: int, size: int | None) -> None:
        self.count += 1
        self.duration += duration
        if type(size) is not int or size < 0:
            self.size = None
        elif self.size is not None:
            self.size += size


def _kernels(durations: dict[str, list[int]]) -> Result:
    totals = {name: sum(values) for name, values in durations.items()}
    total = sum(totals.values())
    rows = []
    for name, ns in sorted(totals.items(), key=lambda pair: (-pair[1], pair[0])):
        values = durations[name]
        rows.append(
            {
                "name": name,
                "short_name": short_kernel_name(name),
                "calls": len(values),
                "total_ns": ns,
                "time_pct": round(100 * ns / total, 3),
                "avg_ns": ns / len(values),
                "min_ns": min(values),
                "max_ns": max(values),
                "med_ns": statistics.median(values),
                "std_ns": statistics.stdev(values) if len(values) > 1 else 0,
            }
        )
    return {"n_kernels_total": len(rows), "total_gpu_time_ns": total, "kernels": rows}


def _kernel_name(ids: list[Any], names: dict[int, str]) -> str:
    for key in ids:
        value = key if isinstance(key, str) else names.get(key)
        if isinstance(value, str) and value:
            return value
    key = next((key for key in ids if key is not None), None)
    return "Unknown kernel" if key is None else f"Kernel #{key}"


@dataclass
class _Window:
    device: int
    origin: int
    start: int
    end: int
    limit: int

    def collect(
        self, cursor: sqlite3.Cursor, names: dict[int, str], labels: dict[int, str]
    ) -> Result:
        totals = defaultdict(_Coverage)
        active = _Coverage(last=self.start)
        gap = _Gap()
        durations: dict[str, list[int]] = defaultdict(list)
        copies: dict[int | None, _Copies] = defaultdict(_Copies)
        events = []
        count = 0
        for begin, finish, kind, stream, op, size, *ids in cursor:
            start = max(self.start, begin - self.origin)
            end = min(self.end, finish - self.origin)
            gap.consider(active.last, start)
            active.add(start, end)
            totals[kind].add(start, end)
            if kind != "memset":
                totals["kernel_or_copy"].add(start, end)
            if kind == "kernel":
                name = _kernel_name(ids, names)
                durations[name].append(end - start)
            elif kind == "copy":
                name = labels.get(op) or "Memcpy"
                copies[op].add(end - start, size if finish - begin == end - start else None)
            else:
                name = "Memset"
            count += 1
            if count <= self.limit:
                events.append(
                    {
                        "start_us": start / 1000,
                        "end_us": end / 1000,
                        "kind": kind,
                        "stream": stream,
                        "name": name,
                    }
                )

        gap.consider(active.last, self.end)
        busy = active.total
        overlap = totals["kernel"].total + totals["copy"].total - totals["kernel_or_copy"].total
        return {
            **_kernels(durations),
            "timeline": {
                "start_us": self.start / 1000,
                "end_us": self.end / 1000,
                "duration_us": (self.end - self.start) / 1000,
                "busy_us": busy / 1000,
                "idle_us": (self.end - self.start - busy) / 1000,
                "longest_gap": gap.summary(),
                "kernel_us": totals["kernel"].total / 1000,
                "copy_us": totals["copy"].total / 1000,
                "memset_us": totals["memset"].total / 1000,
                "overlap_us": overlap / 1000,
                "events": events,
                "event_count": count,
                "truncated": count > self.limit,
                "note": (
                    "Gaps have no recorded kernels, copies or memsets. Other work may be present. "
                    "Overlap counts concurrent kernels and copies. Kernel totals sum durations "
                    "across streams. All metrics include events beyond the display limit."
                ),
            },
            "memory_transfers": {
                "copies": [
                    {
                        "device_id": self.device,
                        "kind": op,
                        "direction": labels.get(op),
                        "events": group.count,
                        "bytes": group.size,
                        "sum_duration_ms": group.duration / 1e6,
                    }
                    for op, group in copies.items()
                ],
            },
        }


def read_timeline(
    sqlite_file: str,
    device: int = 0,
    start_us: float | None = None,
    end_us: float | None = None,
    limit: int = 2000,
) -> Result:
    """Read recorded CUDA kernels, copies and memsets without running Nsight or a workload.

    Times are microseconds from the first event on this device. The half-open window
    [start_us, end_us) defaults to the full span and stops at the last event. Durations
    are clipped to the window. A copy group has null bytes if any copy is clipped or
    lacks a byte count. The limit (1..100000) caps displayed events only.
    """
    try:
        if (
            type(device) is not int
            or device < 0
            or type(limit) is not int
            or not 1 <= limit <= _MAX_EVENTS
        ):
            return {
                "error": "Require an integer device >= 0 and limit in 1..100000",
                "source": sqlite_file,
            }
        path = Path(sqlite_file).expanduser().resolve()
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            db.execute("BEGIN")
            tables = {
                row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
            }
            activity = _activities(db, tables, device)
            origin, last = db.execute(
                f"SELECT min(start), max(end) FROM ({activity})",  # noqa: S608 -- fixed projections
                {"device": device},
            ).fetchone()
            if origin is None:
                return {
                    "error": f"No recorded CUDA activity for device {device}",
                    "source": sqlite_file,
                }
            span = last - origin
            start, end = _offset(start_us, 0), min(span, _offset(end_us, span))
            if start >= end:
                return {
                    "error": "The window must have positive duration within the recording",
                    "source": sqlite_file,
                }
            names = (
                dict(db.execute("SELECT id, value FROM StringIds")) if "StringIds" in tables else {}
            )
            labels = (
                dict(db.execute("SELECT id, label FROM ENUM_CUDA_MEMCPY_OPER"))
                if "ENUM_CUDA_MEMCPY_OPER" in tables
                else {}
            )
            rows = db.execute(
                f"SELECT * FROM ({activity}) "  # noqa: S608 -- fixed projections
                "WHERE start < :end AND end > :start ORDER BY start, end",
                {"device": device, "start": origin + start, "end": origin + end},
            )
            result = _Window(device, origin, start, end, limit).collect(rows, names, labels)
    except (OSError, sqlite3.Error, TypeError, ValueError, OverflowError) as exc:
        return {"error": str(exc), "source": sqlite_file}
    result["memory_transfers"]["sqlite_file"] = str(path)
    return {"tool": "nsys", "source": str(path), "device": device, **result}
