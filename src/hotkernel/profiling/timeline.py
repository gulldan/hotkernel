"""Read the recorded CUDA activity of one device from an Nsight Systems SQLite export."""

from __future__ import annotations

import math
import sqlite3
from bisect import bisect_right
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass, field, replace
from functools import lru_cache
from itertools import accumulate
from pathlib import Path
from typing import TYPE_CHECKING, Any

from typing_extensions import override

from hotkernel.profiling import geometry
from hotkernel.profiling.host import Activity, Gaps
from hotkernel.profiling.labels import short_kernel_name
from hotkernel.profiling.patterns import Coverage, Patterns
from hotkernel.profiling.transfer_advice import DOWNLOADS, UPLOADS

if TYPE_CHECKING:
    from collections.abc import Callable

Result = dict[str, Any]
_MAX_EVENTS = 100_000
_TABLES = {
    "CUPTI_ACTIVITY_KIND_KERNEL": "kernel",
    "CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL": "kernel",
    "CUPTI_ACTIVITY_KIND_MEMCPY": "copy",
    "CUPTI_ACTIVITY_KIND_MEMSET": "memset",
}
_NAMES = ("demangledName", "name", "mangledName", "shortName")
_OPTIONAL = (
    "streamId",
    "copyKind",
    "bytes",
    "globalPid",
    "contextId",
    "correlationId",
    "graphId",
    "graphNodeId",
    "srcKind",
    "dstKind",
    *_NAMES,
)


def _kernel_device(db: sqlite3.Connection, tables: set[str]) -> int:
    """Resolve a single-worker trace even when CUDA remaps a physical GPU to zero."""
    devices = {
        row[0]
        for table, kind in _TABLES.items()
        if kind == "kernel" and table in tables
        for row in db.execute(f"SELECT DISTINCT deviceId FROM {table} WHERE end > start")  # noqa: S608
    }
    if len(devices) != 1 or any(type(n) is not int or n < 0 for n in devices):
        msg = "Expected named CUDA kernels on exactly one device in the serving trace."
        raise ValueError(msg)
    return int(devices.pop())


def _activities(db: sqlite3.Connection, tables: set[str], device: int, *, layouts: bool) -> str:
    """Use the canonical kernel table or its alternate, never both for the same device."""
    parts = []
    projection = _OPTIONAL + geometry.FIELDS if layouts else _OPTIONAL
    have_kernel = False
    for table, kind in _TABLES.items():
        if table not in tables or (kind == "kernel" and have_kernel):
            continue
        columns = {r[0] for r in db.execute("SELECT name FROM pragma_table_info(?)", (table,))}
        if not {"start", "end", "deviceId"} <= columns:
            msg = f"{table} requires start, end and deviceId"
            raise ValueError(msg)
        fields = ", ".join(col if col in columns else f"NULL AS {col}" for col in projection)
        query = (
            f"SELECT start, end, '{kind}' AS kind, {fields} FROM {table} "  # noqa: S608
            "WHERE deviceId = :device AND typeof(start) = 'integer' AND typeof(end) = 'integer' "
            "AND end > start"
        )
        if kind == "kernel":
            exists = f"SELECT EXISTS ({query})"
            if not db.execute(exists, {"device": device}).fetchone()[0]:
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


@dataclass
class _Direction:
    with_kernels: Coverage
    other_work: Coverage
    active: Coverage = field(default_factory=Coverage)
    pageable: int = 0
    pinned: int = 0

    def summary(self, kernels: Coverage, busy: int) -> Result:
        return {
            "active_us": self.active.total / 1000,
            "exclusive_us": (busy - self.other_work.total) / 1000,
            "exposed_us": (self.with_kernels.total - kernels.total) / 1000,
            "pageable_events": self.pageable,
            "pinned_events": self.pinned,
        }


def _enum_labels(db: sqlite3.Connection, table: str) -> dict[int, str]:
    fields = {r[0] for r in db.execute("SELECT name FROM pragma_table_info(?)", (table,))}
    if not {"id", "label"} <= fields:
        return {}
    return dict(
        db.execute(
            f"SELECT id, label FROM {table} WHERE typeof(label) = 'text'"  # noqa: S608
        )
    )


@dataclass
class _TransferWindow:
    labels: dict[int, str]
    memory: dict[int, str]
    directions: dict[str, _Direction] = field(default_factory=dict)

    def copy(
        self,
        direction: str,
        interval: tuple[int, int],
        endpoints: tuple[int | None, int | None],
        kernels: Coverage,
        busy: Coverage,
    ) -> None:
        if direction not in (*UPLOADS, *DOWNLOADS):
            return
        if direction not in self.directions:
            # Include kernels that started before the first copy, even if still active.
            self.directions[direction] = _Direction(replace(kernels), replace(busy))
        group = self.directions[direction]
        group.active.add(*interval)
        group.with_kernels.add(*interval)
        host = endpoints[0] if direction in UPLOADS else endpoints[1]
        kind = self.memory.get(host) if host is not None else None
        group.pageable += kind == "Pageable"
        group.pinned += kind == "Pinned"


def _kernel_stats(name: str, counts: Counter[int]) -> Result:
    """Compute exact median and sample variance without expanding repeated durations."""
    values = sorted(counts)
    ranks = list(accumulate(counts[v] for v in values))
    calls = ranks[-1]
    low = values[bisect_right(ranks, (calls - 1) // 2)]
    high = values[bisect_right(ranks, calls // 2)]
    ns = sum(v * n for v, n in counts.items())
    squares = sum(v * v * n for v, n in counts.items())
    variance = (calls * squares - ns * ns) / (calls * (calls - 1)) if calls > 1 else 0
    return {
        "name": name,
        "short_name": short_kernel_name(name),
        "calls": calls,
        "total_ns": ns,
        "avg_ns": ns / calls,
        "min_ns": values[0],
        "max_ns": values[-1],
        "med_ns": low if calls % 2 else (low + high) / 2,
        "std_ns": math.sqrt(variance),
    }


def _kernels(durations: dict[str, Counter[int]], coverage: dict[str, Coverage]) -> Result:
    rows = [_kernel_stats(name, counts) for name, counts in durations.items()]
    rows.sort(key=lambda row: (-row["total_ns"], row["name"]))
    total = sum(row["total_ns"] for row in rows)
    for row in rows:
        row["time_pct"] = round(100 * row["total_ns"] / total, 3)
        row["active_us"] = coverage[row["name"]].total / 1000
    return {"n_kernels_total": len(rows), "total_gpu_time_ns": total, "kernels": rows}


def _name_lookup(db: sqlite3.Connection, tables: set[str]) -> Callable[[int], str | None]:
    """Look up only referenced StringIds. A trace also holds unrelated CPU and NVTX names."""

    @lru_cache(maxsize=4096)
    def lookup(key: int) -> str | None:
        if "StringIds" not in tables:
            return None
        row = db.execute("SELECT value FROM StringIds WHERE id = ?", (key,)).fetchone()
        return row[0] if row and isinstance(row[0], str) else None

    return lookup


def _kernel_name(ids: list[Any], lookup: Callable[[int], str | None]) -> str:
    for key in ids:
        value = lookup(key) if isinstance(key, int) else key
        if isinstance(value, str) and value:
            return value
    key = next((key for key in ids if key is not None), None)
    return "Unknown kernel" if key is None else f"Kernel #{key}"


@dataclass(slots=True)
class _ScopedActivity(Activity):
    context: int | None
    patterns: Patterns

    @override
    def event(self) -> Result:
        # A second context may reuse this stream number after the displayed page.
        return Activity.event(self) | self.patterns.stream_fields(
            self.stream, self.pid, self.context
        )


@dataclass
class _Window:
    device: int
    origin: int
    start: int
    end: int
    limit: int
    offset: int
    launches: geometry.Launches | None

    def _kernel(
        self, details: list[Any], lookup: Callable[[int], str | None], duration: int
    ) -> str:
        if self.launches is None:
            return _kernel_name(details, lookup)
        name = _kernel_name(details[: len(_NAMES)], lookup)
        self.launches.add(name, details[len(_NAMES) :], duration)
        return name

    def collect(
        self,
        cursor: sqlite3.Cursor,
        lookup: Callable[[int], str | None],
        transfers: _TransferWindow,
    ) -> Result:
        totals = defaultdict(Coverage)
        active = Coverage(last=self.start)
        gaps = Gaps(self.start, self.end)
        patterns = Patterns()
        durations: dict[str, Counter[int]] = defaultdict(Counter)
        coverage = defaultdict[str, Coverage](Coverage)
        copies: dict[int | None, _Copies] = defaultdict(_Copies)
        events = []
        count = graph_nodes = 0
        stop = self.offset + self.limit
        for (
            begin,
            finish,
            kind,
            stream,
            op,
            size,
            pid,
            context,
            correlation,
            graph,
            node,
            src_kind,
            dst_kind,
            *details,
        ) in cursor:
            if not all(isinstance(v, int | None) for v in (stream, op, pid, context)):
                msg = "Expected integer streamId, copyKind, globalPid and contextId when present"
                raise TypeError(msg)
            start = max(self.start, begin - self.origin)
            end = min(self.end, finish - self.origin)
            totals[kind].add(start, end)
            if kind != "memset":
                totals["kernel_or_copy"].add(start, end)
            if kind == "kernel":
                graph_nodes += int(bool(graph or node))
                name = self._kernel(details, lookup, end - start)
                durations[name][end - start] += 1
                coverage[name].add(start, end)
                for direction in transfers.directions.values():
                    direction.with_kernels.add(start, end)
            elif kind == "copy":
                name = transfers.labels.get(op) or "Memcpy"
                copies[op].add(end - start, size if finish - begin == end - start else None)
                transfers.copy(name, (start, end), (src_kind, dst_kind), totals["kernel"], active)
            else:
                name = "Memset"
            for route, timing in transfers.directions.items():
                if kind != "copy" or name != route:
                    timing.other_work.add(start, end)
            patterns.add(
                start,
                end,
                kind,
                stream,
                name,
                clipped=(end - start != finish - begin),
                pid=pid,
                context=context,
                graph=bool(graph or node),
                graph_id=graph,
                graph_launch=correlation if graph or node else None,
            )
            activity = _ScopedActivity(
                start, end, kind, stream, name, pid, correlation, context, patterns
            )
            gaps.observe(activity, active.last)
            active.add(start, end)
            count += 1
            if self.offset < count <= stop:
                events.append(activity)

        busy = active.total
        overlap = totals["kernel"].total + totals["copy"].total - totals["kernel_or_copy"].total
        return {
            **_kernels(durations, coverage),
            "timeline": {
                "start_us": self.start / 1000,
                "end_us": self.end / 1000,
                "duration_us": (self.end - self.start) / 1000,
                "busy_us": busy / 1000,
                "idle_us": (self.end - self.start - busy) / 1000,
                "patterns": {**patterns.summary(), "graph_nodes": graph_nodes},
                **gaps.finish(active.last, cursor.connection, self.origin, lookup),
                "kernel_us": totals["kernel"].total / 1000,
                "copy_us": totals["copy"].total / 1000,
                "memset_us": totals["memset"].total / 1000,
                "overlap_us": overlap / 1000,
                "events": [event.event() for event in events],
                "event_count": count,
                "offset": self.offset,
                "next_offset": stop if stop < count else None,
                "truncated": count > len(events),
                "note": (
                    "Gaps have no recorded kernels, copies or memsets. Other work may be present. "
                    "Overlap counts concurrent kernels and copies. Kernel totals sum durations "
                    "across streams. All metrics include events beyond the display limit."
                ),
            },
            "memory_transfers": {
                "timings": {
                    route: timing.summary(totals["kernel"], busy)
                    for route, timing in transfers.directions.items()
                },
                "copies": [
                    {
                        "device_id": self.device,
                        "kind": op,
                        "direction": transfers.labels.get(op),
                        "events": group.count,
                        "bytes": group.size,
                        "sum_duration_ms": group.duration / 1e6,
                    }
                    for op, group in copies.items()
                ],
            },
        }


def read_timeline(  # noqa: PLR0913, PLR0917
    sqlite_file: str,
    device: int | None = 0,
    start_us: float | None = None,
    end_us: float | None = None,
    limit: int = 2000,
    offset: int = 0,
) -> Result:
    """Read recorded CUDA kernels, copies and memsets without running Nsight or a workload.

    Times are microseconds from the first event on this device. The half-open window
    [start_us, end_us) defaults to the full span and stops at the last event. Durations
    are clipped to the window. Each kernel's active_us counts concurrent launches of
    that name once. Different names may overlap. Copy groups have null bytes if a copy
    is clipped or lacks a byte count. Each direction's exposed_us counts only copy activity
    outside all kernels. exclusive_us also excludes other transfers and memsets.
    Offset and limit affect displayed
    events only. Follow timeline.next_offset until it is null.
    """
    try:
        if (
            (device is not None and (type(device) is not int or device < 0))
            or type(limit) is not int
            or not 1 <= limit <= _MAX_EVENTS
            or type(offset) is not int
            or offset < 0
        ):
            return {
                "error": "Require integer device and offset >= 0 and limit in 1..100000",
                "source": sqlite_file,
            }
        path = Path(sqlite_file).expanduser().resolve()
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            db.execute("BEGIN")
            tables = {
                row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
            }
            if device is None:
                device = _kernel_device(db, tables)
            sms = geometry.multiprocessors(db, device) if "TARGET_INFO_GPU" in tables else None
            launches = geometry.Launches(sms) if sms is not None else None
            activity = _activities(db, tables, device, layouts=launches is not None)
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
            transfers = _TransferWindow(
                _enum_labels(db, "ENUM_CUDA_MEMCPY_OPER"),
                _enum_labels(db, "ENUM_CUDA_MEM_KIND"),
            )
            rows = db.execute(
                f"SELECT * FROM ({activity}) "  # noqa: S608 -- fixed projections
                "WHERE start < :end AND end > :start "
                "ORDER BY start, end, kind, streamId, demangledName, name, mangledName, shortName, "
                "copyKind, bytes, globalPid, contextId",
                {"device": device, "start": origin + start, "end": origin + end},
            )
            window = _Window(device, origin, start, end, limit, offset, launches)
            result = window.collect(rows, _name_lookup(db, tables), transfers)
            if launches:
                launches.attach(result["kernels"])
    except (OSError, RuntimeError, sqlite3.Error, TypeError, ValueError, OverflowError) as exc:
        return {"error": str(exc), "source": sqlite_file}
    result["memory_transfers"]["sqlite_file"] = str(path)
    return {"tool": "nsys", "source": str(path), "device": device, **result}
