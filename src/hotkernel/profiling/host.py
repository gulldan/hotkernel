"""Correlate observed GPU gaps with host activity without assigning causes."""

from __future__ import annotations

import re
import sqlite3
from collections import Counter
from contextlib import suppress
from dataclasses import dataclass, field
from functools import lru_cache
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable

Result = dict[str, Any]
_MAX_GAPS = 5
_SYNC = re.compile(
    r"(?:cuda(?:Device|Thread|Event|Stream)|cu(?:Ctx|Event|Stream))Synchronize(?:_.*)?"
)
_LAUNCH = {
    "kernel": (
        "cudaLaunchKernel",
        "cuLaunchKernel",
        "cudaLaunchCooperativeKernel",
        "cuLaunchCooperativeKernel",
        "cudaLaunch_v",
        "cuLaunchGrid",
    ),
    "copy": ("cudaMemcpy", "cuMemcpy"),
    "memset": ("cudaMemset", "cuMemset"),
}


@dataclass(slots=True)
class Activity:
    """A GPU interval in nanoseconds relative to this device's first event."""

    start: int
    end: int
    kind: str
    stream: int | None
    name: str
    pid: int | None
    correlation: int | None

    def event(self) -> Result:
        """Return the public event without internal identifiers."""
        return {
            "start_us": self.start / 1000,
            "end_us": self.end / 1000,
            "kind": self.kind,
            "stream": self.stream,
            "name": self.name,
        }


@dataclass
class _Gap:
    start: int
    end: int
    before: Activity | None
    after: Activity | None

    def times(self) -> Result:
        return {
            "start_us": self.start / 1000,
            "end_us": self.end / 1000,
            "duration_us": (self.end - self.start) / 1000,
        }


@dataclass
class _Call:
    start: int
    end: int
    tid: int
    name: str

    def overlap(self, gap: _Gap) -> int:
        return max(0, min(self.end, gap.end) - max(self.start, gap.start))


@dataclass
class _Host:
    db: sqlite3.Connection
    origin: int
    lookup: Callable[[int], str | None]
    available: bool = False
    launches: dict[tuple[int, int], _Call | None] = field(default_factory=dict)
    sync: dict[tuple[int, int], _Call] = field(default_factory=dict)
    calls: Counter[str] = field(default_factory=Counter)
    durations: Counter[str] = field(default_factory=Counter)
    entries: dict[tuple[int, int], list[Result]] = field(default_factory=dict)

    def read(self, gaps: list[_Gap], pids: set[int], start: int, end: int) -> None:
        wanted = {
            (g.after.pid, g.after.correlation)
            for g in gaps
            if g.after and isinstance(g.after.correlation, int) and g.after.correlation > 0
        }
        ids = {key for _, key in wanted}
        slots = ", ".join("?" for _ in ids) or "NULL"

        @lru_cache(maxsize=4096)
        def sync_name(key: int) -> str | None:
            name = self.lookup(key)
            self.available |= bool(name)
            return name if name is not None and _SYNC.fullmatch(name) else None

        # Launch API calls can precede the selected window, including its GPU origin.
        rows = self.db.execute(
            "SELECT start, end, globalTid, correlationId, nameId FROM CUPTI_ACTIVITY_KIND_RUNTIME "  # noqa: S608
            f"WHERE end >= start AND ((start < ? AND end > ?) OR correlationId IN ({slots})) "
            "AND typeof(start)='integer' AND typeof(end)='integer' "
            "AND typeof(globalTid)='integer' AND typeof(nameId)='integer'",
            (self.origin + end, self.origin + start, *ids),
        )
        for begin, finish, tid, correlation, key in rows:
            # Nsight encodes the thread in the low 24 bits of globalTid.
            pid = tid & ~0xFFFFFF
            if pid not in pids:
                continue
            if correlation in ids and (pid, correlation) in wanted:
                pair = (pid, correlation)
                self.launches[pair] = (
                    None
                    if pair in self.launches
                    else _Call(
                        begin - self.origin, finish - self.origin, tid, self.lookup(key) or ""
                    )
                )
            if (
                (name := sync_name(key)) is not None
                and finish > self.origin + start
                and begin < self.origin + end
            ):
                call = _Call(begin - self.origin, finish - self.origin, tid, name)
                self.calls[name] += 1
                self.durations[name] += min(end, call.end) - max(start, call.start)
                for i, gap in enumerate(gaps):
                    if call.end <= gap.start or call.start >= gap.end:
                        continue
                    previous = self.sync.get((i, tid))
                    if call.overlap(gap) > (previous.overlap(gap) if previous else 0):
                        self.sync[i, tid] = call

    def annotate_nvtx(self) -> None:
        """Look up all launch and wait labels in a single pass over the NVTX table."""
        if not self.entries:
            return
        columns = {r[1] for r in self.db.execute("PRAGMA table_info(NVTX_EVENTS)")}
        if not {"start", "end", "globalTid"} <= columns:
            return
        text = "text" if "text" in columns else "NULL"
        key = "textId" if "textId" in columns else "NULL"
        thread = (
            "AND (endGlobalTid IS NULL OR endGlobalTid = globalTid)"
            if "endGlobalTid" in columns
            else ""
        )
        # CROSS JOIN keeps the unindexed trace table outside the loop over up to ten entries.
        slots = ", ".join("(?, ?)" for _ in self.entries)
        times = [time for _, time in self.entries]
        rows = self.db.execute(
            f"WITH entries(tid, instant) AS (VALUES {slots}) "  # noqa: S608
            f"SELECT tid, instant, start, end, {text}, {key} FROM NVTX_EVENTS CROSS JOIN entries "
            f"WHERE start <= ? AND end > ? {thread} AND globalTid = tid "
            "AND start <= instant AND end > instant "
            "AND typeof(start) = 'integer' AND typeof(end) = 'integer' "
            "ORDER BY start DESC, end",
            (*[v for pair in self.entries for v in pair], max(times), min(times)),
        )
        bounds: dict[tuple[int, int], tuple[int, int]] = {}
        for tid, instant, begin, finish, value, key_id in rows:
            point = tid, instant
            if point not in bounds:
                bounds[point] = begin, finish
                label = value if isinstance(value, str) and value else self.lookup(key_id)
            elif (begin, finish) == bounds[point] or finish < bounds[point][1]:
                # The latest-starting range must be unique and nested inside all others.
                label = None
            else:
                continue
            for target in self.entries[point]:
                target["nvtx"] = label

    def describe(self, gap: _Gap, call: _Call, **extra: float) -> Result:
        result = {
            "name": call.name,
            "start_us": call.start / 1000,
            "end_us": call.end / 1000,
            "overlap_us": call.overlap(gap) / 1000,
            "nvtx": None,
            **extra,
        }
        self.entries.setdefault((call.tid, self.origin + call.start), []).append(result)
        return result

    def explain(self, i: int, gap: _Gap) -> Result:
        after = gap.after
        row = {
            **gap.times(),
            "before": gap.before.event() if gap.before else None,
            "after": after.event() if after else None,
            "api": None,
            "sync": None,
        }
        if not after or not isinstance(after.pid, int) or not isinstance(after.correlation, int):
            return row
        api = self.launches.get((after.pid, after.correlation))
        if (
            not api
            or api.start > after.start
            or not api.name.startswith((*_LAUNCH[after.kind], "cudaGraphLaunch", "cuGraphLaunch"))
        ):
            return row
        row["api"] = self.describe(
            gap,
            api,
            correlation_id=after.correlation,
            gpu_delay_us=(after.start - api.start) / 1000,
        )
        if sync := self.sync.get((i, api.tid)):
            row["sync"] = self.describe(gap, sync)
        return row

    def summary(self, rows: list[Result]) -> Result:
        return {
            "api_available": self.available,
            "matched_gaps": sum(row["api"] is not None for row in rows),
            "sync_calls": self.calls.total() if self.available else None,
            "sync_us": self.durations.total() / 1000 if self.available else None,
            "top_sync": [
                {"name": name, "calls": self.calls[name], "total_us": duration / 1000}
                for name, duration in self.durations.most_common(3)
            ],
            "note": (
                "Sync time sums recorded API durations clipped to the window across GPU processes. "
                "Calls can overlap. Gap sync shows the largest overlap on the next launch thread. "
                "API entry to GPU start includes queueing. Timing alone does not establish cause."
            ),
        }


@dataclass
class Gaps:
    """Keep the five longest positive gaps, earliest first among ties."""

    start: int
    end: int
    previous: Activity | None = None
    gaps: list[_Gap] = field(default_factory=list)
    pids: set[int] = field(default_factory=set)

    def _add(self, start: int, end: int, after: Activity | None) -> None:
        if len(self.gaps) == _MAX_GAPS and end - start <= self.gaps[-1].end - self.gaps[-1].start:
            return
        self.gaps.append(_Gap(start, end, self.previous, after))
        self.gaps.sort(key=lambda g: g.start - g.end)
        del self.gaps[_MAX_GAPS:]

    def observe(self, event: Activity, covered_until: int) -> None:
        """Observe an activity before extending the union of GPU intervals."""
        if isinstance(event.pid, int):
            self.pids.add(event.pid)
        if event.start > covered_until:
            self._add(covered_until, event.start, event)
        elif event.start < covered_until:
            for gap in self.gaps:
                if gap.end == event.start:
                    gap.after = None
        if event.end > covered_until:
            self.previous = event
        elif event.end == covered_until:
            self.previous = None

    def finish(
        self,
        covered_until: int,
        db: sqlite3.Connection,
        origin: int,
        lookup: Callable[[int], str | None],
    ) -> Result:
        """Retain GPU evidence on optional host schema errors."""
        if covered_until < self.end:
            self._add(covered_until, self.end, None)
        host = _Host(db, origin, lookup)
        if self.pids:
            try:
                host.read(self.gaps, self.pids, self.start, self.end)
            except sqlite3.Error:
                host = _Host(db, origin, lookup)
        rows = [host.explain(i, gap) for i, gap in enumerate(self.gaps)]
        with suppress(sqlite3.Error):
            host.annotate_nvtx()
        return {
            "longest_gap": self.gaps[0].times() if self.gaps else None,
            "gaps": rows,
            "host": host.summary(rows),
        }
