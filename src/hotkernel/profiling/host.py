"""Correlate observed GPU gaps with host activity without assigning causes."""

from __future__ import annotations

import re
import sqlite3
from collections import Counter
from dataclasses import dataclass, field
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
    ranges: dict[tuple[int, int], str | None] = field(default_factory=dict)

    def read(self, gaps: list[_Gap], pids: set[int], start: int, end: int) -> None:
        wanted = {
            (g.after.pid, g.after.correlation)
            for g in gaps
            if g.after and isinstance(g.after.correlation, int) and g.after.correlation > 0
        }
        ids = [key for _, key in wanted]
        slots = ", ".join("?" for _ in ids) or "NULL"
        # Launch API calls can precede the selected window, including its GPU origin.
        rows = self.db.execute(
            "SELECT start, end, globalTid, correlationId, nameId FROM CUPTI_ACTIVITY_KIND_RUNTIME "  # noqa: S608
            f"WHERE end >= start AND ((start < ? AND end > ?) OR correlationId IN ({slots}))",
            (self.origin + end, self.origin + start, *ids),
        )
        for begin, finish, tid, correlation, key in rows:
            if not all(isinstance(v, int) for v in (begin, finish, tid, key)):
                continue
            # Nsight encodes the thread in the low 24 bits of globalTid.
            pid = tid & ~0xFFFFFF
            if pid not in pids:
                continue
            name = self.lookup(key)
            self.available |= bool(name)
            call = _Call(begin - self.origin, finish - self.origin, tid, name or "")
            pair = (pid, correlation)
            if pair in wanted:
                self.launches[pair] = None if pair in self.launches else call
            if call.end > start and call.start < end and name is not None and _SYNC.fullmatch(name):
                self.calls[name] += 1
                self.durations[name] += min(end, call.end) - max(start, call.start)
                for i, gap in enumerate(gaps):
                    previous = self.sync.get((i, tid))
                    if call.overlap(gap) > (previous.overlap(gap) if previous else 0):
                        self.sync[i, tid] = call

    def nvtx(self, call: _Call) -> str | None:
        """Find the innermost unambiguous same-thread range enclosing API entry."""
        try:
            columns = {r[1] for r in self.db.execute("PRAGMA table_info(NVTX_EVENTS)")}
            if not {"start", "end", "globalTid"} <= columns:
                return None
            text = "text" if "text" in columns else "NULL"
            key = "textId" if "textId" in columns else "NULL"
            thread = (
                "AND (endGlobalTid IS NULL OR endGlobalTid = globalTid)"
                if "endGlobalTid" in columns
                else ""
            )
            when = self.origin + call.start
            rows = self.db.execute(
                f"SELECT start, end, {text}, {key} FROM NVTX_EVENTS "  # noqa: S608
                f"WHERE globalTid = ? AND start <= ? AND end > ? {thread} "
                "ORDER BY start DESC, end LIMIT 2",
                (call.tid, when, when),
            ).fetchall()
            if not rows or (
                len(rows) > 1 and (rows[0][:2] == rows[1][:2] or rows[0][1] > rows[1][1])
            ):
                return None
            _, _, value, key_id = rows[0]
            return value if isinstance(value, str) and value else self.lookup(key_id)
        except sqlite3.Error:
            return None

    def describe(self, gap: _Gap, call: _Call) -> Result:
        key = call.tid, call.start
        if key not in self.ranges:
            self.ranges[key] = self.nvtx(call)
        return {
            "name": call.name,
            "start_us": call.start / 1000,
            "end_us": call.end / 1000,
            "overlap_us": call.overlap(gap) / 1000,
            "nvtx": self.ranges[key],
        }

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
        row["api"] = {
            **self.describe(gap, api),
            "correlation_id": after.correlation,
            "gpu_delay_us": (after.start - api.start) / 1000,
        }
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
        return {
            "longest_gap": self.gaps[0].times() if self.gaps else None,
            "gaps": rows,
            "host": host.summary(rows),
        }
