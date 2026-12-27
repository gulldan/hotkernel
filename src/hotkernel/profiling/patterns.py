"""Streaming measurements for one GPU, in ascending order of activity start time."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

_SHORT_NS = 10_000
_SEQUENCE_LIMIT = 4096
_MAX_LENGTH = 4
_MAX_RESULTS = 5
_MIN_REPEATS = 2
_Result = dict[str, Any]
_Scope = tuple[int | None, int | None, int | None]
_Key = tuple[_Scope, bool, tuple[str, ...]]

# A convolution can use an implicit GEMM. A collective may contain a reduction.
_CATEGORIES = {
    "communication": re.compile(r"nccl"),
    "convolution": re.compile(r"conv(?:olution|[123]d|_|$|\b)|(?:dgrad|wgrad|fprop)_"),
    "matmul": re.compile(r"gem[mv]|mat_?mul|(?:^|::|_)(?:bmm|mm)(?:\W|_|$)"),
    "normalization": re.compile(r"(?:layer|rms|group|batch|instance)_?norm|normalization|softmax"),
    "reduction": re.compile(r"reduc(?:e|tion)|triton_(?:per|red)_"),
    "pointwise": re.compile(
        r"pointwise|elementwise|triton_poi_|(?:^|::|_)(?:add|mul|relu|silu|gelu|tanh|sigmoid)(?:\W|_|$)"
    ),
}


@lru_cache(maxsize=4096)
def kernel_category(name: str) -> str:
    """Classify one kernel consistently for timing and experiment selection."""
    lower = name.lower()
    return next((label for label, pattern in _CATEGORIES.items() if pattern.search(lower)), "other")


def _covered(names: tuple[str, ...], selected: tuple[str, ...]) -> bool:
    """Check for a contiguous sub-run or rotation of a repeated sequence."""
    size = len(selected)
    return any(
        all(selected[(offset + i) % size] == name for i, name in enumerate(names))
        for offset in range(size)
    )


@dataclass(slots=True)
class Coverage:
    """Union of half-open intervals arriving in start order, in nanoseconds."""

    last: int = 0
    total: int = 0

    def add(self, start: int, end: int) -> None:
        """Count each covered nanosecond once, including for nested events."""
        self.total += max(0, end - max(start, self.last))
        self.last = max(end, self.last)


@dataclass(slots=True)
class _Stream:
    events: int = 0
    busy: Coverage = field(default_factory=Coverage)
    kernels: Coverage = field(default_factory=Coverage)
    tail: list[tuple[str, int, int]] = field(default_factory=list)
    graph: bool = False


@dataclass(slots=True)
class _Kernels:
    calls: int = 0
    duration: int = 0

    def add(self, duration: int) -> None:
        self.calls += 1
        self.duration += duration

    def summary(self, total: int) -> _Result:
        return {
            "calls": self.calls,
            "total_us": self.duration / 1000,
            "time_pct": round(100 * self.duration / total, 3) if total else 0,
        }


@dataclass(slots=True)
class _Sequence:
    repeats: int = 0
    duration: int = 0
    gap: int = 0
    last: int = 0

    def add(self, start: int, end: int, duration: int) -> None:
        # Sliding windows such as A,A in A,A,A must not reuse the middle launch.
        if start >= self.last:
            self.repeats += 1
            self.duration += duration
            self.gap += end - start - duration
            self.last = end


class Patterns:
    """Accumulate kernel costs, activity unions and short runs within individual streams."""

    def __init__(self) -> None:
        """Start an empty measurement window."""
        self._categories = defaultdict[str, _Kernels](_Kernels)
        self._streams: dict[_Scope, _Stream] = {}
        self._lanes = defaultdict[int | None, dict[_Scope, int]](dict)
        self._short = _Kernels()
        self._compute = Coverage()
        self._communication = Coverage()
        self._kernels = Coverage()
        self._kernels_or_copies = Coverage()
        self._sequences: dict[_Key, _Sequence] = {}
        self._evicted = False

    def stream_fields(self, stream: int | None, pid: int | None, context: int | None) -> _Result:
        """Disambiguate stream numbers reused by multiple CUDA processes or contexts."""
        lanes = self._lanes[stream]
        if len(lanes) <= 1:
            return {}
        ordinal = lanes[stream, pid, context]
        return {
            "global_pid": pid,
            "context_id": context,
            "lane": f"{stream if stream is not None else '?'}.{ordinal}",
        }

    def add(  # noqa: PLR0913
        self,
        start: int,
        end: int,
        kind: str,
        stream: int | None,
        name: str,
        *,
        clipped: bool = False,
        pid: int | None = None,
        context: int | None = None,
        graph: bool = False,
    ) -> None:
        """Record a window-clipped event. Only complete launches qualify as short."""
        scope = (stream, pid, context)
        if scope not in self._streams:
            self._streams[scope] = _Stream()
            lanes = self._lanes[stream]
            lanes[scope] = len(lanes) + 1
        track = self._streams[scope]
        track.events += 1
        gap = start - track.busy.last
        track.busy.add(start, end)
        if kind in {"kernel", "copy"}:
            self._kernels_or_copies.add(start, end)
        if kind != "kernel":
            track.tail.clear()
            return

        category = kernel_category(name)
        communication = category == "communication"
        (self._communication if communication else self._compute).add(start, end)
        self._kernels.add(start, end)
        track.kernels.add(start, end)
        duration = end - start
        self._categories[category].add(duration)
        short = not clipped and duration <= _SHORT_NS
        if short:
            self._short.add(duration)
        if not short or communication or stream is None or gap < 0 or name == "Unknown kernel":
            track.tail.clear()
            return
        if gap > _SHORT_NS or graph != track.graph:
            track.tail.clear()
        track.graph = graph
        self._extend(scope, track, start, end, name)

    def _extend(self, scope: _Scope, track: _Stream, start: int, end: int, name: str) -> None:
        names = (name,)
        duration = end - start
        for previous, begin, finish in reversed(track.tail):
            names = (previous, *names)
            duration += finish - begin
            key = scope, track.graph, names
            if key not in self._sequences:
                self._sequences[key] = _Sequence()
            self._sequences[key].add(begin, end, duration)
        track.tail.append((name, start, end))
        if len(track.tail) == _MAX_LENGTH:
            track.tail.pop(0)

        # Bound cardinality on traces of generated kernels. Retain frequent and recent runs.
        if len(self._sequences) > _SEQUENCE_LIMIT * 2:
            ranked = sorted(self._sequences.items(), key=lambda it: (it[1].repeats, it[1].last))
            self._sequences = dict(ranked[-_SEQUENCE_LIMIT:])
            self._evicted = True

    def _repeated(self) -> list[_Result]:
        candidates = sorted(
            ((key, seq) for key, seq in self._sequences.items() if seq.repeats >= _MIN_REPEATS),
            key=lambda it: (-it[1].duration, -it[1].repeats, it[0][2]),
        )
        rows: list[_Result] = []
        selected: list[_Key] = []
        for (scope, graph, names), seq in candidates:
            if any(s == scope and g == graph and _covered(names, n) for s, g, n in selected):
                continue
            selected.append((scope, graph, names))
            rows.append(
                {
                    "stream": scope[0],
                    **self.stream_fields(*scope),
                    **({"graph_nodes": seq.repeats * len(names)} if graph else {}),
                    "kernels": list(names),
                    "repeats": seq.repeats,
                    "total_us": seq.duration / 1000,
                    "gap_us": seq.gap / 1000,
                }
            )
            if len(rows) == _MAX_RESULTS:
                break
        return rows

    def summary(self) -> _Result:
        """Return microseconds. Category shares use summed kernel durations across streams.

        Exposed copies exclude any kernel time. Exposed NCCL excludes non-NCCL kernels.
        Repeats count disjoint occurrences of 2-4 short non-NCCL launches on one stream,
        with at most 10 us between launches. Their gap is internal to the sequence.
        If the candidate table filled, repeat counts are lower bounds.
        """
        total = sum(stats.duration for stats in self._categories.values())
        overlap = self._compute.total + self._communication.total - self._kernels.total
        categories = sorted(self._categories.items(), key=lambda it: (-it[1].duration, it[0]))
        streams = sorted(self._streams.items(), key=lambda it: -it[1].busy.total)
        return {
            "categories": [
                {"category": category, **stats.summary(total)} for category, stats in categories
            ],
            "compute_us": self._compute.total / 1000,
            "communication_us": self._communication.total / 1000,
            "compute_communication_overlap_us": overlap / 1000,
            "exposed_communication_us": (self._communication.total - overlap) / 1000,
            "exposed_copy_us": (self._kernels_or_copies.total - self._kernels.total) / 1000,
            "streams": [
                {
                    "stream": scope[0],
                    **self.stream_fields(*scope),
                    "events": track.events,
                    "busy_us": track.busy.total / 1000,
                    "kernel_us": track.kernels.total / 1000,
                }
                for scope, track in streams
            ],
            "short_kernels": {"threshold_us": _SHORT_NS / 1000, **self._short.summary(total)},
            "repeated_sequences": self._repeated(),
            "sequence_limit_reached": self._evicted,
        }
