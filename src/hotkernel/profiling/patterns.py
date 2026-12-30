"""Streaming measurements for one GPU, in ascending order of activity start time."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Any

from hotkernel.profiling.labels import CONVOLUTION, NORMALIZATION, pointwise_op
from hotkernel.profiling.transfer_advice import UPLOADS

_SHORT_NS = 10_000
_SEQUENCE_LIMIT = 4096
_MAX_LENGTH = 4
_MAX_RESULTS = 5
_MIN_REPEATS = 2
_Result = dict[str, Any]
_Scope = tuple[int | None, int | None, int | None]
_Launch = tuple[str, int, int, bool]
_Graph = tuple[bool, int | None]
_Key = tuple[_Scope, _Graph, tuple[str, ...]]
_ACTIVATIONS = {"ReLU", "GELU", "Sigmoid", "SiLU", "Tanh", "Swish"}
_BACKWARD = re.compile(r"backward|(?:^|\W|_)(?:bwd|dgrad|wgrad)(?:\W|_|$)")
_RMS = re.compile(r"(?<![a-z0-9])rms_?norm(?![a-z0-9])")
_ROTARY = re.compile(r"(?<![a-z0-9])(?:rotary(?:_?embedding)?|rope)(?![a-z0-9])")

# A convolution can use an implicit GEMM. A collective may contain a reduction.
_CATEGORIES = {
    "communication": re.compile(r"nccl"),
    "convolution": CONVOLUTION,
    "attention": re.compile(r"\bflash_(?:fwd|bwd)(?:_splitkv)?_kernel\b"),
    "matmul": re.compile(
        r"gem[mv]|mat_?mul|(?:^|::|_)(?:bmm|mm)(?:\W|_|$)|^_(?:(?:packed|draft)_)?linear$"
    ),
    "normalization": NORMALIZATION,
    "reduction": re.compile(r"reduc(?:e|tion)|triton_(?:per|red)_"),
    "pointwise": re.compile(r"pointwise|elementwise|triton_poi_"),
}


@lru_cache(maxsize=4096)
def kernel_category(name: str) -> str:
    """Classify one kernel consistently for timing and experiment selection."""
    lower = name.lower()
    for label, pattern in _CATEGORIES.items():
        if pattern.search(lower):
            return label
    return "pointwise" if pointwise_op(name) is not None else "other"


@lru_cache(maxsize=_SEQUENCE_LIMIT)
def fusion_kind(names: tuple[str, ...]) -> str | None:
    """Find plausible arithmetic chains by name. Adjacency cannot prove data flow."""
    if _norm_rope(names):
        return "norm_rope"
    if not all(kernel_category(name) == "pointwise" for name in names[1:]):
        return None
    producer = kernel_category(names[0])
    ops = tuple(map(pointwise_op, names))
    if producer == "pointwise":
        ambiguous_copy = ops[0] == "Copy or cast" and ops[1] not in ("Subtract", "Add", "Offset")
        return None if None in ops or "Copy or cast" in ops[1:] or ambiguous_copy else "pointwise"
    if (
        producer not in ("matmul", "convolution")
        or "gemv" in names[0].lower()
        or _BACKWARD.search(names[0].lower())
    ):
        return None
    activation = ops[2:] if ops[1] in ("Bias", "Add") else ops[1:]
    if not activation or (len(activation) == 1 and activation[0] in _ACTIVATIONS):
        return "epilogue"
    return None


def _norm_rope(names: tuple[str, ...]) -> bool:
    if len(names) not in (2, 3) or not _ROTARY.search(names[-1].lower()):
        return False
    lower = tuple(name.lower() for name in names)
    return (
        all(_RMS.search(name) and not _ROTARY.search(name) for name in lower[:-1])
        and not _RMS.search(lower[-1])
        and not any("fused" in name or "quant" in name or _BACKWARD.search(name) for name in lower)
    )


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
    upload: bool = False
    tail: list[_Launch] = field(default_factory=list)
    graph: _Graph = (False, None)
    graph_launch: int | None = None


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
    tail_ns: int = 0
    after_upload: int = 0
    gap: int = 0
    last: int = 0
    short_only: _Sequence | None = None

    def add(self, start: int, end: int, duration: int, tail_ns: int, *, short: bool) -> None:
        # Short-run and fusion counts diverge only once a long occurrence is seen.
        if not short and self.short_only is None:
            self.short_only = replace(self)
        if short and self.short_only is not None:
            self.short_only.record(start, end, duration, tail_ns)
        self.record(start, end, duration, tail_ns)

    def record(self, start: int, end: int, duration: int, tail_ns: int) -> None:
        # Sliding windows such as A,A in A,A,A must not reuse the middle launch.
        if start >= self.last:
            self.repeats += 1
            self.duration += duration
            self.tail_ns += tail_ns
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
        graph_id: int | None = None,
        graph_launch: int | None = None,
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
            track.upload = kind == "copy" and name in UPLOADS and not clipped
            track.tail.clear()
            return

        after_upload = track.upload and gap >= 0
        track.upload = False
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
        if (
            clipped
            or communication
            or stream is None
            or gap < 0
            or name == "Unknown kernel"
            or (
                not short
                and category not in ("matmul", "convolution", "pointwise")
                and not _RMS.search(name.lower())
                and not _ROTARY.search(name.lower())
            )
        ):
            track.tail.clear()
            return
        owner = (graph or bool(graph_id), graph_id or None)
        # The graph identity groups repeats. A new invocation starts a fresh chain.
        if gap > _SHORT_NS or owner != track.graph or graph_launch != track.graph_launch:
            track.tail.clear()
        track.graph = owner
        track.graph_launch = graph_launch
        self._extend(scope, track, (name, start, end, after_upload))

    def _extend(self, scope: _Scope, track: _Stream, launch: _Launch) -> None:
        name, start, end, _ = launch
        names = (name,)
        duration = end - start
        short = duration <= _SHORT_NS
        for previous, begin, finish, uploaded in reversed(track.tail):
            names = (previous, *names)
            short = short and finish - begin <= _SHORT_NS
            if not short and fusion_kind(names) is None:
                break
            tail_ns = duration
            duration += finish - begin
            key = scope, track.graph, names
            if key not in self._sequences:
                self._sequences[key] = _Sequence()
            sequence = self._sequences[key]
            if uploaded and begin >= sequence.last:
                sequence.after_upload += 1
            sequence.add(begin, end, duration, tail_ns, short=short)
        track.tail.append(launch)
        if len(track.tail) == _MAX_LENGTH:
            track.tail.pop(0)

        # Bound cardinality on traces of generated kernels. Retain frequent and recent runs.
        if len(self._sequences) > _SEQUENCE_LIMIT * 2:
            ranked = sorted(self._sequences.items(), key=lambda it: (it[1].repeats, it[1].last))
            self._sequences = dict(ranked[-_SEQUENCE_LIMIT:])
            self._evicted = True

    def _repeated(self, *, fusion: bool = False) -> list[_Result]:
        candidates = []
        for key, sequence in self._sequences.items():
            seq = sequence if fusion else sequence.short_only or sequence
            if seq.repeats < _MIN_REPEATS:
                continue
            kind = fusion_kind(key[2]) if fusion else None
            if not fusion or kind is not None:
                candidates.append((key, seq, kind))
        # A long GEMM does not make its bias addition an expensive fusion target.
        candidates.sort(
            key=lambda it: (
                -it[1].tail_ns if it[2] == "epilogue" else -it[1].duration,
                -it[1].duration,
                -it[1].repeats,
                it[0][2],
            )
        )
        rows: list[_Result] = []
        selected: list[_Key] = []
        for (scope, graph, names), seq, kind in candidates:
            if any(s == scope and g == graph and _covered(names, n) for s, g, n in selected):
                continue
            selected.append((scope, graph, names))
            rows.append(
                {
                    "stream": scope[0],
                    **({"kind": kind} if kind is not None else {}),
                    **({"epilogue_us": seq.tail_ns / 1000} if kind == "epilogue" else {}),
                    **({"after_upload": seq.after_upload} if fusion and seq.after_upload else {}),
                    **self.stream_fields(*scope),
                    **({"graph_nodes": seq.repeats * len(names)} if graph[0] else {}),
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
        Fusion candidates also include longer kernels. Total time covers the whole chain.
        Epilogue time sums only the kernels after each matched matmul or convolution.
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
            "fusion_candidates": self._repeated(fusion=True),
            "sequence_limit_reached": self._evicted,
        }
