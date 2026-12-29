"""Launch geometry from Nsight Systems. A grid is not a measurement of occupancy."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import sqlite3

FIELDS = ("gridX", "gridY", "gridZ", "blockX", "blockY", "blockZ", "greenContextId")
_AXES = 3
_MAX_LAYOUTS = 4096
Row = dict[str, Any]


def _positive(value: object) -> bool:
    return type(value) is int and value > 0


def multiprocessors(db: sqlite3.Connection, device: int) -> int | None:
    """Ignore missing and ambiguous device metadata, including remapped ordinals."""
    columns = {r[1] for r in db.execute("PRAGMA table_info(TARGET_INFO_GPU)")}
    if not {"id", "smCount"} <= columns:
        return None
    query = "SELECT smCount FROM TARGET_INFO_GPU WHERE id = :device"
    if "cuDevice" in columns:
        query += " AND cuDevice = :device"
    rows = db.execute(query, {"device": device}).fetchmany(2)
    return int(rows[0][0]) if len(rows) == 1 and _positive(rows[0][0]) else None


@dataclass
class _Count:
    calls: int = 0
    ns: int = 0

    def add(self, ns: int) -> None:
        self.calls += 1
        self.ns += ns


def _hottest(layouts: dict[tuple[int, ...], _Count]) -> Row:
    shape = min(layouts, key=lambda s: (-layouts[s].ns, s))
    return {
        "grid": list(shape[:_AXES]),
        "block": list(shape[_AXES:]),
        "calls": layouts[shape].calls,
        "total_ns": layouts[shape].ns,
    }


@dataclass
class Launches:
    """Track the costliest layout and the share of grids smaller than the GPU per symbol."""

    sm_count: int
    _layouts: dict[str, dict[tuple[int, ...], _Count]] = field(default_factory=dict)
    _size: int = 0

    def add(self, name: str, fields: list[Any], ns: int) -> None:
        """Add a clipped launch only if all six dimensions are known."""
        # A green context can have fewer SMs than the parent device.
        if self._size > _MAX_LAYOUTS or fields[-1] not in (None, 0):
            return
        shape = tuple(fields[:-1])
        if not all(map(_positive, shape)):
            return
        layouts = self._layouts.setdefault(name, {})
        if shape not in layouts:
            self._size += 1
            layouts[shape] = _Count()
        layouts[shape].add(ns)

    def attach(self, kernels: list[Row]) -> None:
        """Omit evidence when a trace has exceeded the distinct layout budget."""
        if self._size > _MAX_LAYOUTS:
            return
        for kernel in kernels:
            layouts = self._layouts.get(kernel["name"])
            if layouts is None:
                continue
            small = {s: v for s, v in layouts.items() if math.prod(s[:_AXES]) < self.sm_count}
            hot = _hottest(layouts)
            info: Row = {
                "sm_count": self.sm_count,
                "measured_calls": sum(v.calls for v in layouts.values()),
                "measured_ns": sum(v.ns for v in layouts.values()),
                "small_grid_calls": sum(v.calls for v in small.values()),
                "small_grid_ns": sum(v.ns for v in small.values()),
                "hottest": hot,
            }
            if small and math.prod(hot["grid"]) >= self.sm_count:
                info["hottest_small_grid"] = _hottest(small)
            kernel["geometry"] = info


def _subset(calls: int, ns: int, total_calls: int, total_ns: int) -> bool:
    return (
        0 <= calls <= total_calls
        and calls <= ns <= total_ns - (total_calls - calls)
        and (calls == 0) == (ns == 0)
        and (calls == total_calls) == (ns == total_ns)
    )


def _layout(row: Row) -> bool:
    return (
        isinstance(row, dict)
        and _positive(row.get("calls"))
        and _positive(row.get("total_ns"))
        and all(
            isinstance(dims, list) and len(dims) == _AXES and all(map(_positive, dims))
            for dims in (row.get("grid"), row.get("block"))
        )
    )


def valid_geometry(kernel: Row) -> bool:
    """Check clipped, summed durations and that the hottest layout fits its grid class."""
    if "geometry" not in kernel:
        return True
    g = kernel["geometry"]
    if not isinstance(g, dict) or not _layout(hot := g.get("hottest")):
        return False
    calls, ns = g.get("measured_calls"), g.get("measured_ns")
    small, time = g.get("small_grid_calls"), g.get("small_grid_ns")
    if not (
        _positive(g.get("sm_count"))
        and _positive(calls)
        and _positive(ns)
        and _positive(kernel.get("calls"))
        and _positive(kernel.get("total_ns"))
        and type(small) is int
        and type(time) is int
        and _subset(calls, ns, kernel["calls"], kernel["total_ns"])
        and _subset(small, time, calls, ns)
    ):
        return False
    if math.prod(hot["grid"]) < g["sm_count"]:
        return "hottest_small_grid" not in g and _subset(hot["calls"], hot["total_ns"], small, time)
    fits = _subset(hot["calls"], hot["total_ns"], calls - small, ns - time)
    if not fits or small == 0:
        return fits and "hottest_small_grid" not in g
    target = g.get("hottest_small_grid")
    return bool(
        _layout(target)
        and math.prod(target["grid"]) < g["sm_count"]
        and target["total_ns"] <= hot["total_ns"]
        and _subset(target["calls"], target["total_ns"], small, time)
    )
