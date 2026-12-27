"""Compare recorded transfer volumes without treating them as model timings."""

from __future__ import annotations

import math
from typing import Any

from hotkernel.profiling.transfer_advice import DOWNLOADS, UPLOADS

Result = dict[str, Any]
_KIB = 1024
_DIRECTIONS = (("CPU → GPU", UPLOADS), ("GPU → CPU", DOWNLOADS))


def _amount(size: int) -> str:
    amount = float(size)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if amount < _KIB or unit == "TiB":
            break
        amount /= _KIB
    value = f"{amount:,.2f}".rstrip("0").rstrip(".")
    return f"{value} {unit}"


def _timing(transfers: Result, aliases: tuple[str, ...]) -> Result:
    timings = transfers.get("timings")
    if not isinstance(timings, dict):
        return {}
    # Overlapping intervals from different copy groups cannot be summed.
    rows = [timings[key] for key in aliases if key in timings]
    if len(rows) != 1 or not isinstance(rows[0], dict):
        return {}
    active, exposed = rows[0].get("active_us"), rows[0].get("exposed_us")
    if (
        type(active) in (int, float)
        and type(exposed) in (int, float)
        and 0 <= exposed <= active < math.inf
    ):
        return {"active_us": active, "exposed_us": exposed}
    return {}


def _totals(profile: Result, aliases: tuple[str, ...]) -> tuple[set[int | None], Result] | None:
    transfers = profile.get("memory_transfers")
    if not isinstance(transfers, dict) or not isinstance(transfers.get("copies"), list):
        return None
    devices: set[int | None] = set()
    directions = set()
    size = count = 0
    for row in transfers["copies"]:
        if not isinstance(row, dict) or row.get("direction") not in aliases:
            continue
        n, volume = row.get("events"), row.get("bytes")
        if type(n) is not int or n <= 0 or type(volume) is not int or volume < 0:
            # A clipped endpoint invalidates the total for this direction only.
            return None
        device = row.get("device_id", profile.get("device"))
        if device is not None and type(device) is not int:
            return None
        devices.add(device)
        directions.add(row["direction"])
        count += n
        size += volume
    if not count:
        return None
    result = {"bytes": size, "events": count, "avg_bytes": size / count}
    if len(directions) == 1 and len(devices) == 1:
        result.update(_timing(transfers, aliases))
    return devices, result


def compare_copies(before: Result, after: Result) -> list[Result]:
    """Compare directions observed on the same devices, using bytes per recorded copy."""
    if any(profile.get("tool", "nsys") != "nsys" for profile in (before, after)):
        return []
    rows = []
    for direction, aliases in _DIRECTIONS:
        left, right = _totals(before, aliases), _totals(after, aliases)
        if left is None or right is None or left[0] != right[0]:
            continue
        a, b = left[1], right[1]
        n, m = a["events"], b["events"]
        counts = (
            f"copies changed {n:,} → {m:,}"
            if n != m
            else f"{n:,} {'copy' if n == 1 else 'copies'} each"
        )
        volume = f"{_amount(a['bytes'])} → {_amount(b['bytes'])}"
        rows.append(
            {
                "direction": direction,
                "before": a,
                "after": b,
                "delta_bytes": b["bytes"] - a["bytes"],
                "summary": f"{direction}  {volume} · {counts}",
            }
        )
    return rows
