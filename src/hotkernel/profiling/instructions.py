"""Stream Nsight Compute source pages and annotate instructions with sampled stalls."""

from __future__ import annotations

import csv
import heapq
import math
from itertools import groupby
from pathlib import Path
from typing import TYPE_CHECKING, Any

from hotkernel.profiling.labels import short_kernel_name
from hotkernel.runtime import parsing

if TYPE_CHECKING:
    from collections.abc import Iterator

_Row = dict[str, str]
_Result = dict[str, Any]
NON_STALL_REASONS = ("selected", "not_selected")
_NOT_ISSUED = " (Not Issued)"
_STALL_SAMPLES = "Warp Stall Sampling (Not-issued Samples)"
_SassRow = tuple[str, int, _Row]


def _samples(cell: str) -> int | None:
    if cell.strip().lower() in ("", "-", "n/a", "[n/a]"):
        return None
    value = parsing.num(cell)
    if value is None or not math.isfinite(value) or value < 0 or value != int(value):
        msg = "Invalid SASS sample count."
        raise ValueError(msg)
    return int(value)


def _sass_rows(reader: Iterator[list[str]]) -> Iterator[_SassRow]:
    """Keep the first launch per full kernel name, resetting the header at every boundary."""
    seen: set[str] = set()
    name = ""
    header: list[str] = []
    for row in reader:
        if not row or row[0].startswith("=="):
            continue
        if row[0] == "Kernel Name":
            header = []
            name = row[1].strip() if len(row) > 1 else ""
            if name in seen:
                name = ""
            elif name:
                seen.add(name)
        elif name and row[0] == "Address":
            if "Source" not in row or _STALL_SAMPLES not in row:
                msg = "SASS header lacks source or stall samples. Capture with SourceCounters."
                raise ValueError(msg)
            header = row
        elif name and header and row[0].strip() not in ("", "-", "..."):
            record = dict(zip(header, row, strict=True))
            samples = _samples(record[_STALL_SAMPLES])
            if samples is not None:
                yield name, samples, record


def _annotate(path: Path, kernels: list[_Result]) -> None:
    """Match selected addresses within the same function, preserving quoted newlines."""
    selected = {
        (group["name"], inst["address"]): inst
        for group in kernels
        for inst in group["instructions"]
    }
    if not selected or not path.is_file():
        return
    filename = function = line = ""
    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.reader(file, strict=True):
            match row:
                case ["File Path", source_path, *_]:
                    filename, function, line = Path(source_path).name, "", ""
                case ["Function Name" | "Kernel Name", name, *_]:
                    function, line = name.strip(), ""
                case [_]:
                    function = line = ""
                case [number, source, *_] if number:
                    line = (
                        f"{filename}:{number} {source.strip()}"
                        if number.isdigit() and filename
                        else ""
                    )
                case ["", _, address, *_] if line:
                    target = selected.pop((function, address.strip()), None)
                    if target is not None:
                        target["line"] = line
                    if not selected:
                        break
                case _:
                    continue


def _hot(row: _Row, samples: int, total: int) -> _Result:
    reasons = {
        key.removeprefix("stall_").removesuffix(_NOT_ISSUED): count
        for key, value in row.items()
        if key.startswith("stall_")
        and key.endswith(_NOT_ISSUED)
        and (count := _samples(value)) is not None
        and count > 0
    }
    for issuing in NON_STALL_REASONS:
        reasons.pop(issuing, None)
    item: _Result = {
        "address": row["Address"].strip(),
        "sass": row["Source"].strip(),
        "stall_samples": samples,
        "share_pct": round(100 * samples / total, 1),
    }
    if reasons:
        reason = max(reasons, key=reasons.__getitem__)
        item.update(top_stall=reason, top_stall_pct=round(100 * reasons[reason] / samples))
    return item


def _rank_instructions(name: str, rows: Iterator[_SassRow], n: int) -> _Result:
    total = 0

    def sampled() -> Iterator[_SassRow]:
        nonlocal total
        for row in rows:
            if row[1]:
                total += row[1]
                yield row

    top = heapq.nlargest(n, sampled(), key=lambda row: row[1])
    return {
        "name": name,
        "kernel": short_kernel_name(name),
        "stall_samples": total,
        "instructions": [_hot(row, samples, total) for _, samples, row in top],
    }


def hot_instructions(sass_csv: str, lines_csv: str, n: int = 10) -> list[_Result]:
    """Rank SASS stalls per kernel, annotating the top n from the optional CUDA source page.

    The denominator includes all not-issued samples in the first launch of that kernel.
    Remaining launches do not contribute to either the ranking or its denominator.
    """
    if type(n) is not int or n < 1:
        msg = "Expected a positive instruction count."
        raise ValueError(msg)
    with Path(sass_csv).open(encoding="utf-8-sig", newline="") as file:
        rows = _sass_rows(csv.reader(file, strict=True))
        kernels = [
            _rank_instructions(name, group, n)
            for name, group in groupby(rows, key=lambda row: row[0])
        ]
    _annotate(Path(lines_csv), kernels)
    return kernels
