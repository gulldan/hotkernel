"""Portable offline analysis for tokenized workloads and optional local engine captures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from hotkernel.results import read_json
from hotkernel.serving.measurement import agreement, measure
from hotkernel.serving.prefix import prefix_budget

if TYPE_CHECKING:
    from hotkernel.serving.plan import Workload

Result = dict[str, Any]
_MAX_CAPTURES = 32
_MIN_PASSES = 2
_MAX_GROUPS = 32
_MAX_LABEL = 64


def _labels(data: Result, names: tuple[str, ...]) -> None:
    for name in names:
        value = data[name]
        if not isinstance(value, str) or not value.strip() or not value.isprintable():
            msg = f"Expected a nonempty label for {name}."
            raise ValueError(msg)


def _protocol(data: Result, workload: Workload) -> Result:
    contract = data["protocol"]
    _labels(contract, ("model", "precision", "order", "replay"))
    cap = contract["concurrency"]
    seed = contract["seed"]
    if contract["workload_sha256"] != workload.digest:
        msg = "Workload SHA-256 mismatch. Use the original workload file unchanged."
        raise ValueError(msg)
    if (
        type(cap) is not int
        or not 1 <= cap <= len(workload.limits)
        or type(seed) is not int
        or seed < 0
        or not isinstance(data["runs"], list)
        or len(data["runs"]) < _MIN_PASSES
    ):
        msg = "Check concurrency, seed and number of passes (at least two)."
        raise ValueError(msg)
    return {
        **{key: contract[key] for key in ("model", "precision", "order", "replay", "seed")},
        "concurrency": cap,
        "repeats": len(data["runs"]),
        "gpu": data["gpu"],
    }


def _read(file: str) -> Result:
    data = read_json(Path(file).expanduser())
    _labels(data, ("name", "engine", "version", "gpu"))
    return data


def _runtime(raw: Result) -> Result:
    meta = raw.get("runtime", {})
    if not isinstance(meta, dict):
        msg = "Expected a runtime object."
        raise TypeError(msg)
    runtime: Result = {}
    for key in ("attention_backend", "python", "platform", "machine"):
        if meta.get(key) is not None:
            _labels(meta, (key,))
            runtime[key] = meta[key]
    if raw.get("torch") is not None:
        _labels(raw, ("torch",))
        runtime["torch"] = raw["torch"]
    for key in ("cache_enabled", "reset_per_pass"):
        if meta.get(key) is not None:
            if not isinstance(meta[key], bool):
                msg = f"Expected a boolean for {key}."
                raise TypeError(msg)
            runtime[key] = meta[key]
    if meta.get("block_size") is not None:
        runtime["block_size"] = meta["block_size"]
    return runtime


def _categories(workload: Workload) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for q in json.loads(workload.raw)["queries"]:
        label = q.get("category")
        if (
            not isinstance(label, str)
            or not label.strip()
            or not label.isprintable()
            or len(label) > _MAX_LABEL
        ):
            msg = "Each query needs a printable category of 1-64 characters for this breakdown."
            raise ValueError(msg)
        groups.setdefault(label, []).append(q["id"])
        if len(groups) > _MAX_GROUPS:
            msg = "Use at most 32 categories."
            raise ValueError(msg)
    return groups


def analyze(
    workload: Workload,
    captures: list[str] | None,
    sizes: list[int] | None,
    *,
    by_category: bool = False,
) -> Result:
    """Compare captures only when they describe the same run conditions."""
    if captures is not None and (not isinstance(captures, list) or len(captures) > _MAX_CAPTURES):
        msg = "Provide at most 32 local capture files."
        raise ValueError(msg)
    if by_category and (captures is None or not captures):
        msg = "Supply captures to compare answers by category."
        raise ValueError(msg)
    groups = _categories(workload) if by_category else {}
    rows: list[Result] = []
    protocol: Result = {}
    declared: Result = {}
    reference = None
    for file in captures or []:
        raw = _read(file)
        contract = _protocol(raw, workload)
        if not rows:
            protocol = contract
            declared = raw["protocol"]
        if protocol != contract or declared != raw["protocol"]:
            fields = [key for key in protocol if protocol[key] != contract[key]]
            mismatch = ", ".join(fields) or "additional protocol fields"
            msg = f"Capture {len(rows) + 1} differs from the reference in {mismatch}."
            raise ValueError(msg)
        if any(row["name"] == raw["name"] for row in rows):
            msg = "Use a distinct configuration name for each capture."
            raise ValueError(msg)
        stats, answers = measure(
            raw,
            workload,
            reference,
            repeats=protocol["repeats"],
            concurrency=protocol["concurrency"],
        )
        if reference is None:
            reference = answers
        if groups:
            stats["categories"] = [
                {"label": label, **agreement(ids, answers, reference)}
                for label, ids in groups.items()
            ]
        rate = stats["metrics"]["requests_per_second"]
        rows.append(
            {
                **stats,
                "name": raw["name"],
                "engine": raw["engine"],
                "version": raw["version"],
                "runtime": _runtime(raw),
                "settings": {},
                "status": "observed" if rows else "baseline",
                "reason": "Imported measurements only",
                "speedup": rate / rows[0]["metrics"]["requests_per_second"] if rows else 1.0,
            }
        )
    blocks = tuple(b for row in rows if (b := row["runtime"].get("block_size")) is not None)
    return {
        **protocol,
        "kind": "serving",
        "experiment": "analysis",
        "status": "observed",
        "selected": None,
        "requests": len(workload.limits),
        "workload_sha256": workload.digest,
        "prefix": prefix_budget(workload, sizes, blocks),
        "trials": rows,
    }
