"""Warmed single-GPU evidence for a serving trial, separate from its timing rounds."""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING, Any

from hotkernel.profiling.geometry import valid_geometry
from hotkernel.profiling.labels import short_kernel_name
from hotkernel.profiling.patterns import fusion_kind
from hotkernel.profiling.timeline import read_timeline
from hotkernel.results import nonnegative

if TYPE_CHECKING:
    from pathlib import Path

Row = dict[str, Any]
_MAX_KERNELS = 5
_MAX_CHAINS = 3
_MIN_CHAIN_LENGTH = 2
_MAX_CHAIN_LENGTH = 4
_KERNEL_FIELDS = ("name", "calls", "total_ns", "time_pct", "avg_ns", "med_ns", "max_ns")
_CHAIN_FIELDS = ("kind", "stream", "kernels", "repeats", "total_us", "epilogue_us", "lane")
_FUSED_QK = re.compile(r"(?<![a-z])fused_?qk_?(?:rms)?norm_?rope", re.IGNORECASE)


def _kernel(row: Row) -> Row:
    kernel = {k: row[k] for k in _KERNEL_FIELDS}
    kernel["symbol"] = short_kernel_name(row["name"])
    if "geometry" in row:
        kernel["geometry"] = row["geometry"]
    return kernel


def read_profile(path: Path, output_digest: str) -> Row:
    """Retain full symbols, never events, host API arguments or private token IDs."""
    trace = read_timeline(str(path), device=None, limit=1)
    if "error" in trace:
        msg = f"Nsight Systems capture failed. {trace['error']}"
        raise ValueError(msg)
    kernels = trace["kernels"]
    if not kernels or kernels[0]["name"].startswith(("Unknown kernel", "Kernel #")):
        msg = "No named CUDA hotspot. Check Nsight child-process and graph-node tracing."
        raise ValueError(msg)
    timeline = trace["timeline"]
    patterns = timeline["patterns"]
    return {
        "output_sha256": output_digest,
        "device": trace["device"],
        "duration_us": timeline["duration_us"],
        "idle_us": timeline["idle_us"],
        "exposed_copy_us": patterns["exposed_copy_us"],
        "graph_nodes": patterns["graph_nodes"],
        "fused_qk_calls": sum(k["calls"] for k in kernels if _FUSED_QK.search(k["name"])),
        "short_calls": patterns["short_kernels"]["calls"],
        "launches": sum(k["calls"] for k in kernels),
        "total_gpu_time_ns": trace["total_gpu_time_ns"],
        "kernels": [_kernel(row) for row in kernels[:_MAX_KERNELS]],
        "sequence_limit_reached": patterns["sequence_limit_reached"],
        "fusion_candidates": [
            {k: row[k] for k in _CHAIN_FIELDS if k in row}
            for row in patterns["fusion_candidates"][:_MAX_CHAINS]
        ],
    }


def fusion_time_us(row: Row) -> float:
    """Rank the work targeted by fusion, excluding the matrix or convolution producer."""
    return float(row.get("epilogue_us", 0) if row["kind"] == "epilogue" else row["total_us"])


def _valid_chain(row: Row, total: int) -> bool:
    names = row["kernels"]
    return bool(
        isinstance(names, list)
        and _MIN_CHAIN_LENGTH <= len(names) <= _MAX_CHAIN_LENGTH
        and all(isinstance(n, str) and n.strip() for n in names)
        and row["kind"] is not None
        and row["kind"] == fusion_kind(tuple(names))
        and type(row["stream"]) is int
        and type(row["repeats"]) is int
        and row["repeats"] > 1
        and nonnegative(row["total_us"])
        and 0 < row["total_us"] <= total / 1000
        and (
            "epilogue_us" not in row
            or (
                row["kind"] == "epilogue"
                and nonnegative(row["epilogue_us"])
                and 0 < row["epilogue_us"] < row["total_us"]
            )
        )
    )


def valid_profile(row: Row) -> bool:
    """Bind saved evidence to its own forward pass before rebuilding advice."""
    p = row["nsight"]
    kernels, chains = p["kernels"], p["fusion_candidates"]
    total = p["total_gpu_time_ns"]
    if not (
        p["output_sha256"] == row["quality"]["output_sha256"][0]
        and all(
            type(p[k]) is int and p[k] >= 0
            for k in (
                "device",
                "launches",
                "graph_nodes",
                "fused_qk_calls",
                "short_calls",
                "total_gpu_time_ns",
            )
        )
        and total > 0
        and max(p["graph_nodes"], p["short_calls"], p["fused_qk_calls"]) <= p["launches"]
        and all(nonnegative(p[k]) for k in ("duration_us", "idle_us", "exposed_copy_us"))
        and p["duration_us"] > 0
        and p["idle_us"] + p["exposed_copy_us"] <= p["duration_us"] + 1e-6
        and isinstance(kernels, list)
        and 0 < len(kernels) <= _MAX_KERNELS
        and len({k["name"] for k in kernels}) == len(kernels)
        and sum(k["calls"] for k in kernels) <= p["launches"]
        and sum(k["total_ns"] for k in kernels) <= total
        and isinstance(chains, list)
        and len(chains) <= _MAX_CHAINS
        and isinstance(p["sequence_limit_reached"], bool)
        and all(_valid_chain(c, total) for c in chains)
    ):
        return False
    visible = sum(k["calls"] for k in kernels if _FUSED_QK.search(k["name"]))
    unseen = p["launches"] - sum(k["calls"] for k in kernels)
    if not visible <= p["fused_qk_calls"] <= visible + unseen:
        return False
    previous = total
    for k in kernels:
        if not (
            isinstance(k["name"], str)
            and k["name"].strip()
            and k["symbol"] == short_kernel_name(k["name"])
            and type(k["calls"]) is int
            and k["calls"] > 0
            and type(k["total_ns"]) is int
            and 0 < k["total_ns"] <= previous
            and 0 < k["med_ns"] <= k["max_ns"] <= k["total_ns"]
            and math.isclose(k["avg_ns"], k["total_ns"] / k["calls"])
            and k["time_pct"] == round(100 * k["total_ns"] / total, 3)
            and valid_geometry(k)
        ):
            return False
        previous = k["total_ns"]
    return len({k["geometry"]["sm_count"] for k in kernels if "geometry" in k}) <= 1


def trace_source(data: Row, trial: Row) -> Row:
    """Use the engine's control only when the candidate has no trace of its own."""
    if "nsight" in trial:
        return trial
    return next(
        (t for t in data["trials"] if t["engine"] == trial["engine"] and "nsight" in t), trial
    )


def kernel_comparison(control: Row, winner: Row) -> Row:
    """Compare launch counts by full symbol. Absence from the top five is inconclusive."""
    before, after = control["nsight"], winner["nsight"]
    top = before["kernels"][0]
    match = next((k for k in after["kernels"] if k["name"] == top["name"]), None)
    return {
        "control": control["name"],
        "candidate": winner["name"],
        "launches_before": before["launches"],
        "launches_after": after["launches"],
        "fused_qk_calls_before": before["fused_qk_calls"],
        "fused_qk_calls_after": after["fused_qk_calls"],
        "control_hotspot": short_kernel_name(top["name"]),
        "calls_before": top["calls"],
        "calls_after": match["calls"] if match else None,
    }
