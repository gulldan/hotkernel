"""Read saved Nsight reports: the nsys kernel summary and the ncu details page."""

from __future__ import annotations

import csv
import io
import re
from pathlib import Path
from typing import Any

from hotkernel.runtime import parsing


def short_kernel_name(name: str) -> str:
    """Shorten a demangled kernel name to the kernel's own identifier.

    'void at::native::elementwise_kernel<(int)128, ...>(int, T3)' -> 'elementwise_kernel';
    Triton names ('rmsnorm_fwd_kernel') come back unchanged.
    """
    junk = {"void", "std", "type", "enable_if", "internal", "anonymous", "namespace"}
    # identifiers (with namespaces) that open a template or call: the first non-junk one is
    # the kernel; cuBLAS names start with `std::enable_if<...>::type internal::gemvx::kernel<`.
    for cand in re.findall(r"((?:[A-Za-z_]\w*::)*[A-Za-z_]\w*)\s*[<(]", name):
        parts = str(cand).split("::")
        if parts[-1] in junk or parts[0] == "std":
            continue
        return "::".join(parts[-2:]) if parts[-1] == "kernel" and len(parts) > 1 else parts[-1]
    return name.strip()[:60]


def _top_kernels_nsys(p: Path, n: int) -> dict[str, Any]:
    """Parse `nsys stats --report cuda_gpu_kern_sum --format csv` output.

    Verified against nsys 2026.1.3:
    header 'Time (%),Total Time (ns),Instances,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name'
    preceded by free-text 'Generating SQLite...' / 'Processing ...' lines.
    """
    lines = p.read_text().splitlines()
    start = next(
        (i for i, line in enumerate(lines) if line.startswith(("Time (%)", '"Time (%)"'))), None
    )
    if start is None:
        return {"error": "could not find the nsys cuda_gpu_kern_sum header row", "head": lines[:5]}
    rows = list(csv.DictReader(io.StringIO("\n".join(lines[start:]))))
    out = []
    for r in rows[:n]:
        full = r.get("Name") or ""
        row = {
            "name": full[:160],
            "short_name": short_kernel_name(full),
            "time_pct": parsing.num(r.get("Time (%)")) or 0.0,
            "total_ns": parsing.num(r.get("Total Time (ns)")) or 0.0,
            "calls": int(parsing.num(r.get("Instances")) or 0),
            "avg_ns": parsing.num(r.get("Avg (ns)")) or 0.0,
        }
        for key, col in (
            ("med_ns", "Med (ns)"),
            ("min_ns", "Min (ns)"),
            ("max_ns", "Max (ns)"),
            ("std_ns", "StdDev (ns)"),
        ):
            v = parsing.num(r.get(col))
            if v is not None:
                row[key] = v
        out.append(row)
    total_ns = sum(parsing.num(r.get("Total Time (ns)")) or 0.0 for r in rows)
    return {
        "tool": "nsys",
        "source": str(p),
        "n_kernels_total": len(rows),
        "total_gpu_time_ns": total_ns,
        "kernels": out,
    }


# Metric names as printed by `ncu --import <rep> --csv --page details` for --set basic.
_NCU_METRICS = {
    "Duration": "duration",
    "Achieved Occupancy": "achieved_occupancy_pct",
    "Theoretical Occupancy": "theoretical_occupancy_pct",
    "DRAM Throughput": "dram_throughput_pct",
    "Memory Throughput": "memory_throughput_pct",
    "Compute (SM) Throughput": "sm_throughput_pct",
    "L1/TEX Cache Throughput": "l1_throughput_pct",
    "L2 Cache Throughput": "l2_throughput_pct",
    "Registers Per Thread": "registers_per_thread",
    "Static Shared Memory Per Block": "static_smem_per_block",
    "Dynamic Shared Memory Per Block": "dynamic_smem_per_block",
    "Waves Per SM": "waves_per_sm",
    "SM Frequency": "sm_frequency",
    "DRAM Frequency": "dram_frequency",
    "Elapsed Cycles": "elapsed_cycles",
}


_DURATION_TO_US = {
    "nsecond": 1e-3,
    "ns": 1e-3,
    "usecond": 1.0,
    "us": 1.0,
    "msecond": 1e3,
    "ms": 1e3,
    "second": 1e6,
    "s": 1e6,
}


# NVIDIA's speed-of-light rule: below 60% of peak on both memory and SM throughput means
# latency issues; above ~80% means close to that limit; in between, one is just more heavily
# used than the other.
_BOUND_PCT = 60


def _bound_hint(m: dict[str, Any]) -> str:
    """Name the more heavily used resource of a launch: the SMs or the busiest memory unit.

    Not DRAM alone: narrow accesses can saturate L2 or L1 while DRAM idles. Below 60% of peak
    on both the hint is latency; between 60% and ~80% it names the busier one, not a limit.
    """
    units = {k: m.get(f"{k.lower()}_throughput_pct") for k in ("DRAM", "L2", "L1")}
    unit, mem = max(((u, v) for u, v in units.items() if v is not None), key=lambda x: x[1])
    sm = m["sm_throughput_pct"]
    if max(mem, sm) < _BOUND_PCT:
        return f"latency (neither memory nor SM above {_BOUND_PCT}% of peak)"
    if mem < sm:
        return "compute"
    return "memory" if unit == "DRAM" else f"memory ({unit} {mem:.0f}%)"


def _top_kernels_ncu(p: Path, n: int) -> dict[str, Any]:
    """Parse the long-format CSV that `ncu --import <rep> --csv --page details` prints.

    One row per (kernel launch, metric) with columns ID, Kernel Name, Block Size, Grid Size,
    Section Name, Metric Name, Metric Unit, Metric Value. Written against the documented format
    and a synthetic fixture (tests/); not yet verified on hardware because ncu needs the
    performance-counter permission (ERR_NVGPUCTRPERM) that profile() reports.
    """
    lines = p.read_text().splitlines()
    start = next(
        (i for i, line in enumerate(lines) if '"Metric Name"' in line or "Metric Name" in line),
        None,
    )
    if start is None:
        return {
            "error": "could not find the ncu details CSV header (no 'Metric Name' column)",
            "head": lines[:5],
        }
    rows = list(csv.DictReader(io.StringIO("\n".join(lines[start:]))))
    launches: dict[str, dict[str, Any]] = {}
    for r in rows:
        lid = r.get("ID") or r.get("﻿ID") or ""
        full = r.get("Kernel Name") or ""
        k = launches.setdefault(
            lid,
            {
                "id": lid,
                "name": full[:160],
                "short_name": short_kernel_name(full),
                "block_size": r.get("Block Size"),
                "grid_size": r.get("Grid Size"),
                "device": r.get("Device"),
                "cc": r.get("CC"),
                "metrics": {},
            },
        )
        mname = (r.get("Metric Name") or "").strip()
        unit = (r.get("Metric Unit") or "").strip()
        val = parsing.num(r.get("Metric Value"))
        rule = (r.get("Rule Name") or "").strip()
        if rule and not mname:  # ncu's own advice rows: keep them, agents find them useful
            k.setdefault("hints", []).append(
                {
                    "rule": rule,
                    "type": r.get("Rule Type"),
                    "estimated_speedup_pct": parsing.num(r.get("Estimated Speedup")),
                    "text": (r.get("Rule Description") or "").strip()[:400],
                }
            )
            continue
        if not mname or val is None:
            continue
        key = _NCU_METRICS.get(mname)
        if key == "duration":
            k["duration_us"] = round(val * _DURATION_TO_US.get(unit, 1.0), 4)
        elif key is not None:
            k["metrics"][key] = val
            if unit and key not in (
                "dram_throughput_pct",
                "memory_throughput_pct",
                "sm_throughput_pct",
                "achieved_occupancy_pct",
                "theoretical_occupancy_pct",
                "l1_throughput_pct",
                "l2_throughput_pct",
            ):
                k["metrics"][key + "_unit"] = unit
    out = sorted(launches.values(), key=lambda k: -(k.get("duration_us") or 0.0))[:n]
    for k in out:
        m = k["metrics"]
        if m.get("dram_throughput_pct") is not None and m.get("sm_throughput_pct") is not None:
            k["bound_hint"] = _bound_hint(m)
    return {
        "tool": "ncu",
        "source": str(p),
        "n_launches": len(launches),
        "kernels": out,
        "hints_note": "`hints` are ncu's own rules with its estimated speedups; the estimates "
        "assume the named limiter is the only one and run high for "
        "memory-bound kernels (a 'partial last wave' rule can claim 30% on a "
        "kernel already at 85% of DRAM bandwidth). Treat them as leads, verify() "
        "decides.",
    }


def top_kernels(summary_csv: str, n: int = 10, tool: str = "nsys") -> dict[str, Any]:
    """Read a saved profile CSV (from profile()) and return the n heaviest kernels.

    tool='nsys': cuda_gpu_kern_sum CSV -> share of GPU time, calls, avg/med/min/max/std ns.
    tool='ncu': details CSV -> per-launch duration, achieved occupancy, DRAM / SM throughput %,
    registers per thread, and a memory/compute/latency hint.
    """
    p = Path(summary_csv)
    if not p.exists():
        return {"error": f"no such file: {summary_csv}"}
    if tool == "nsys":
        return _top_kernels_nsys(p, n)
    if tool == "ncu":
        return _top_kernels_ncu(p, n)
    return {"error": f"unknown tool '{tool}', use 'nsys' or 'ncu'"}
