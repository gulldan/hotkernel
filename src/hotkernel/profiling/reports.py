"""Read saved Nsight reports: nsys kernel summaries, and the ncu details, raw and source pages."""

from __future__ import annotations

import csv
import heapq
import math
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

from hotkernel.profiling.instructions import NON_STALL_REASONS, hot_instructions
from hotkernel.profiling.labels import short_kernel_name
from hotkernel.runtime import parsing

if TYPE_CHECKING:
    from collections.abc import Iterator

__all__ = [
    "TIMED_RANGE",
    "grid_shortfall",
    "hot_instructions",
    "memory_share",
    "ncu_details_kernels",
    "ncu_raw_kernels",
    "short_kernel_name",
    "small_grid_candidate",
    "timed_kernels",
    "top_kernels",
]

_Row = dict[str, str]
_Result = dict[str, Any]
_LaunchKey = tuple[str, str, str, str]
TIMED_RANGE = "hotkernel:timed"


def _header(reader: Iterator[list[str]]) -> tuple[str, list[str]]:
    """Identify the first Nsight table after any profiler messages."""
    for record in reader:
        fields = [cell.strip().lstrip("\ufeff") for cell in record]
        columns = set(fields)
        if {"ID", "Kernel Name"} <= columns:
            if {"Metric Name", "Metric Value"} <= columns:
                return "details", fields
            if any("__" in field for field in fields):
                return "raw", fields
        if {"NVTX Range", "Kern Inst", "Total Time (ns)", "Kernel Name"} <= columns:
            return "nvtx", fields
        if {"Name", "Instances", "Total Time (ns)"} <= columns:
            return "nsys", fields
    msg = "No Nsight Compute metrics or Systems kernel summary header found."
    raise ValueError(msg)


_ADVICE_COLUMNS = [
    "Metric Name",
    "Metric Unit",
    "Metric Value",
    "Rule Name",
    "Rule Type",
    "Rule Description",
    "Estimated Speedup Type",
    "Estimated Speedup",
]


def _records(reader: Iterator[list[str]], fields: list[str], *, compute: bool) -> Iterator[_Row]:
    if len(set(fields)) != len(fields):
        msg = "Duplicate column in Nsight CSV header."
        raise ValueError(msg)
    has_rules = compute and fields[-len(_ADVICE_COLUMNS) :] == _ADVICE_COLUMNS
    for number, record in enumerate(reader, 1):
        if not record:
            if compute:
                continue
            break  # nsys stats separates tables with a blank line
        if record[0].startswith("==") or record == fields:
            continue
        # Nsight Compute 2026.4 ends metric rows at an empty Rule Name.
        if (
            has_rules
            and len(record) == len(fields) - 4
            and record[-4].strip()
            and record[-2].strip()
            and not record[-1]
        ):
            record.extend([""] * 4)
        if len(record) != len(fields):
            msg = f"CSV record {number} has {len(record)} fields, expected {len(fields)}."
            raise ValueError(msg)
        yield dict(zip(fields, record, strict=True))


def _stat(row: _Row, field: str) -> float:
    value = parsing.num(row.get(field))
    if value is None or not math.isfinite(value) or value < 0:
        msg = f"Invalid or missing {field} in Systems summary."
        raise ValueError(msg)
    return value


def _nsys_kernels(rows: Iterator[_Row], n: int, scope: str | None) -> _Result:
    name, calls = ("Kernel Name", "Kern Inst") if scope is not None else ("Name", "Instances")
    total = instances = 0.0
    count = 0

    def measured() -> Iterator[_Result]:
        nonlocal total, instances, count
        for row in rows:
            if scope is not None and row["NVTX Range"].strip().removeprefix(":") != scope:
                continue
            ns, launches = _stat(row, "Total Time (ns)"), _stat(row, calls)
            if not row[name].strip() or launches != int(launches) or launches < 1:
                msg = "Expected a kernel name and a positive integer launch count."
                raise ValueError(msg)
            total += ns
            count += 1
            if scope is not None and row.get("NVTX Inst", "").strip():
                instances = max(instances, _stat(row, "NVTX Inst"))
            yield _nsys_row(row, row[name], ns, int(launches))

    out = heapq.nlargest(n, measured(), key=lambda k: k["total_ns"])
    result: _Result = {"n_kernels_total": count, "total_gpu_time_ns": total, "kernels": out}
    if scope is not None:
        if not count:
            msg = f"No {scope} range in the NVTX kernel summary."
            raise ValueError(msg)
        result.update(range=scope, range_instances=round(instances))
    for kernel in out:
        if "time_pct" not in kernel:
            kernel["time_pct"] = round(100 * kernel["total_ns"] / total, 1) if total else 0.0
    return result


def _nsys_row(row: _Row, name: str, ns: float, calls: int) -> _Result:
    result = {
        "name": name,
        "short_name": short_kernel_name(name),
        "total_ns": ns,
        "calls": calls,
        "avg_ns": ns / calls,
    }
    for field, key in (
        ("Time (%)", "time_pct"),
        ("Avg (ns)", "avg_ns"),
        ("Med (ns)", "med_ns"),
        ("Min (ns)", "min_ns"),
        ("Max (ns)", "max_ns"),
        ("StdDev (ns)", "std_ns"),
    ):
        if row.get(field, "").strip() not in ("", "-", "N/A"):
            result[key] = _stat(row, field)
    return result


def timed_kernels(nvtx_csv: str, n: int, range_name: str) -> _Result | None:
    """Read an optional nvtx_kern_sum table from a live capture."""
    result = _read_csv(nvtx_csv, n, "nvtx", range_name=range_name)
    if "error" in result:
        return None
    return {k: v for k, v in result.items() if k not in ("tool", "source")}


# Metric names as printed by `ncu --import <rep> --csv --page details` for --set basic.
_NCU_METRICS = {
    "Duration": "duration",
    "Achieved Occupancy": "achieved_occupancy_pct",
    "Theoretical Occupancy": "theoretical_occupancy_pct",
    "Eligible Warps Per Scheduler": "eligible_warps_per_scheduler",
    "Active Warps Per Scheduler": "active_warps_per_scheduler",
    "DRAM Throughput": "dram_throughput_pct",
    "Memory Throughput": "memory_throughput_pct",
    "Compute (SM) Throughput": "sm_throughput_pct",
    "L1/TEX Cache Throughput": "l1_throughput_pct",
    "L2 Cache Throughput": "l2_throughput_pct",
    "Registers Per Thread": "registers_per_thread",
    "Static Shared Memory Per Block": "static_smem_per_block",
    "Dynamic Shared Memory Per Block": "dynamic_smem_per_block",
    "Grid Size": "grid_blocks",
    "# SMs": "sm_count",
    "Waves Per SM": "waves_per_sm",
    "SM Frequency": "sm_frequency",
    "DRAM Frequency": "dram_frequency",
    "Elapsed Cycles": "elapsed_cycles",
}


_DURATION_TO_US = {
    "nanosecond": 1e-3,
    "nsecond": 1e-3,
    "ns": 1e-3,
    "microsecond": 1.0,
    "μsecond": 1.0,
    "usecond": 1.0,
    "us": 1.0,
    "μs": 1.0,
    "millisecond": 1e3,
    "msecond": 1e3,
    "ms": 1e3,
    "second": 1e6,
    "s": 1e6,
}
_BYTE_UNITS = {
    suffix: factor
    for prefix, factor in (
        ("", 1),
        ("k", 1e3),
        ("m", 1e6),
        ("g", 1e9),
        ("t", 1e12),
        ("ki", 1024),
        ("mi", 1024**2),
        ("gi", 1024**3),
        ("ti", 1024**4),
    )
    for suffix in (prefix + "byte", prefix + "bytes", prefix + "b")
}
_FREQUENCY_TO_MHZ = {
    "hz": 1e-6,
    "khz": 1e-3,
    "mhz": 1,
    "ghz": 1e3,
    "cycle/second": 1e-6,
    "cycle/usecond": 1,
    "cycle/nsecond": 1e3,
}


_WARP_METRICS = {
    "smsp__warps_eligible.avg.per_cycle_active": "eligible_warps_per_scheduler",
    "smsp__warps_active.avg.per_cycle_active": "active_warps_per_scheduler",
}


def _ncu_scale(name: str, u: str) -> float | None:
    if name in ("gpu__time_duration.sum", "Duration"):
        return _DURATION_TO_US.get(u or ("us" if name == "Duration" else "ns"))
    if name.startswith("dram__bytes") and name.endswith(".sum"):
        return _BYTE_UNITS.get(u or "byte")
    if name == "launch__shared_mem_per_block_allocated":
        return _BYTE_UNITS.get(u.removesuffix("/block") or "byte")
    if name == "smsp__cycles_elapsed.avg.per_second":
        return _FREQUENCY_TO_MHZ.get(u or "hz")
    if u and name.startswith("l1tex__") and name.endswith(".sum"):
        return {"k": 1e3, "m": 1e6, "g": 1e9}.get(u[0], 1.0)
    return 1.0


def _ncu_value(name: str, cell: str | None, unit: str | None) -> float | None:
    """Convert both CSV layouts to µs, bytes and MHz before computing derived metrics."""
    value = parsing.num(cell)
    if value is None or not math.isfinite(value):
        return None
    u = (unit or "").strip().casefold()
    if name in ("Grid Size", "launch__grid_size", "# SMs", "launch__sm_count"):
        units = ("", "sm") if name in ("# SMs", "launch__sm_count") else ("", "block")
        return value if u in units and value > 0 and value % 1 == 0 else None
    if ".pct" in name and u not in ("", "%", "percent"):
        return None
    if name in _WARP_METRICS or _NCU_METRICS.get(name) in _WARP_METRICS.values():
        return value if value >= 0 and u in ("", "warp", "warps", "warp/scheduler") else None
    if name in ("Waves Per SM", "launch__waves_per_multiprocessor"):
        return value if value >= 0 and u in ("", "wave", "waves") else None
    scale = _ncu_scale(name, u)
    return value * scale if scale is not None and math.isfinite(value * scale) else None


def _launch(row: dict[str, str]) -> dict[str, Any]:
    full = row.get("Kernel Name") or ""
    return {
        "id": row["ID"].strip(),
        "process_id": row.get("Process ID"),
        "name": full,
        "short_name": short_kernel_name(full),
        "block_size": row.get("Block Size"),
        "grid_size": row.get("Grid Size"),
        "device": row.get("Device"),
        "cc": row.get("CC"),
        "metrics": {},
    }


# NVIDIA's speed-of-light rule (the SOLBottleneck rule in ncu's sections/SpeedOfLight.py): at
# 80% of peak or more on memory or SM, close to that limit; below 60% on both, latency issues;
# otherwise balanced when the two are within 10 points, else one is just more heavily used.
_NEAR_LIMIT_PCT = 80
_LATENCY_PCT = 60
_BALANCED_POINTS = 10


_MEASURED = "of the measured bandwidth"
_SHARE_UNKNOWN = (
    "unknown: ncu has no DRAM metrics on this device and the memory share is unknown, so low "
    "L1/L2 throughput does not mean latency (see memory_share_source)"
)


def _dram_blind(m: dict[str, Any]) -> bool:
    """No DRAM throughput and no measured memory share: ncu's memory % covers L1 and L2 only."""
    return "dram_throughput_pct" not in m and m.get("memory_share_measured_pct") is None


def memory_share(
    duration_us: float | None, min_bytes: float | None, measured_gbs: float | None
) -> dict[str, Any]:
    """Return memory_share_measured_pct: min_bytes over ncu's duration_us, in % of measured_gbs.

    For launches without DRAM metrics. measured_gbs is calibrate()'s reference for the target's
    traffic, the one bench() and verify() use; memory_share_source says where the number came
    from, or why it is unknown.
    """
    if min_bytes is None or min_bytes <= 0:
        why = "no min_bytes (profile() reads it from a hotkernel target's JSON line)"
    elif measured_gbs is None:
        why = "calibrate() has not measured this GPU"
    elif duration_us is None or duration_us <= 0:
        why = "ncu reported no duration"
    else:
        gbs = min_bytes / duration_us / 1e3
        return {
            "memory_share_measured_pct": round(100 * gbs / measured_gbs, 1),
            "memory_share_source": f"min_bytes / ncu duration_us = {gbs:.1f} GB/s, against "
            f"calibrate()'s {measured_gbs} GB/s. ncu replays the kernel alone: above 100% means "
            "part of min_bytes stayed in L2 (writes not yet written back when it ended, or warm "
            "data with ncu_cache_control='none'); verify()'s share_of_measured_gbs is the "
            "steady-state number",
        }
    return {"memory_share_measured_pct": None, "memory_share_source": f"unknown: {why}"}


def _share_without_dram(
    m: dict[str, Any], duration_us: float | None, min_bytes: float | None, gbs: float | None
) -> None:
    """Add memory_share() to a launch's metrics if it has no DRAM throughput, which decides."""
    if "dram_throughput_pct" not in m:
        m.update(memory_share(duration_us, min_bytes, gbs))


def _bound_hint(m: dict[str, Any]) -> str | None:
    """Name the more heavily used resource of a launch: the SMs or the busiest memory unit.

    Not DRAM alone: narrow accesses can saturate L2 or L1 while DRAM idles. Without DRAM
    metrics, memory_share_measured_pct stands in for DRAM; without it either, the hint never
    says latency. None without SM and memory throughputs.
    """
    units = [(u, m.get(f"{u.lower()}_throughput_pct")) for u in ("DRAM", "L2", "L1")]
    if "dram_throughput_pct" not in m:
        units.append((_MEASURED, m.get("memory_share_measured_pct")))
    present = [(u, v) for u, v in units if v is not None]
    sm = m.get("sm_throughput_pct")
    if sm is None or not present:
        return None
    unit, mem = max(present, key=lambda x: x[1])
    if mem < sm:
        busier = "compute"
    elif unit == "DRAM":
        busier = "memory"
    elif unit == _MEASURED:
        busier = f"memory ({mem:.0f}% {unit})"
    else:
        busier = f"memory ({unit} {mem:.0f}%)"
    if max(mem, sm) >= _NEAR_LIMIT_PCT:
        return f"{busier}, close to the limit (>= {_NEAR_LIMIT_PCT}% of peak)"
    if max(mem, sm) < _LATENCY_PCT:
        if _dram_blind(m):
            return _SHARE_UNKNOWN
        return f"latency (neither memory nor SM above {_LATENCY_PCT}% of peak)"
    if abs(mem - sm) < _BALANCED_POINTS:
        return f"balanced (memory {mem:.0f}% and SM {sm:.0f}%, within {_BALANCED_POINTS} points)"
    return busier


def _section_metric(k: dict[str, Any], name: str, unit: str, value: float) -> None:
    key = _NCU_METRICS.get(name)
    if key is None or (key.endswith("_pct") and unit.casefold() not in ("", "%", "percent")):
        return
    if key == "duration":
        k["duration_us"] = round(value, 4)
        return
    k["metrics"][key] = value
    if unit and not key.endswith("_pct"):
        k["metrics"][key + "_unit"] = unit


def ncu_details_kernels(
    details_csv: str, n: int, min_bytes: float | None = None, measured_gbs: float | None = None
) -> dict[str, Any]:
    """Parse the long-format CSV that `ncu --import <rep> --csv --page details` prints.

    One row per (kernel launch, metric) with columns ID, Kernel Name, Block Size, Grid Size,
    Section Name, Metric Name, Metric Unit, Metric Value. min_bytes and measured_gbs give each
    launch without DRAM metrics memory_share(), which bound_hint reads instead of DRAM.
    """
    return _read_csv(details_csv, n, "details", calibration=(min_bytes, measured_gbs))


def _details(
    rows: Iterator[_Row], min_bytes: float | None, measured_gbs: float | None
) -> Iterator[_Result]:
    launches: dict[_LaunchKey, dict[str, Any]] = {}
    counters: dict[_LaunchKey, dict[str, float]] = {}
    for r in rows:
        lid = (r.get("Process ID") or "", r["ID"].strip(), r.get("Device") or "", r.get("CC") or "")
        if lid not in launches:
            launches[lid] = _launch(r)
        k = launches[lid]
        mname = (r.get("Metric Name") or "").strip()
        unit = (r.get("Metric Unit") or "").strip()
        val = _ncu_value(mname, r.get("Metric Value"), unit)
        rule = (r.get("Rule Name") or "").strip()
        if rule and not mname:  # ncu's own advice rows: keep them, agents find them useful
            k.setdefault("hints", []).append(
                {
                    "rule": rule,
                    "type": r.get("Rule Type"),
                    "estimated_speedup_pct": _ncu_value(
                        "Estimated Speedup", r.get("Estimated Speedup"), "%"
                    ),
                    "text": (r.get("Rule Description") or "").strip()[:400],
                }
            )
            continue
        if not mname or val is None:
            continue
        if "__" in mname:
            counters.setdefault(lid, {})[mname] = val
        else:
            _section_metric(k, mname, unit, val)
    for lid, k in launches.items():
        _populate_launch(k, counters.get(lid), min_bytes, measured_gbs)
        yield k


# Exact metric names in `ncu --import <rep> --csv --page raw --print-units base` (Nsight Compute
# 2025.3.1: a header row of metric names, a row of units, then one row per launch).
_RAW_METRICS = {
    **_WARP_METRICS,
    "sm__throughput.avg.pct_of_peak_sustained_elapsed": "sm_throughput_pct",
    "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed": "memory_throughput_pct",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed": "dram_throughput_pct",
    "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed": "dram_throughput_pct",
    "lts__throughput.avg.pct_of_peak_sustained_elapsed": "l2_throughput_pct",
    "l1tex__throughput.avg.pct_of_peak_sustained_active": "l1_throughput_pct",
    "smsp__issue_active.avg.pct_of_peak_sustained_active": "issue_active_pct",
    "sm__warps_active.avg.pct_of_peak_sustained_active": "achieved_occupancy_pct",
    "sm__maximum_warps_per_active_cycle_pct": "theoretical_occupancy_pct",
    "launch__registers_per_thread": "registers_per_thread",
    "launch__shared_mem_per_block_allocated": "shared_bytes_per_block",
    "launch__block_size": "threads_per_block",
    "launch__grid_size": "grid_blocks",
    "launch__sm_count": "sm_count",
    "launch__waves_per_multiprocessor": "waves_per_sm",
    "lts__t_sector_hit_rate.pct": "l2_hit_rate_pct",
    "smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.ratio": "load_bytes_per_sector",
}
_STALL = re.compile(r"smsp__average_warps_issue_stalled_(\w+)_per_issue_active\.ratio")
_LOCAL = (
    "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum",
    "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum",
)
_PEAK_PCTS = (
    "sm_throughput_pct",
    "memory_throughput_pct",
    "dram_throughput_pct",
    "l2_throughput_pct",
    "l1_throughput_pct",
    "issue_active_pct",
    "tensor_pipe_pct",
)
# Compute Triage Guide thresholds (Nsight Compute docs, decisions 1-7).
_FULL_PCT = 100
_WARP = 32
_LOW_OCCUPANCY_PCT = 60
_STARVED_ISSUE_PCT = 20
_DOMINANT_STALL_PCT = 30
_MIN_BYTES_PER_SECTOR = 16
_SECTORS_PER_REQUEST_32BIT = 4  # the ideal for 32-bit loads; 8 for 64-bit, 16 for 128-bit
_SECTORS_PER_REQUEST_128BIT = 16
_MAX_BANK_CONFLICT_PCT = 10
_MAX_OVER_IDEAL = 2
_NEXT = {
    None: "state min_bytes in the target and run calibrate(), so memory_share_measured_pct can "
    "tell memory-bound from latency-limited; verify()'s share_of_measured_gbs says the same",
    "1": "try smaller independent output tiles. Splitting a reduction adds a merge and can "
    "change rounding",
    "3": "latency-limited: remove what keeps warps from issuing (top stall, occupancy limiter)",
    "4": "compute-heavy: find the limiting pipeline",
    "5": "memory-heavy: find the memory mechanism that dominates",
    "4+5": "balanced: both the compute work and the memory traffic must shrink",
    "7": "close to the hardware limit: change the algorithm or use a tuned library",
}


def _first(v: dict[str, float], *names: str) -> float | None:
    return next((v[name] for name in names if name in v), None)


def grid_shortfall(m: dict[str, Any]) -> int:
    """Count SMs that cannot get a block of this grid, irrespective of other work."""
    blocks, sms = m.get("grid_blocks", 0), m.get("sm_count", 0)
    if 0 < blocks < sms and blocks % 1 == sms % 1 == 0 and m.get("waves_per_sm", 0) < 1:
        return int(sms - blocks)
    return 0


def small_grid_candidate(m: dict[str, Any]) -> bool:
    """Consider more blocks only for a short grid without a measured peak bottleneck."""
    if not grid_shortfall(m):
        return False
    activity = max(m.get("sm_throughput_pct", 0), m.get("memory_throughput_pct", 0))
    if activity < _LATENCY_PCT and _dram_blind(m):
        return False
    return all(
        (m.get(key) or 0) < _NEAR_LIMIT_PCT for key in (*_PEAK_PCTS, "memory_share_measured_pct")
    )


def _launch_checks(m: dict[str, Any]) -> list[str]:
    """Triage decisions 0 and 1: values out of range, a grid or block too small for the GPU."""
    checks = [
        f"0: {key} {m[key]:.1f}% is outside 0-100%: check how the metrics were collected"
        for key in _PEAK_PCTS
        if key in m and not 0 <= m[key] <= _FULL_PCT
    ]
    waves = m.get("waves_per_sm")
    blocks, sms = m.get("grid_blocks"), m.get("sm_count")
    if waves is not None and 0 < waves < 1:
        coverage = f"{blocks:g} blocks for {sms:g} SMs" if blocks and sms else "SM coverage unknown"
        checks.append(f"1: waves_per_sm {waves:g} < 1: partial resident wave, {coverage}")
    elif blocks and sms and blocks < sms:
        checks.append(f"1: {blocks:g} blocks for {sms:g} SMs")
    threads = m.get("threads_per_block")
    if threads and threads % _WARP:
        checks.append(f"1: {threads:.0f} threads per block is not a multiple of {_WARP}")
    return checks


def _issue_checks(
    m: dict[str, Any], stalls: list[dict[str, Any]], limiter: str | None
) -> list[str]:
    """Triage decisions 2-4: issue starvation, a dominant stall, occupancy, the tensor pipe."""
    checks = []
    issue, tensor = m.get("issue_active_pct"), m.get("tensor_pipe_pct")
    if (
        issue is not None
        and issue < _STARVED_ISSUE_PCT
        and tensor is not None
        and tensor < _LATENCY_PCT
    ):
        checks.append(f"2: issue active {issue:.0f}% < {_STARVED_ISSUE_PCT}%: severe starvation")
    if (eligible := m.get("eligible_warps_per_scheduler")) is not None:
        checks.append(f"2: {eligible:g} eligible warps per scheduler per active cycle")
    if stalls and stalls[0]["share_pct"] > _DOMINANT_STALL_PCT:
        checks.append(
            f"3: {stalls[0]['reason']} is {stalls[0]['share_pct']:.0f}% of stall cycles "
            f"among recorded reasons (> ~{_DOMINANT_STALL_PCT}%): inspect its source"
        )
    theoretical = m.get("theoretical_occupancy_pct")
    if limiter is not None and theoretical is not None and theoretical < _FULL_PCT:
        checks.append(f"3: theoretical occupancy {theoretical:.0f}%, limited by {limiter}")
    if tensor is not None and tensor >= _LATENCY_PCT:
        level = "the binding limit" if tensor >= _NEAR_LIMIT_PCT else "high pressure"
        checks.append(f"4: tensor pipe {tensor:.0f}%: {level}")
    return checks


def _memory_checks(m: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Triage decision 5: the access-pattern checks that found something to fix, and notes.

    Bytes per sector judges coalescing whatever the load width (0 when there are no global
    loads); without it (older ncu) sectors per request only proves it above 16, the ideal for
    128-bit loads.
    """
    checks: list[str] = []
    notes: list[str] = []
    per_sector, per_request = m.get("load_bytes_per_sector"), m.get("sectors_per_request")
    if per_sector:  # 0 means the kernel made no global loads
        if per_sector < _MIN_BYTES_PER_SECTOR:
            checks.append(
                f"5: global loads use {per_sector:.1f} of 32 bytes per sector "
                f"(< ~{_MIN_BYTES_PER_SECTOR}): uncoalesced or strided"
            )
    elif per_request is not None and per_request > _SECTORS_PER_REQUEST_128BIT:
        checks.append(
            f"5: {per_request:.1f} sectors per global load request "
            f"(> {_SECTORS_PER_REQUEST_128BIT}, the ideal even for 128-bit loads): uncoalesced"
        )
    elif per_request is not None and per_request > _SECTORS_PER_REQUEST_32BIT:
        notes.append(
            f"5: {per_request:.1f} sectors per global load request (> "
            f"{_SECTORS_PER_REQUEST_32BIT}): uncoalesced if the loads are 32-bit; 8 is ideal "
            "for 64-bit, 16 for 128-bit"
        )
    conflicts = m.get("bank_conflict_pct")
    if conflicts is not None and conflicts > _MAX_BANK_CONFLICT_PCT:
        checks.append(
            f"5: bank conflicts are {conflicts:.0f}% of shared-memory wavefronts "
            f"(> ~{_MAX_BANK_CONFLICT_PCT}%): pad or remap the shared index"
        )
    if m.get("local_sectors"):
        checks.append(f"5: {m['local_sectors']:.0f} local-memory sectors: spills or a local array")
    ratio = m.get("traffic_ratio")
    if ratio is not None and ratio >= _MAX_OVER_IDEAL:
        checks.append(
            f"5: DRAM moved {ratio:.1f}x min_bytes (actual over ideal >= ~{_MAX_OVER_IDEAL}x): "
            "tile order, L2 reuse or coalescing"
        )
    return checks, notes


def _triage(m: dict[str, Any], stalls: list[dict[str, Any]], limiter: str | None) -> dict[str, Any]:
    """Walk NVIDIA's Compute Triage Guide for one launch: its checks, thresholds and decision.

    Decision 1 needs fewer blocks than SMs and no stronger resource or access evidence.
    A wave spans all resident blocks, potentially several per SM. Decisions 3, 4, 5 and 4+5
    follow the SM-vs-memory split. Decision 7 needs a near-limit counter and no access fix.
    Decision 6 (source lines) is profile(ncu_source=True).
    Without DRAM metrics, ncu's memory % covers L1 and L2 only: memory_share_measured_pct joins
    it, and without that share a launch below 60% gets no decision rather than 3.
    """
    checks = _launch_checks(m)
    sm, mem = m.get("sm_throughput_pct"), m.get("memory_throughput_pct")
    if sm is None or mem is None:
        return {"decision": None, "checks": checks}
    share = m.get("memory_share_measured_pct")
    measured = ""
    if "dram_throughput_pct" not in m and share is not None and share > mem:
        mem, measured = share, f" ({_MEASURED}, no DRAM metrics)"
    high = max(sm, mem)
    occupancy = m.get("achieved_occupancy_pct")
    if occupancy is not None and occupancy < _LOW_OCCUPANCY_PCT and high < _NEAR_LIMIT_PCT:
        checks.append(
            f"1: achieved occupancy {occupancy:.0f}% < {_LOW_OCCUPANCY_PCT}% (fine if tensor "
            "cores dominate)"
        )
    decision: str | None
    if high < _LATENCY_PCT and _dram_blind(m):
        decision, regime = None, "L1/L2 only and no memory share: memory-bound or latency, unknown"
    elif high < _LATENCY_PCT:
        decision, regime = "3", f"both < {_LATENCY_PCT}%: latency-limited"
    elif abs(sm - mem) < _BALANCED_POINTS:
        decision, regime = "4+5", f"within {_BALANCED_POINTS} points: balanced"
    else:
        decision, regime = ("4", "compute-heavy") if sm > mem else ("5", "memory-heavy")
    near = f", >= {_NEAR_LIMIT_PCT}%: near the limit" if high >= _NEAR_LIMIT_PCT else ""
    checks.append(f"2: SM {sm:.0f}% vs memory {mem:.0f}%{measured}: {regime}{near}")
    checks += _issue_checks(m, stalls, limiter)
    fixes, notes = _memory_checks(m)
    checks += fixes + notes
    if high >= _NEAR_LIMIT_PCT and not fixes:
        decision = "7"
    elif not fixes and small_grid_candidate(m):
        decision = "1"
    return {"decision": decision, "next": _NEXT[decision], "checks": checks}


def _top_stalls(v: dict[str, float]) -> list[dict[str, Any]]:
    """Return the three largest warp stall reasons, in warps stalled per issued instruction."""
    found = ((g[1], x) for name, x in v.items() if (g := _STALL.fullmatch(name)))
    stalls = {reason: x for reason, x in found if reason not in NON_STALL_REASONS and x > 0}
    total = sum(stalls.values())
    return [
        {"reason": reason, "warps_per_issue": round(x, 2), "share_pct": round(100 * x / total, 1)}
        for reason, x in sorted(stalls.items(), key=lambda kv: -kv[1])[:3]
        if total
    ]


def _limiter(v: dict[str, float]) -> str | None:
    """Name the resource that caps resident blocks per SM: the lowest launch__occupancy_limit_*."""
    limits = {
        name.removeprefix("launch__occupancy_limit_"): x
        for name, x in v.items()
        if name.startswith("launch__occupancy_limit_")
    }
    if not limits:
        return None
    low = min(limits.values())
    resources = "/".join(k for k, x in limits.items() if x == low)
    return f"{resources} ({low:.0f} {'block' if low == 1 else 'blocks'} per SM)"


def _memory_counters(m: dict[str, Any], v: dict[str, float], min_bytes: float | None) -> None:
    """Derive rates only when the export contains both numerator and denominator."""
    sectors = v.get("l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum")
    requests = v.get("l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum")
    if sectors is not None and requests is not None and requests > 0:
        m["sectors_per_request"] = round(sectors / requests, 2)
    conflicts = v.get("l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum")
    wavefronts = v.get("l1tex__data_pipe_lsu_wavefronts_mem_shared.sum")
    if conflicts is not None and wavefronts is not None and wavefronts > 0:
        m["bank_conflict_pct"] = round(100 * conflicts / wavefronts, 1)
    if all(name in v for name in _LOCAL):
        m["local_sectors"] = sum(v[name] for name in _LOCAL)
    read = _first(v, "dram__bytes_read.sum", "dram__bytes_op_read.sum")
    write = _first(v, "dram__bytes_write.sum", "dram__bytes_op_write.sum")
    if read is not None:
        m["dram_read_bytes"] = read
    if write is not None:
        m["dram_write_bytes"] = write
    total = v.get("dram__bytes.sum")
    if total is None and read is not None and write is not None:
        total = read + write
    if total is not None:
        m["dram_bytes"] = total
        if min_bytes is not None and min_bytes > 0:
            m["traffic_ratio"] = round(total / min_bytes, 2)


def _populate_launch(
    k: dict[str, Any],
    counters: dict[str, float] | None,
    min_bytes: float | None,
    measured_gbs: float | None,
) -> None:
    """Merge named counters and section metrics before inferring a bottleneck."""
    v = counters or {}
    m = k["metrics"]
    m.update({key: v[name] for name, key in _RAW_METRICS.items() if name in v})
    # The tensor pipes ncu collected for this GPU (tensor, its sub-pipes, tc): the busiest one.
    tensor = [
        x
        for name, x in v.items()
        if name.startswith(("sm__pipe_tensor", "sm__pipe_tc"))
        and name.endswith("_cycles_active.avg.pct_of_peak_sustained_elapsed")
    ]
    if tensor:
        m["tensor_pipe_pct"] = max(tensor)
    _memory_counters(m, v, min_bytes)
    if "gpu__time_duration.sum" in v:
        k["duration_us"] = round(v["gpu__time_duration.sum"], 4)
    if "smsp__cycles_elapsed.avg.per_second" in v:
        k["sm_frequency_mhz"] = round(v["smsp__cycles_elapsed.avg.per_second"])
    _share_without_dram(m, k.get("duration_us"), min_bytes, measured_gbs)
    # With a custom metric list, low DRAM traffic alone cannot rule out saturated caches.
    has_memory = (
        "memory_throughput_pct" in m or {"l1_throughput_pct", "l2_throughput_pct"} <= m.keys()
    )
    if (counters is None or has_memory) and (hint := _bound_hint(m)) is not None:
        k["bound_hint"] = hint
    if counters is not None:
        top, limiter = _top_stalls(v), _limiter(v)
        k.update(top_stalls=top, occupancy_limiter=limiter, triage=_triage(m, top, limiter))


def ncu_raw_kernels(
    raw_csv: str, n: int, min_bytes: float | None = None, measured_gbs: float | None = None
) -> dict[str, Any]:
    """Parse ncu's raw page (metric names, units, launches) into Compute Triage results.

    min_bytes, when the profiled command was a hotkernel target, gives traffic_ratio =
    dram_bytes / min_bytes per launch and, with measured_gbs, memory_share() for a launch
    without DRAM metrics; both mean most when one call of the target is one kernel.
    """
    return _read_csv(raw_csv, n, "raw", calibration=(min_bytes, measured_gbs))


def _raw(
    rows: Iterator[_Row], units: _Row, min_bytes: float | None, measured_gbs: float | None
) -> Iterator[_Result]:
    for row in rows:
        k = _launch(row)
        counters = {
            name: x
            for name, cell in row.items()
            if "__" in name and (x := _ncu_value(name, cell, units.get(name))) is not None
        }
        _populate_launch(k, counters, min_bytes, measured_gbs)
        yield k


def _launch_rows(rows: Iterator[_Row], units: _Row | None) -> Iterator[_Row]:
    for row in rows:
        if units is not None and not row["ID"].strip() and not row["Kernel Name"].strip():
            units.update({k: v.strip() for k, v in row.items() if v.strip()})
            continue
        if not row["ID"].strip().isdigit() or not row["Kernel Name"].strip():
            msg = "Expected a numeric launch ID and kernel name in Compute CSV."
            raise ValueError(msg)
        yield row


def _compute_table(launches: Iterator[_Result], n: int, *, details: bool) -> _Result:
    count = 0

    def duration(launch: _Result) -> float:
        nonlocal count
        count += 1
        return float(launch.get("duration_us", -1))

    top = heapq.nlargest(n, launches, key=duration)
    result: _Result = {"n_launches": count, "kernels": top}
    if details:
        result["hints_note"] = (
            "Nsight estimates assume a single limiter and may overstate gains. "
            "Check actual runtime with verify()."
        )
    return result


def _read_csv(
    path: str,
    n: int,
    expected: str,
    *,
    range_name: str = TIMED_RANGE,
    calibration: tuple[float | None, float | None] = (None, None),
) -> _Result:
    if type(n) is not int or n < 1:
        return {"error": "Expected a positive kernel count."}
    try:
        with Path(path).open(encoding="utf-8-sig", newline="") as file:
            reader = csv.reader(file, skipinitialspace=True, strict=True)
            layout, fields = _header(reader)
            compute = layout in ("raw", "details")
            tool = "ncu" if compute else "nsys"
            if expected not in ("auto", layout) and not (compute and expected == "ncu"):
                return {"error": f"Expected {expected} CSV, found {layout}."}
            units: _Row = {}
            if layout == "raw":
                for i, field in enumerate(fields):
                    if match := re.fullmatch(r"(.+?)\s*\[([^]]+)\]", field):
                        fields[i] = match[1]
                        units[match[1]] = match[2]
            rows = _records(reader, fields, compute=compute)
            if compute:
                rows = _launch_rows(rows, units if layout == "raw" else None)
                launches = (
                    _raw(rows, units, *calibration)
                    if layout == "raw"
                    else _details(rows, *calibration)
                )
                result = _compute_table(launches, n, details=layout == "details")
            else:
                result = _nsys_kernels(rows, n, range_name if layout == "nvtx" else None)
    except (OSError, ValueError, csv.Error, OverflowError) as exc:
        return {"error": f"Cannot read Nsight CSV: {exc}"}
    if not result["kernels"]:
        return {"error": "Nsight CSV has a header but no kernel records."}
    return {"tool": tool, "source": str(path), **result}


def top_kernels(summary_csv: str, n: int = 10, tool: str = "nsys") -> dict[str, Any]:
    """Read a saved profile CSV (from profile()) and return the n heaviest kernels.

    tool='auto': recognize Compute, Systems or the hotkernel:timed NVTX kernel summary.
    tool='nsys': cuda_gpu_kern_sum CSV -> share of GPU time, calls, avg/med/min/max/std ns.
    tool='ncu': a details CSV (profile's default) -> per-launch duration, occupancy, DRAM / SM
    throughput %, registers per thread, a bound_hint and ncu's rule hints; a raw CSV
    (ncu_triage) -> the same launch fields plus top stalls, issue active, DRAM bytes, L2 hit
    rate, sectors per request, bank conflicts, local sectors, tensor pipe, occupancy limiter
    and the Compute Triage decision (traffic_ratio needs profile(), which knows min_bytes).
    """
    if tool not in ("auto", "nsys", "ncu"):
        return {"error": f"unknown tool '{tool}', use 'auto', 'nsys' or 'ncu'"}
    return _read_csv(summary_csv, n, tool)
