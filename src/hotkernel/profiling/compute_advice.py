"""Choose a test for one measured Compute launch, without projecting model gains."""

from __future__ import annotations

import math
from typing import Any

from hotkernel.device import arch
from hotkernel.profiling.experiment import Experiment
from hotkernel.profiling.patterns import kernel_category
from hotkernel.profiling.reports import grid_shortfall, small_grid_candidate

Row = dict[str, Any]
Metrics = dict[str, float]
SCHEDULER_COUNTERS = (
    "eligible_warps_per_scheduler",
    "active_warps_per_scheduler",
    "issue_active_pct",
    "grid_blocks",
    "sm_count",
    "waves_per_sm",
    "shared_bytes_per_block",
    "registers_per_thread",
)
_NEAR_PEAK = 80
_LOW_ISSUE = 20
_DOMINANT_STALL = 30
_MAX_CONFLICTS = 10
_MIN_LOAD_BYTES = 16
_SECTOR_BYTES = 32
_LOW_OCCUPANCY = 60
_CLOSE_TO_CEILING = 0.75
_FULL = 100
_PROPORTIONS = (
    "sm_throughput_pct",
    "dram_throughput_pct",
    "memory_throughput_pct",
    "achieved_occupancy_pct",
    "theoretical_occupancy_pct",
    "tensor_pipe_pct",
    "issue_active_pct",
)
_MEMORY = {
    "matmul": "Try a tile order that reuses one input across neighboring output tiles.",
    "convolution": "Compare cuDNN plans for the same layout and check for extra conversions.",
    "pointwise": "If the producer feeds only this operation, test one pass without the temporary.",
    "normalization": "Try keeping a row on chip through the reduction and scaling steps.",
    "reduction": "Test a block reduction that stores fewer partial sums in global memory.",
}
_COMPUTE = {
    "matmul": "Compare cuBLASLt plans at the same shape, strides and accumulation precision.",
    "gemv": "Benchmark cuBLAS GEMV with the same matrix layout and vector strides.",
    "convolution": "Compare cuDNN engines at the same precision, layout and workspace limit.",
    "reduction": "Try warp reductions before combining partial sums across warps.",
    "normalization": "Check whether one reciprocal per row can replace repeated divisions.",
    "pointwise": "Inspect the generated instructions for repeated scalar work across elements.",
}
_STALLS = {
    "long_scoreboard": (
        "Inspect global load dependencies",
        "Find the load feeding the stalled instruction. Try issuing it before independent work.",
    ),
    "short_scoreboard": (
        "Check shared memory dependencies",
        "Locate the producer instruction and check bank conflicts before changing the layout.",
    ),
    "math_pipe_throttle": (
        "Check arithmetic pipeline pressure",
        "Find the busiest instruction type and test interleaving independent loads.",
    ),
    "mio_throttle": (
        "Inspect shared memory and special instructions",
        "Check which instructions queue up. Look for redundant shared loads or conversions.",
    ),
    "lg_throttle": (
        "Check local and global load pressure",
        "Inspect local array accesses and redundant global loads at the sampled instructions.",
    ),
    "barrier": (
        "Balance work before barriers",
        "Check for uneven work across warps before the hottest barrier.",
    ),
    "wait": (
        "Shorten dependency chains",
        "Test interleaving independent accumulations and check register usage.",
    ),
}


def _access(name: str, m: Metrics) -> Experiment | None:
    conflicts = m.get("bank_conflict_pct", 0)
    if conflicts > _MAX_CONFLICTS:
        return Experiment(
            "memory",
            "Reduce shared memory bank conflicts",
            f"{name} recorded {conflicts:g} conflicts per 100 shared memory wavefronts.",
            "Check the shared array stride. Try padding the leading dimension by one element.",
            "kernels",
            "Compare bank conflicts, resident blocks and step time. Check the output.",
        )
    used = m.get("load_bytes_per_sector", 0)
    if 0 < used < _MIN_LOAD_BYTES:
        return Experiment(
            "memory",
            "Check global load coalescing",
            f"{name} used {used:g} of {_SECTOR_BYTES} bytes per global load sector.",
            "Check the address stride across lanes. Map adjacent lanes to contiguous elements.",
            "kernels",
            "Compare bytes per sector and full step time with the same inputs and outputs.",
        )
    return None


def _throughput(name: str, category: str, m: Metrics) -> Experiment | None:
    dram, sm = m.get("dram_throughput_pct", 0), m.get("sm_throughput_pct", 0)
    tensor = m.get("tensor_pipe_pct", 0)
    if dram >= _NEAR_PEAK and dram >= max(sm, tensor):
        traffic = f" · {m['dram_bytes']:,.0f} bytes" if "dram_bytes" in m else ""
        return Experiment(
            "memory",
            "Reduce DRAM traffic",
            f"{name} reached {dram:g}% of peak DRAM throughput{traffic}.",
            _MEMORY.get(
                category, "Separate reads from writes and check for a redundant buffer pass."
            ),
            "kernels",
            "Check outputs and DRAM bytes per launch, then time the full step without profiling.",
        )
    if max(sm, tensor) >= _NEAR_PEAK:
        signal = (
            f"{tensor:g}% tensor pipe activity"
            if tensor >= _NEAR_PEAK
            else f"{sm:g}% of peak SM throughput"
        )
        return Experiment(
            "compute",
            "Compare compute implementations",
            f"{name} reached {signal}.",
            _COMPUTE.get(
                category, "Inspect the busiest SM pipeline and its instruction mix in Compute."
            ),
            "kernels",
            "Check numerical accuracy and time the full step at the same input shape.",
        )
    return None


def _matrix_plan(name: str, cc: object, m: Metrics) -> Experiment | None:
    """Use this launch's counters and target. The kernel name cannot establish its precision."""
    target = arch.cuda_arch(cc) if isinstance(cc, str) else None
    formats = arch.tensor_types(target)
    tensor, dram = m.get("tensor_pipe_pct"), m.get("dram_throughput_pct")
    if formats is None or "fp16" not in formats or tensor is None or dram is None:
        return None
    memory = ("memory_throughput_pct", "l1_throughput_pct", "l2_throughput_pct")
    if dram >= _NEAR_PEAK or any(m.get(key, 0) >= _NEAR_PEAK for key in memory):
        return None
    measured = {"sm": target, "tensor_pipe_pct": tensor, "dram_throughput_pct": dram}
    if tensor >= _NEAR_PEAK:
        evidence = f"{name} · {tensor:g}% tensor pipe activity · {dram:g}% of peak DRAM throughput."
        if "nvfp4" in formats:
            change = "For FP8 inputs, test a cuBLASLt NVFP4 plan with one scale per 16 values."
        elif "fp8" in formats:
            change = "For FP16 or BF16 inputs, test a cuBLASLt FP8 plan with per-tensor scales."
        elif "bf16" in formats:
            change = "For TF32 math, test BF16 inputs with FP32 accumulation in cuBLASLt."
        else:
            change = "For FP16 inputs, compare cuBLASLt tile sizes at fixed FP32 accumulation."
    elif tensor == 0 and m.get("sm_throughput_pct", 0) >= _NEAR_PEAK:
        measured["sm_throughput_pct"] = m["sm_throughput_pct"]
        evidence = (
            f"{name} · {m['sm_throughput_pct']:g}% of peak SM throughput · 0% tensor pipe activity."
        )
        mode = "TF32 math" if "tf32" in formats else "FP16 inputs"
        change = f"For FP32 inputs, test {mode} with FP32 accumulation in cuBLASLt."
    else:
        return None
    return Experiment(
        "compute",
        f"Compare matrix plans on {target}",
        evidence,
        change,
        "kernels",
        "Check backend support and output quality. Time the full step including conversions.",
        measurements=measured,
    )


def _occupancy(name: str, limiter: str, m: Metrics) -> Experiment | None:
    ceiling = m.get("theoretical_occupancy_pct", 0)
    actual = m.get("achieved_occupancy_pct", 0)
    if not 0 < _CLOSE_TO_CEILING * ceiling <= actual <= ceiling < _LOW_OCCUPANCY:
        return None
    resources = set(limiter.partition(" (")[0].split("/"))
    evidence = f"{name} reached {actual:g}% occupancy with a {ceiling:g}% ceiling."
    if resources == {"registers"}:
        if regs := m.get("registers_per_thread", 0):
            evidence += f" {regs:g} registers per thread."
        title = "Test a lower register footprint"
        if m.get("local_sectors", 0) > 0:
            change = "Check whether local traffic comes from spills or arrays. Try less unrolling."
        else:
            change = "Try a smaller tile or less unrolling. Check the compiler report for spills."
    elif resources == {"shared_mem"}:
        title = "Reduce shared memory per block"
        change = "Try a smaller shared tile or one fewer pipeline stage. Check load latency."
    elif resources == {"registers", "shared_mem"}:
        title = "Test a smaller tile"
        change = (
            "Registers and shared memory both cap residency. Test a tile that uses less of both."
        )
    else:
        return None
    return Experiment(
        "occupancy",
        title,
        evidence,
        change,
        "kernels",
        "Check outputs, resident blocks, local memory traffic and full step time.",
    )


def scheduler_metrics(row: Row) -> Metrics:
    """Keep only measured numeric scheduler and launch counters in compact results."""
    metrics = row.get("metrics", {})
    return {
        k: v
        for k in SCHEDULER_COUNTERS
        if isinstance((v := metrics.get(k)), int | float)
        and not isinstance(v, bool)
        and 0 <= v < math.inf
    }


def _scheduler(name: str, row: Row, m: Metrics) -> Experiment | None:
    """Suggest controlled tests when schedulers rarely have a warp ready to issue."""
    eligible = m.get("eligible_warps_per_scheduler", 1)
    issue = m.get("issue_active_pct", _FULL)
    if eligible >= 1 or issue >= _LOW_ISSUE or eligible > m.get("active_warps_per_scheduler", 1):
        return None
    stalls = row.get("top_stalls")
    if not stalls or not _DOMINANT_STALL <= stalls[0]["share_pct"] <= _FULL:
        return None
    reason = stalls[0]["reason"]
    if reason == "long_scoreboard":
        evidence = f"{name} waits on L1TEX dependencies, including global or local loads."
        title = "Overlap loads with computation"
        change = (
            "Trace the load dependency. In tiled loops, test asynchronous prefetch and one "
            "fewer pipeline stage separately."
        )
    elif reason == "barrier":
        evidence = f"{name} · barriers account for {stalls[0]['share_pct']:g}% of recorded stalls."
        title = "Narrow the synchronization scope"
        change = (
            "Check which warps exchange values. Test warp-local shuffles for warp-local data "
            "and keep barriers across warps."
        )
        if gap := grid_shortfall(m):
            evidence += f" At least {gap} SMs get no block of this grid."
            change += " Separately test smaller independent output tiles at fixed reduction order."
    else:
        return None
    return Experiment(
        "stalls",
        title,
        evidence,
        change,
        "kernels",
        "Compare stalls per issue and spills. Require identical outputs and time unprofiled steps.",
        measurements={
            **scheduler_metrics(row),
            "top_stall": stalls[0],
        },
    )


def _stall(name: str, row: Row) -> Experiment | None:
    stalls = row.get("top_stalls")
    if not stalls:
        return None
    reason, share = stalls[0]["reason"], stalls[0]["share_pct"]
    advice = _STALLS.get(reason)
    if not advice or not _DOMINANT_STALL <= share <= _FULL:
        return None
    return Experiment(
        "stalls",
        advice[0],
        f"{name} · {reason.replace('_', ' ')} accounted for {share:g}% of stall cycles.",
        advice[1],
        "instructions",
        "Use source counters to locate stalls. Check output accuracy and full step time.",
    )


def _measure(name: str, problem: str, request: str) -> Experiment:
    return Experiment(
        "measure",
        "Check the launch counters",
        f"{name} · {problem}.",
        request,
        "kernels",
        "Use Systems to check its call count and share of a full step.",
    )


def _followup(name: str, m: Metrics) -> Experiment:
    if 0 < m.get("waves_per_sm", 0) < 1 and not {"grid_blocks", "sm_count"} <= m.keys():
        return _measure(
            name,
            "a partial wave can still occupy every SM",
            "Collect launch__grid_size and launch__sm_count to check blocks per SM.",
        )
    if "dram_throughput_pct" not in m:
        return _measure(
            name,
            "DRAM throughput was not recorded",
            "Collect SM and DRAM throughput separately. Cache activity cannot establish DRAM use.",
        )
    if "sm_throughput_pct" not in m:
        return _measure(
            name,
            "SM throughput was not recorded",
            "Collect SM throughput and issue activity for this launch after warmup.",
        )
    return Experiment(
        "measure",
        "Check the cost of this launch in context",
        f"The available counters do not isolate one limit for {name}.",
        "Check call count and overlap in Systems before tuning this kernel.",
        "kernels",
        "If it dominates the step, collect instruction samples with ncu_source=True.",
    )


def compute_advice(row: Row) -> Experiment:
    """Prefer specific access or resource evidence over generic occupancy tuning."""
    name = row["label"]
    if row.get("id") is not None:
        name += f" #{row['id']}"
    metrics = {
        key: value
        for key, value in row.get("metrics", {}).items()
        if isinstance(value, int | float) and not isinstance(value, bool) and 0 <= value < math.inf
    }
    if any(metrics.get(k, 0) > _FULL for k in _PROPORTIONS):
        return _measure(
            name,
            "a reported percentage exceeds 100%",
            "Check metric units and repeat the capture with the same inputs.",
        )
    if not row.get("duration_us"):
        return _measure(
            name,
            "no positive replay duration",
            "Collect gpu__time_duration.sum before ranking launches by time.",
        )
    if access := _access(name, metrics):
        return access
    if small_grid_candidate(metrics):
        blocks, sms = metrics["grid_blocks"], metrics["sm_count"]
        return Experiment(
            "grid",
            "Test more independent blocks",
            f"{name} launched {blocks:g} blocks for {sms:g} SMs.",
            "Try smaller independent output tiles. Splitting a reduction adds a merge "
            "and can change rounding.",
            "kernels",
            "Check identical outputs and time the full step at fixed work including any merge.",
            measurements={"grid_blocks": blocks, "sm_count": sms},
        )
    category = kernel_category(row["name"])
    if category == "matmul" and "gemv" in row["name"].lower():
        category = "gemv"
    plan = _matrix_plan(name, row.get("cc"), metrics) if category == "matmul" else None
    if not plan and (throughput := _throughput(name, category, metrics)):
        return throughput
    limiter = row.get("occupancy_limiter")
    return (
        _scheduler(name, row, metrics)
        or _occupancy(name, limiter if isinstance(limiter, str) else "", metrics)
        or _stall(name, row)
        or plan
        or _followup(name, metrics)
    )


def compute_experiments(rows: list[Row]) -> list[Experiment]:
    """Include a distinct scheduler test for another launch of the same kernel and target."""
    first = rows[0]
    lead = compute_advice(first)
    if lead.kind != "stalls" or lead.measurements is None:
        return [lead]
    for row in rows[1:]:
        if any(row.get(k) != first.get(k) for k in ("name", "device", "cc", "process_id")):
            continue
        candidate = compute_advice(row)
        if (
            candidate.kind == "stalls"
            and candidate.measurements is not None
            and candidate.title != lead.title
        ):
            return [lead, candidate]
    return [lead]
