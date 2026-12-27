"""Which GPUs are in this machine, which one a workload runs on, and its state for the record."""

from __future__ import annotations

import csv
import io
import os
import sys
from typing import Any

from hotkernel.device import arch, driver, specs
from hotkernel.runtime import interpreter, parsing, process

# NVML's nvmlClocksEventReason* bits, which nvidia-smi prints as clocks_event_reasons.active;
# 0x200 and 0x400 are the board_limit and reliability reasons that driver 615 adds.
_REASONS = {
    0x1: "gpu_idle",
    0x2: "applications_clocks_setting",
    0x4: "sw_power_cap",
    0x8: "hw_slowdown",
    0x10: "sync_boost",
    0x20: "sw_thermal_slowdown",
    0x40: "hw_thermal_slowdown",
    0x80: "hw_power_brake_slowdown",
    0x100: "display_clock_setting",
    0x200: "board_limit",
    0x400: "reliability",
}
_COUNTERS = (
    "sw_power_cap",
    "sync_boost",
    "sw_thermal_slowdown",
    "hw_thermal_slowdown",
    "hw_power_brake_slowdown",
)
_STATE_QUERY = (
    "uuid,name,driver_version,power.limit,clocks.sm,power.draw,temperature.gpu,"
    "persistence_mode,clocks_event_reasons.active,"
    + ",".join(f"clocks_event_reasons_counters.{c}" for c in _COUNTERS)
)
_APPS_QUERY = "gpu_uuid,pid,used_memory,process_name"  # the name last: it may hold commas


def gpu_info() -> dict[str, Any]:
    """Identify the GPU(s) in this machine via nvidia-smi and the CUDA driver.

    nvidia-smi gives name, driver, memory, power limit, compute capability (as an SM target)
    and max SM clock. The driver adds the SM count, clocks and bus width, the bandwidth and FP32
    peaks that follow from them, and the limits a kernel's tile has to fit: opt-in shared memory
    per block, shared memory and registers per SM, registers per block, threads per SM and L2.
    tensor_types lists the types the SM's tensor cores run natively, each with its accumulate
    types (int4 stops at sm_89: later targets accept it but ptxas emulates it with int8).
    precision_plan lists the default model experiments for this SM. Workload backends and
    quality checks determine which ones actually work. Known cards also get a roofline entry.
    """
    q = "name,driver_version,memory.total,power.limit,compute_cap,clocks.max.sm,uuid"
    r = process.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"])
    if "error" in r or r["returncode"] != 0:
        return {"error": "nvidia-smi failed", "detail": r}
    facts = {f["uuid"]: f for f in driver.device_facts()}
    gpus_out = []
    for row in csv.reader(io.StringIO(r["stdout"].strip())):
        if len(row) < len(q.split(",")) - 1:  # uuid, the last field, may be missing
            continue
        name, sm = row[0].strip(), arch.cuda_arch(row[4])
        uuid = row[6].strip() if row[6:] else None
        spec = specs.lookup(name)
        fact = facts.get(uuid or "", {})
        gpus_out.append(
            {
                "name": name,
                "driver": row[1].strip(),
                "memory_mib": parsing.num(row[2]),
                "power_limit_w": parsing.num(row[3]),
                "compute_cap": row[4].strip(),
                "sm": sm,
                "max_sm_clock_mhz": parsing.num(row[5]),
                "uuid": uuid,
                **{k: v for k, v in fact.items() if k != "uuid"},
                "derived_peaks": driver.derived_peaks({**fact, "sm": sm}) if fact else None,
                "tensor_types": arch.tensor_types(sm),
                "precision_plan": arch.precision_plan(sm),
                "roofline_entry": spec.as_dict() if spec else None,
            }
        )
    return {"gpus": gpus_out, "platform": sys.platform}


def workload_device() -> dict[str, Any]:
    """Return the gpu_info() row of the device the user's torch runs on, or an error."""
    cards = gpu_info().get("gpus", [])
    masked = "CUDA_VISIBLE_DEVICES" in os.environ
    if len(cards) == 1 and cards[0].get("sm") and not masked:
        return cards[0]
    # CUDA ordinals can be reordered by the driver and by CUDA_VISIBLE_DEVICES.
    py = interpreter.python_or_error()
    if isinstance(py, str):
        probe = (
            "import json, torch; "
            "p = torch.cuda.get_device_properties(torch.cuda.current_device()); "
            "print(json.dumps({'name': p.name, 'sm': f'sm_{p.major}{p.minor}', "
            "'uuid': f'GPU-{p.uuid}'}))"
        )
        run = process.run([py, "-c", probe], timeout=30)
        if run.get("returncode") == 0:
            device = parsing.last_json_line(run["stdout"])
            if device is not None and device.get("name") and device.get("sm"):
                uuid = device.get("uuid")
                return next((c for c in cards if uuid and c.get("uuid") == uuid), device)
    if len(cards) == 1 and not masked:
        return cards[0]
    return {"error": "Cannot identify the active CUDA device. Pass arch='sm_...' or a GPU name."}


def nvidia_smi_state(gpu: str | None = None, gpu_uuid: str | None = None) -> dict[str, Any]:
    """Read what a LEADERBOARD row has to cite from nvidia-smi.

    Card, driver, power limit, and the clock/temperature at the moment of the measurement.
    """
    q = "name,driver_version,power.limit,clocks.sm,temperature.gpu,uuid,compute_cap"
    r = process.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"], timeout=30)
    unknown = {"gpu": gpu, "driver": None, "power_limit_w": None}
    if "error" in r or r["returncode"] != 0:
        return unknown
    rows = [
        [c.strip() for c in row]
        for row in csv.reader(io.StringIO(r["stdout"]))
        if len(row) >= len(q.split(","))
    ]
    if gpu_uuid is not None and gpu_uuid != "":
        wanted = gpu_uuid.lower().removeprefix("gpu-")
        rows = [row for row in rows if row[5].lower().removeprefix("gpu-") == wanted]
    elif gpu is not None and gpu != "":
        rows = [row for row in rows if row[0] == gpu]
    if len(rows) != 1:
        return unknown
    row = rows[0]
    return {
        "gpu": row[0],
        "sm": arch.cuda_arch(row[6]),
        "driver": row[1],
        "power_limit_w": parsing.num(row[2]),
        "sm_clock_mhz": parsing.num(row[3]),
        "temperature_c": parsing.num(row[4]),
    }


def _smi(what: str, query: str) -> list[list[str]]:
    """Return nvidia-smi's --query-<what> rows as stripped cells, or none if it fails."""
    r = process.run(
        ["nvidia-smi", f"--query-{what}={query}", "--format=csv,noheader,nounits"], timeout=30
    )
    if "error" in r or r["returncode"] != 0:
        return []
    width = len(query.split(","))
    return [
        [c.strip() for c in row]
        for row in csv.reader(io.StringIO(r["stdout"]))
        if len(row) >= width
    ]


def _reason_names(cell: str) -> list[str] | None:
    """Name the bits of a clocks_event_reasons.active mask; unknown bits stay as one hex."""
    try:
        mask = int(cell, 16)
    except ValueError:
        return None
    rest = mask & ~sum(_REASONS)
    return [name for bit, name in _REASONS.items() if mask & bit] + ([hex(rest)] if rest else [])


def gpu_readings() -> list[dict[str, Any]]:
    """Read each GPU's state from nvidia-smi, for gpu_state() to compare across a run.

    SM clock, power draw, temperature, persistence mode, the active clock event reasons, their
    counters (microseconds each reason has held the clocks down since the driver loaded) and the
    compute processes on the GPU. A field the driver does not report ([N/A]) is None. Empty if
    nvidia-smi fails.
    """
    apps = _smi("compute-apps", _APPS_QUERY)
    return [
        {
            "uuid": row[0],
            "gpu": row[1],
            "driver": row[2],
            "power_limit_w": parsing.num(row[3]),
            "sm_clock_mhz": parsing.num(row[4]),
            "power_w": parsing.num(row[5]),
            "temperature_c": parsing.num(row[6]),
            "persistence_mode": row[7],
            "reasons": _reason_names(row[8]),
            "counters_us": {c: parsing.num(v) for c, v in zip(_COUNTERS, row[9:], strict=False)},
            "processes": [
                {
                    "pid": int(a[1]) if a[1].isdigit() else a[1],
                    "name": ",".join(a[3:]),
                    "used_memory_mib": parsing.num(a[2]),
                }
                for a in apps
                if a[0] == row[0]
            ],
        }
        for row in _smi("gpu", _STATE_QUERY)
    ]


def pick(readings: list[dict[str, Any]], line: dict[str, Any]) -> dict[str, Any] | None:
    """Return the reading of the GPU a target's JSON line names (gpu_uuid, else gpu), or None.

    Without either, the only GPU in the machine; None when that does not identify one card.
    """
    uuid, name = line.get("gpu_uuid"), line.get("gpu")
    if uuid:
        wanted = str(uuid).lower().removeprefix("gpu-")
        readings = [r for r in readings if r["uuid"].lower().removeprefix("gpu-") == wanted]
    elif name:
        readings = [r for r in readings if r["gpu"] == name]
    return readings[0] if len(readings) == 1 else None


def gpu_state(
    before: list[dict[str, Any]], after: list[dict[str, Any]], line: dict[str, Any]
) -> dict[str, Any] | None:
    """Compare the readings of the GPU `line` names from before and after a run.

    counter_growth_us: microseconds each clock event reason held the clocks down during the run,
    for the counters that grew (None if the driver reports none). throttled: a thermal or
    power-brake counter grew; sw_power_cap alone is the card holding its power limit, which a
    heavy kernel does at full boost, so it is reported but not counted. before/after: SM clock,
    power, temperature and active reasons. other_processes: compute processes on the GPU at
    either reading, which share its time and bandwidth. None if nvidia-smi cannot read it.
    """
    b, a = pick(before, line), pick(after, line)
    if b is None or a is None:
        return None
    pairs = [
        (c, b["counters_us"][c], a["counters_us"][c])
        for c in _COUNTERS
        if b["counters_us"][c] is not None and a["counters_us"][c] is not None
    ]
    # A counter that went down was reset by a driver reload between the readings.
    grown = {c: round(y - x) for c, x, y in pairs if y > x}
    readable = any(y >= x for _, x, y in pairs)
    snapshot = ("sm_clock_mhz", "power_w", "temperature_c", "reasons")
    return {
        "throttled": any("thermal" in c or "power_brake" in c for c in grown) if readable else None,
        "counter_growth_us": grown if readable else None,
        "before": {k: b[k] for k in snapshot},
        "after": {k: a[k] for k in snapshot},
        "persistence_mode": a["persistence_mode"],
        "other_processes": list({p["pid"]: p for p in b["processes"] + a["processes"]}.values()),
    }
