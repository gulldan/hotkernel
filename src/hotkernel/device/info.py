"""Which GPUs are in this machine, which one a workload runs on, and its state for the record."""

from __future__ import annotations

import csv
import io
import os
import sys
from typing import Any

from hotkernel.device import arch, driver, specs
from hotkernel.runtime import interpreter, parsing, process


def gpu_info() -> dict[str, Any]:
    """Identify the GPU(s) in this machine via nvidia-smi and the CUDA driver.

    nvidia-smi gives name, driver, memory, power limit, compute capability (as an SM target)
    and max SM clock. The driver adds the SM count, clocks and bus width, the bandwidth and FP32
    peaks that follow from them, and the limits a kernel's tile has to fit: opt-in shared memory
    per block, shared memory and registers per SM, registers per block, threads per SM and L2.
    tensor_types lists the types the SM's tensor cores run natively, each with its accumulate
    types (int4 stops at sm_89: later targets accept it but ptxas emulates it with int8).
    Known cards also get their roofline table entry.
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
