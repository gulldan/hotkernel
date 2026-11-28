"""Measure what the active GPU reaches under the contract's timer, and cache it per GPU."""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

from hotkernel.device import info
from hotkernel.runtime import interpreter, process
from hotkernel.targets import scaffold

# torch.__version__ without importing torch; the wheel metadata drops the +cuXXX build tag.
_TORCH_VERSION = (
    "import importlib.util, pathlib, re; spec = importlib.util.find_spec('torch'); "
    "text = (pathlib.Path(spec.origin).parent / 'version.py').read_text(); "
    "print(re.search(r\"__version__ = '([^']+)'\", text)[1])"
)


# Raised whenever calibrate() measures something an older cache lacks, so it measures again.
_CALIBRATION_FORMAT = 3


def _calibration_file(row: dict[str, Any], py: str) -> Path | None:
    """Return where calibrate() caches this GPU's peaks, or None if py has no torch.

    One file per GPU UUID, driver, torch version and power limit, under XDG_CACHE_HOME or
    ~/.cache.
    """
    r = process.run([py, "-c", _TORCH_VERSION], timeout=60)
    if "error" in r or r["returncode"] != 0 or not r["stdout"].strip():
        return None
    key = f"{row['uuid']}_{row['driver']}_torch{r['stdout'].strip()}_{row['power_limit_w']}W"
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return cache / "hotkernel" / ("calibration_" + re.sub(r"[^\w.+-]", "_", key) + ".json")


def cached_calibration(row: dict[str, Any] | None) -> tuple[dict[str, Any] | None, Path | None]:
    """Return calibrate()'s cached result for this GPU and its file, or (None, None).

    A cache in an older format counts as none: calibrate() measures it again.
    """
    if row is None or not row.get("uuid") or "driver" not in row:
        return None, None
    py = interpreter.python_or_error()
    path = _calibration_file(row, py) if isinstance(py, str) else None
    if path is None or not path.is_file():
        return None, None
    cached = json.loads(path.read_text())
    return (cached, path) if cached.get("format") == _CALIBRATION_FORMAT else (None, None)


def reference_gbs(
    measured: dict[str, Any], read_bytes: float | None = None, write_bytes: float | None = None
) -> tuple[float, str] | None:
    """Return the bandwidth calibrate() measured for this traffic and which rate it is, or None.

    A pure read or write takes its own rate. Mixed traffic takes the shorter of the measured
    reference times read_bytes / read_gbs + write_bytes / write_gbs ("read/write") and
    (read_bytes + write_bytes) / copy_gbs ("copy"): a card that streams reads and writes
    together faster than apart must not get the looser reference. Without the split: copy.
    """
    read, write, copy = (measured.get(f"{k}_gbs") for k in ("read", "write", "copy"))
    if read and write and read_bytes is not None and write_bytes is not None:
        if write_bytes == 0 and read_bytes > 0:
            return float(read), "read"
        if read_bytes == 0 and write_bytes > 0:
            return float(write), "write"
        if read_bytes > 0 and write_bytes > 0:
            mixed = (read_bytes + write_bytes) / (read_bytes / read + write_bytes / write)
            return (mixed, "read/write") if not copy or mixed >= copy else (float(copy), "copy")
    return None if copy is None else (float(copy), "copy")


def measured_gbs(row: dict[str, Any] | None, line: dict[str, Any]) -> float | None:
    """Return reference_gbs() for a target's JSON line on the GPU of `row`, or None uncalibrated."""
    measured, _ = cached_calibration(row)
    if measured is None:
        return None
    reference = reference_gbs(measured, line.get("read_bytes"), line.get("write_bytes"))
    return None if reference is None else round(reference[0], 1)


def calibrate(*, force: bool = False) -> dict[str, Any]:  # noqa: PLR0911 -- each early return is an error
    """Measure what this card reaches under the repo's timer and cache it for roofline().

    Times read-only, write-only and copy kernels on the SMs (read_gbs, write_gbs, copy_gbs) and
    a large GEMM in every type torch runs on the active CUDA device in HOTKERNEL_PYTHON: fp64,
    fp32 (TF32 off), tf32, fp16, bf16, int8, fp8, and the block-scaled mxfp8, nvfp4 and mxfp4.
    Each low-precision result is checked against the fp32 product of its exact inputs before its
    rate counts; a type this torch or GPU cannot run is reported as unsupported with the reason.
    gpu_state is the card's clocks, throttle counters and other processes over the measurement.
    A cached result for the same GPU, driver, torch version and power limit is returned unless
    force=True or it predates these measurements.
    """
    py = interpreter.python_or_error()
    if isinstance(py, dict):
        return py
    row = info.workload_device()
    if "error" in row:
        return row
    if not row.get("uuid") or "driver" not in row:
        return {"error": "nvidia-smi does not list the active CUDA device", "device": row}
    path = _calibration_file(row, py)
    if path is None:
        return {"error": f"{py} cannot report its torch version. " + interpreter.PYTHON_HELP}
    cached = json.loads(path.read_text()) if path.is_file() and not force else {}
    if cached.get("format") == _CALIBRATION_FORMAT:
        return {**cached, "cached": True, "calibration_file": str(path)}
    with process.gpu_lock():
        before = info.gpu_readings()
        result = interpreter.run_torch_worker(
            "calibrate",
            str(scaffold.CONTRACT_TEMPLATE),
            0,
            args=None,
            cwd=None,
            timeout=process.DEFAULT_TIMEOUT,
        )
        after = info.gpu_readings()
    if "error" in result:
        return result
    result.update(
        format=_CALIBRATION_FORMAT,
        driver=row["driver"],
        power_limit_w=row["power_limit_w"],
        measured_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        gpu_state=info.gpu_state(before, after, {"gpu_uuid": row["uuid"]}),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2))
    return {**result, "cached": False, "calibration_file": str(path)}
