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
_CALIBRATION_FORMAT = 2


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
    """Return calibrate()'s cached result for this GPU and its file, or (None, None)."""
    if row is None or not row.get("uuid") or "driver" not in row:
        return None, None
    py = interpreter.python_or_error()
    path = _calibration_file(row, py) if isinstance(py, str) else None
    if path is None or not path.is_file():
        return None, None
    return json.loads(path.read_text()), path


def calibrate(*, force: bool = False) -> dict[str, Any]:  # noqa: PLR0911 -- each early return is an error
    """Measure what this card reaches under the repo's timer and cache it for roofline().

    Times a streaming device copy and a large GEMM in every type torch runs on the active CUDA
    device in HOTKERNEL_PYTHON: fp64, fp32 (TF32 off), tf32, fp16, bf16, int8, fp8, and the
    block-scaled mxfp8, nvfp4 and mxfp4. Each low-precision result is checked against the fp32
    product of its exact inputs before its rate counts; a type this torch or GPU cannot run is
    reported as unsupported with the reason. A cached result for the same GPU, driver, torch
    version and power limit is returned unless force=True or it predates these types.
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
    result = interpreter.run_torch_worker(
        "calibrate",
        str(scaffold.CONTRACT_TEMPLATE),
        0,
        args=None,
        cwd=None,
        timeout=process.DEFAULT_TIMEOUT,
    )
    if "error" in result:
        return result
    result.update(
        format=_CALIBRATION_FORMAT,
        driver=row["driver"],
        power_limit_w=row["power_limit_w"],
        measured_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2))
    return {**result, "cached": False, "calibration_file": str(path)}
