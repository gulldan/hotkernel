"""The user's interpreter: the one that has torch, and the worker scripts hotkernel runs in it."""

from __future__ import annotations

import functools
import json
import os
import shutil
from pathlib import Path
from typing import Any

from hotkernel.runtime import process

_WORKERS = Path(__file__).resolve().parents[1] / "workers"
_TORCH_RUNNER = _WORKERS / "torch_runner.py"
SCRIPT_RUNNER = _WORKERS / "script_runner.py"


PYTHON_HELP = (
    "Set HOTKERNEL_PYTHON to the interpreter that has your PyTorch (and Triton), for example "
    "~/venvs/mytorch/bin/python. Start the MCP server with "
    "`uv run --project /path/to/hotkernel hotkernel` from a checkout, "
    "or for the Claude Code plugin the 'Python with your PyTorch' option "
    "(`claude plugin configure hotkernel@hotkernel`), or an env entry in any other MCP client's "
    "config. hotkernel itself stays torch-free."
)


@functools.lru_cache(maxsize=1)
def _probe_torch_python() -> str | None:
    """Return the first python/python3 on PATH that imports torch, or None (probed once)."""
    for name in ("python3", "python"):
        exe = shutil.which(name)
        if exe is None:
            continue
        r = process.run([exe, "-c", "import torch, sys; print(sys.executable)"], timeout=120)
        if "error" not in r and r["returncode"] == 0:
            out = str(r["stdout"]).strip()
            return out.splitlines()[-1] if out else exe
    return None


def python_or_error() -> str | dict[str, Any]:
    """Return HOTKERNEL_PYTHON, else the first python on PATH that imports torch, else an error.

    An empty value or an unexpanded ${...} placeholder counts as unset.
    """
    env = (os.environ.get("HOTKERNEL_PYTHON") or "").strip()
    if env and not env.startswith("${"):
        return env
    found = _probe_torch_python()
    if found is not None:
        return found
    return {
        "error": "HOTKERNEL_PYTHON is not set and no python/python3 on PATH can import "
        "torch, so this tool cannot run the target. " + PYTHON_HELP
    }


def run_torch_worker(  # noqa: PLR0913 -- forwards the tool's arguments
    mode: str,
    script: str,
    top: int,
    *,
    args: list[str] | None,
    cwd: str | None,
    timeout: int,
    n: int = 0,
    try_compile: bool = False,
) -> dict[str, Any]:
    """Run torch_runner.py in the user's interpreter and return the report it prints.

    mode is full or warm (torch_trace), analyze, optimize or calibrate (calibrate).
    """
    py = python_or_error()
    if isinstance(py, dict):
        return py
    cmd = [
        py,
        str(_TORCH_RUNNER),
        mode,
        script,
        str(top),
        str(n),
        str(int(try_compile)),
        *(args or []),
    ]
    run = process.run_gpu(cmd, cwd=cwd, timeout=timeout, max_out=1_000_000)
    if "error" in run:
        return run
    if run["returncode"] != 0:
        label = {
            "optimize": "model optimization failed",
            "analyze": "model analysis failed",
            "calibrate": "calibration failed",
        }.get(mode, "script failed under torch.profiler")
        detail = {**run, "stdout": run["stdout"][-2000:], "stderr": run["stderr"][-4000:]}
        return {"error": label, "detail": detail}
    marker = "HOTKERNEL_JSON "
    for line in reversed(run["stdout"].splitlines()):
        if line.startswith(marker):
            return {**json.loads(line[len(marker) :]), "cmd": run["cmd"], "worker_s": run["wall_s"]}
    return {"error": "no profiler output found", "stdout_tail": run["stdout"][-2000:]}
