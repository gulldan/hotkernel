"""Collect Linux CPU facts and prepare a command pinned to one logical CPU."""

from __future__ import annotations

import os
import platform
import shlex
import shutil
from pathlib import Path
from typing import Any

THREADS = dict.fromkeys(
    ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"), "1"
)


def cpu_env() -> dict[str, str]:
    """Give common thread pools the same single-thread settings on both sides."""
    env = {**os.environ, **THREADS, "LC_ALL": "C"}
    env.pop("HK_STAGES", None)
    return env


def _allowed() -> list[int]:
    affinity = getattr(os, "sched_getaffinity", None)
    if platform.system() != "Linux" or affinity is None:
        msg = "CPU tools require Linux with sched_getaffinity"
        raise OSError(msg)
    return sorted(affinity(0))


def _select(core: int | None, allowed: list[int]) -> int:
    if core is None:
        return allowed[0]
    if core not in allowed:
        msg = f"CPU {core} is outside this process's allowed set {allowed}"
        raise ValueError(msg)
    return core


def prepare(command: str, core: int | None) -> tuple[list[str], int]:
    """Return argv without a shell. Only the workload changes its affinity."""
    args = shlex.split(command)
    if not args or not args[0] or "\0" in command:
        msg = "expected a non-empty command without NUL bytes"
        raise ValueError(msg)
    chosen = _select(core, _allowed())
    taskset = shutil.which("taskset")
    if taskset is None:
        msg = "install taskset (util-linux) to pin the CPU workload"
        raise OSError(msg)
    return [taskset, "-c", str(chosen), *args], chosen


def _read(path: Path) -> str:
    try:
        return path.read_text().strip()
    except OSError:
        return ""


def cpu_info(core: int | None = None) -> dict[str, Any]:
    """List allowed Linux CPUs, model, ISA flags, SMT siblings and frequency governor."""
    try:
        allowed = _allowed()
        chosen = _select(core, allowed)
    except (OSError, ValueError) as exc:
        return {"error": str(exc)}
    fields: dict[str, str] = {}
    for block in _read(Path("/proc/cpuinfo")).split("\n\n"):
        fields = {
            key.strip(): value.strip()
            for line in block.splitlines()
            for key, sep, value in (line.partition(":"),)
            if sep
        }
        if fields.get("processor") == str(chosen):
            break
    sys_cpu = Path(f"/sys/devices/system/cpu/cpu{chosen}")
    return {
        "core": chosen,
        "allowed_cpus": allowed,
        "thread_siblings": _read(sys_cpu / "topology/thread_siblings_list"),
        "governor": _read(sys_cpu / "cpufreq/scaling_governor"),
        "model": fields.get("model name") or fields.get("Hardware") or platform.machine(),
        "architecture": platform.machine(),
        "kernel": platform.release(),
        "flags": fields.get("flags", fields.get("Features", "")).split(),
        "perf": shutil.which("perf"),
        "taskset": shutil.which("taskset"),
    }
