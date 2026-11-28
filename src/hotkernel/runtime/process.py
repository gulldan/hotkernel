"""Run commands for the tools, and keep GPU runs one at a time under HOTKERNEL_LOCK."""

from __future__ import annotations

import fcntl
import os
import subprocess
import time
from pathlib import Path
from typing import Any

DEFAULT_TIMEOUT = 600


def run(
    cmd: list[str],
    cwd: str | None = None,
    timeout: int = DEFAULT_TIMEOUT,
    env: dict[str, Any] | None = None,
    max_out: int = 20000,
) -> dict[str, Any]:
    """Run a command and return the tail of its stdout and stderr.

    Each keeps max_out chars, so a chatty script cannot blow up the MCP response; tools that need
    whole files write them to disk.
    """
    t0 = time.perf_counter()
    try:
        p = subprocess.run(  # noqa: S603 -- argv list, no shell; running it is the tool's job
            cmd,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout,
            env={**os.environ, **(env or {})},
            check=False,
        )
    except FileNotFoundError:
        return {"error": f"executable not found: {cmd[0]}", "cmd": cmd}
    except subprocess.TimeoutExpired:
        return {"error": f"timed out after {timeout}s", "cmd": cmd}
    return {
        "cmd": cmd,
        "returncode": p.returncode,
        "stdout": p.stdout[-max_out:],
        "stderr": p.stderr[-max_out:],
        "wall_s": round(time.perf_counter() - t0, 3),
    }


def run_gpu(
    cmd: list[str], cwd: str | None = None, timeout: int = DEFAULT_TIMEOUT, max_out: int = 20000
) -> dict[str, Any]:
    """Run a command that times or profiles the GPU, as run() does.

    With HOTKERNEL_LOCK set it first takes an exclusive flock on that file, so everyone who
    points it at the same file runs one at a time (`flock <file> <cmd>` takes the same lock).
    """
    lock = os.environ.get("HOTKERNEL_LOCK", "").strip()
    if not lock:
        return run(cmd, cwd=cwd, timeout=timeout, max_out=max_out)
    with Path(lock).expanduser().open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        return run(cmd, cwd=cwd, timeout=timeout, max_out=max_out)
