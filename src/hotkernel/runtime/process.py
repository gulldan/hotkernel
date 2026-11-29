"""Run commands for the tools, and keep GPU runs one at a time under HOTKERNEL_LOCK."""

from __future__ import annotations

import contextlib
import fcntl
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Generator

DEFAULT_TIMEOUT = 600
_held = threading.local()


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


@contextlib.contextmanager
def gpu_lock() -> Generator[None]:
    """Hold an exclusive flock on HOTKERNEL_LOCK, if set, until the block ends.

    Everyone who points HOTKERNEL_LOCK at the same file runs one at a time (`flock <file> <cmd>`
    takes the same lock). A tool holds it across all its runs, so nobody else's run lands
    between a baseline and its candidate. Nested uses in the same thread reuse the held lock:
    a second fd's flock in this process would wait on the first. The lock lives in this
    process, not in the children, so a run orphaned by a dead server does not keep it.
    """
    lock = os.environ.get("HOTKERNEL_LOCK", "").strip()
    if not lock or getattr(_held, "file", None) is not None:
        yield
        return
    path = Path(lock).expanduser()
    try:  # read-only: a sticky /tmp refuses O_CREAT on another user's file (protected_regular)
        f = path.open("rb")
    except FileNotFoundError:
        f = path.open("ab")
    with f:
        fcntl.flock(f, fcntl.LOCK_EX)
        _held.file = f
        try:
            yield
        finally:
            _held.file = None


def run_gpu(
    cmd: list[str],
    cwd: str | None = None,
    timeout: int = DEFAULT_TIMEOUT,
    max_out: int = 20000,
    env: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run a command that times or profiles the GPU, as run() does, under gpu_lock()."""
    with gpu_lock():
        return run(cmd, cwd=cwd, timeout=timeout, env=env, max_out=max_out)
