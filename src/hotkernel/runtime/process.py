"""Run commands for the tools, and keep GPU runs one at a time under HOTKERNEL_LOCK."""

from __future__ import annotations

import contextlib
import fcntl
import os
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any

from hotkernel.runtime.offline import is_offline

if TYPE_CHECKING:
    from collections.abc import Generator

DEFAULT_TIMEOUT = 600
_held = threading.local()


def run(  # noqa: PLR0913 -- keep the existing call shape for GPU tools
    cmd: list[str],
    cwd: str | None = None,
    timeout: int = DEFAULT_TIMEOUT,
    env: dict[str, Any] | None = None,
    max_out: int = 20000,
    *,
    stdout_file: IO[bytes] | int | None = None,
) -> dict[str, Any]:
    """Run a command and return the tail of its stdout and stderr.

    Each keeps max_out chars, so a chatty script cannot blow up the MCP response; tools that need
    binary output pass an open file or DEVNULL as stdout_file. On a timeout the command's
    whole process group is killed. As with Popen, env replaces the complete environment.
    """
    if is_offline():
        env = {**(os.environ if env is None else env), "HF_HUB_OFFLINE": "1", "UV_OFFLINE": "1"}
    t0 = time.perf_counter_ns()
    try:
        p = subprocess.Popen(  # noqa: S603 -- argv list, no shell; running it is the tool's job
            cmd,
            cwd=cwd,
            stdin=subprocess.DEVNULL if stdout_file is not None else None,
            stdout=subprocess.PIPE if stdout_file is None else stdout_file,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            env=env,
            start_new_session=True,  # its own process group, so a timeout can end all of it
        )
    except FileNotFoundError:
        return {"error": f"executable not found: {cmd[0]}", "cmd": cmd}
    try:
        stdout, stderr = p.communicate(timeout=timeout)
    except BaseException as stopped:
        # A timeout or Ctrl-C. Killing only the command would leave what it started (the
        # script under nsys or ncu) running on the GPU through the next measurements.
        with contextlib.suppress(ProcessLookupError):
            os.killpg(p.pid, signal.SIGKILL)
        p.communicate()
        if not isinstance(stopped, subprocess.TimeoutExpired):
            raise
        return {"error": f"timed out after {timeout}s", "cmd": cmd}
    elapsed = time.perf_counter_ns() - t0
    return {
        "cmd": cmd,
        "returncode": p.returncode,
        "stdout": (stdout or "")[-max_out:],
        "stderr": stderr[-max_out:],
        "wall_s": round(elapsed / 1e9, 3),
        "wall_ns": elapsed,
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
