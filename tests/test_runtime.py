"""Shared infrastructure: JSON-line parsing and finding the user's interpreter."""

from __future__ import annotations

import os
import sys
import time
from typing import TYPE_CHECKING, Any

from hotkernel.profiling.nsight import profile
from hotkernel.runtime import interpreter, parsing, process

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


def test_last_json_line() -> None:
    text = 'warning: something\n{"ms": 0.3, "ok": true}\n'
    assert parsing.last_json_line(text) == {"ms": 0.3, "ok": True}
    assert parsing.last_json_line("no json here") is None
    assert parsing.last_json_line('{"ms": 1}\n{broken\n') == {"ms": 1}


def test_python_or_error_treats_placeholder_as_unset(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("HOTKERNEL_PYTHON", "/some/venv/bin/python")
    assert interpreter.python_or_error() == "/some/venv/bin/python"
    monkeypatch.setattr(interpreter, "_probe_torch_python", lambda: None)  # PATH has no torch
    err: str | dict[str, Any] = {}
    for unset in ("", "   ", "${user_config.hotkernel_python}"):
        monkeypatch.setenv("HOTKERNEL_PYTHON", unset)
        err = interpreter.python_or_error()
        assert isinstance(err, dict)
        assert "HOTKERNEL_PYTHON is not set" in err["error"]
        assert "claude plugin configure" in err["error"]
    monkeypatch.delenv("HOTKERNEL_PYTHON")
    assert profile(["python", "x.py"], cwd=str(tmp_path)) == err


def test_a_timeout_ends_what_the_command_started(tmp_path: Path) -> None:
    child_pid = tmp_path / "child.pid"
    script = (  # stands in for nsys: it starts the workload and waits for it
        "import subprocess, sys, time\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"open({str(child_pid)!r}, 'w').write(str(child.pid))\n"
        "time.sleep(60)\n"
    )
    result = process.run([sys.executable, "-c", script], timeout=2)
    assert result["error"] == "timed out after 2s"
    pid = int(child_pid.read_text())

    def alive() -> bool:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        return True

    for _ in range(50):  # SIGKILL is sent before run() returns; the kernel may need a moment
        if not alive():
            break
        time.sleep(0.1)
    assert not alive()
