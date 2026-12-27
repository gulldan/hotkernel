"""CPU profiling with saved perf output and a stand-in process runner."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import IO, Any

import pytest

from hotkernel.cpu import profile

_REPORT = """# Total Lost Samples: 0
# Overhead|     Samples|Shared Object       |Symbol                |IPC   [IPC Coverage]
 60.04% | 98         |libfoo.so             |[.] operator new       |-      -
 39.96% | 43         |libc.so.6             |[.] 0x0000000000004003|-      -
"""
_STATS = """# started on Sun Dec 27 04:38:08 2026

1335728817;;cycles:u;252788812;100.00;;
1673090135;;instructions:u;252788812;100.00;;
380339105;;branches:u;252788812;100.00;;
<not supported>;;branch-misses:u;0;0;;
"""


def test_profile_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    command = ["taskset", "-c", "12", "app", "test file"]
    calls = []
    files: list[Path] = []

    def run(
        cmd: list[str], *, timeout: int, env: dict[str, str], stdout_file: IO[bytes] | int
    ) -> dict[str, Any]:
        assert timeout == 15
        assert env["LC_ALL"] == "C"
        assert cmd[0] == "perf"
        calls.append(cmd[1])
        if cmd[1] == "report":
            assert not isinstance(stdout_file, int)
            assert cmd[cmd.index("-i") + 1] == str(files[0])
            stdout_file.write(_REPORT.encode())
        else:
            assert stdout_file == subprocess.DEVNULL
            assert cmd[cmd.index("--") + 1 :] == command
            path = Path(cmd[cmd.index("-o") + 1])
            files.append(path)
            path.write_text(_STATS if cmd[1] == "stat" else "")
        return {"returncode": 0}

    monkeypatch.setattr(profile, "prepare", lambda *_: (command, 12))
    monkeypatch.setattr(profile.process, "run", run)
    result = profile.profile_cpu('app "test file"', core=12, top=1, timeout=15)
    assert calls == ["record", "report", "stat"]
    assert result["samples"] == 141
    assert result["hotspots"] == [
        {"cycles_pct": 60.04, "samples": 98, "dso": "libfoo.so", "symbol": "operator new"}
    ]
    assert result["counters"] == {
        "cycles": 1335728817,
        "instructions": 1673090135,
        "branches": 380339105,
        "branch-misses": None,
    }
    assert all(not path.parent.exists() for path in files)


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        ({"error": "executable not found: perf"}, "not found"),
        ({"returncode": 1, "stderr": "Permission denied"}, "Permission denied"),
        ({"error": "timed out after 1s"}, "timed out"),
    ],
)
def test_perf_failure(
    monkeypatch: pytest.MonkeyPatch, failure: dict[str, Any], message: str
) -> None:
    monkeypatch.setattr(profile, "prepare", lambda *_: (["app"], 0))
    monkeypatch.setattr(profile.process, "run", lambda *_, **__: failure)
    assert message in profile.profile_cpu("app")["error"]


def test_no_samples() -> None:
    with pytest.raises(ValueError, match="no usable samples"):
        profile._hotspots("# Samples: 0\n", 10)


def test_reject_invalid_limits() -> None:
    assert "error" in profile.profile_cpu("app", top=0)
    assert "error" in profile.profile_cpu("app", timeout=-1)
