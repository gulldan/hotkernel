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
    diagnosis = result["diagnosis"]
    assert diagnosis["kind"] == "cpu_function"
    assert diagnosis["status"] == "sampled"
    assert diagnosis["hotspot"] == result["hotspots"][0]
    assert diagnosis["instructions_per_cycle"] == 1.2526
    assert diagnosis["branch_miss_pct"] is None
    assert diagnosis["next_tool"] == "verify_cpu"
    summary = profile.render_profile_summary(result)
    assert "operator new" in summary
    assert "libfoo.so" in summary
    assert "60.04%" in summary
    assert "1.2526" in summary
    assert "branch-misses" in summary
    assert "141 samples" in summary
    assert "wall time" in summary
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
    result = profile.profile_cpu("app")
    assert message in result["error"]
    assert message in profile.render_profile_summary(result)
    diagnosis = result["diagnosis"]
    assert diagnosis["status"] == "unavailable"
    assert diagnosis["hotspot"] is None
    if message == "timed out":
        assert diagnosis["next_tool"] == "profile_cpu"
    else:
        assert diagnosis["next_tool"] == "verify_cpu"
        assert "without perf" in diagnosis["next_step"]


def test_stat_failure_preserves_both_command_error_and_sample(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def run(cmd: list[str], *, stdout_file: IO[bytes] | int, **_: object) -> dict[str, Any]:
        if cmd[1] == "report":
            assert not isinstance(stdout_file, int)
            stdout_file.write(_REPORT.encode())
        if cmd[1] == "stat":
            return {"returncode": 2, "stderr": "workload aborted"}
        return {"returncode": 0}

    monkeypatch.setattr(profile, "prepare", lambda *_: (["app"], 0))
    monkeypatch.setattr(profile.process, "run", run)
    result = profile.profile_cpu("app")
    assert "workload aborted" in result["error"]
    assert result["diagnosis"]["next_tool"] == "profile_cpu"
    assert all(count is None for count in result["counters"].values())
    summary = profile.render_profile_summary(result)
    assert "workload aborted" in summary
    assert "operator new" in summary
    assert "39.96%" in summary


@pytest.mark.parametrize(
    ("branches", "misses", "expected"), [(400, 10, 2.5), (400, 0, 0), (0, 0, None)]
)
def test_unresolved_location_and_counter_denominators(
    branches: int, misses: int, expected: float | None
) -> None:
    result = {
        **profile._hotspots("80%|109|app|[.] 0x4003\n20%|22|app|[.] init", 10),
        "core": 3,
        "counters": {
            "instructions": 123,
            "cycles": 0,
            "branches": branches,
            "branch-misses": misses,
        },
    }
    diagnosis = profile.diagnose_profile(result)
    assert diagnosis["kind"] == "cpu_address"
    assert diagnosis["status"] == "unresolved"
    assert diagnosis["instructions_per_cycle"] is None
    assert diagnosis["branch_miss_pct"] == expected
    assert "0x4003" in diagnosis["headline"]
    assert "init" not in diagnosis["headline"]
    assert diagnosis["next_tool"] == "profile_cpu"
    assert "symbols" in diagnosis["next_step"]


def test_invalid_percentages_do_not_become_hotspots() -> None:
    result = profile._hotspots("NaN%|5|app|[.] nan\n101%|5|app|[.] high\n100%|15|app|[.] valid", 1)
    assert result["samples"] == 15
    assert result["hotspots"][0]["symbol"] == "valid"


def test_no_samples() -> None:
    with pytest.raises(ValueError, match="no usable samples"):
        profile._hotspots("# Samples: 0\n", 10)


def test_saved_profile_with_one_sample_needs_a_longer_run() -> None:
    result = {
        **profile._hotspots("100%|1|app|[.] startup", 10),
        "core": 1,
        "counters": profile._counters(_STATS),
    }
    assert profile.diagnose_profile(result)["next_tool"] == "profile_cpu"
    summary = profile.render_profile_summary(result)
    assert "startup" in summary
    assert "longer representative workload" in summary


def test_reject_invalid_limits() -> None:
    assert "error" in profile.profile_cpu("app", top=0)
    assert "error" in profile.profile_cpu("app", timeout=-1)
