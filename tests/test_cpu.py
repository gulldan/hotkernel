"""CPU comparisons, including the output contract and Linux process boundary."""

from __future__ import annotations

import hashlib
import json
import shlex
import shutil
import sys
from typing import TYPE_CHECKING, Any

import pytest

from hotkernel import cli, server
from hotkernel.cpu import host, verify

if TYPE_CHECKING:
    from pathlib import Path


def test_cpu_affinity_and_quoting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(host, "_allowed", lambda: [7, 10])
    monkeypatch.setattr(host.shutil, "which", lambda _: "/usr/bin/taskset")
    args, cpu = host.prepare("app 'test file' 'x;$HOME'", None)
    assert args == ["/usr/bin/taskset", "-c", "7", "app", "test file", "x;$HOME"]
    assert cpu == 7
    assert host.cpu_info(10)["core"] == 10
    assert "outside" in host.cpu_info(0)["error"]
    assert "outside" in verify.verify_cpu("a", "b", core=-1)["error"]
    for command in ("", "  ", 'cat "', "\0"):
        assert "error" in verify.verify_cpu(command, "b")
    monkeypatch.setattr(host.shutil, "which", lambda _: None)
    assert "taskset" in verify.verify_cpu("a", "b")["error"]


def test_non_linux(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(host.platform, "system", lambda: "Darwin")
    assert "Linux" in host.cpu_info()["error"]
    assert "Linux" in verify.verify_cpu("a", "b")["error"]


def test_limits() -> None:
    for n in (5, 1001):
        assert "error" in verify.verify_cpu("a", "b", n=n)
    assert "error" in verify.verify_cpu("a", "b", warmup=-1)
    assert "error" in verify.verify_cpu("a", "b", timeout=0)


def test_paired_interval_and_margin() -> None:
    assert verify._interval([3, 1, 2, 6, 4, 5]) == (1, 6)
    assert verify._interval(list(range(1, 17))) == (4, 13)
    for ratio, verdict in [
        (2.0, "faster"),
        (0.99, "slower"),
        (1.005, "inconclusive"),
        (1.0, "inconclusive"),
    ]:
        result = verify._comparison([ratio] * 16, [1.0] * 16)
        assert result["verdict"] == verdict
    result = verify._comparison([4.0] * 16, [2.0] * 15 + [100.0])
    assert result["verdict"] == "faster"
    assert result["speedup_ci95"] == [2, 2]
    assert result["speedup"] == 2
    assert verify._comparison([1.0, 2.0] * 8, [2.0, 1.0] * 8)["verdict"] == "inconclusive"


def test_warmup_order_and_pairs(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def sample(cmd: list[str], _: int) -> tuple[float, dict[str, Any]]:
        calls.append(cmd[0])
        return float(len(calls)), {"bytes": 2, "sha256": "same"}

    monkeypatch.setattr(verify, "_sample", sample)
    result = verify._measure({"baseline": ["a"], "candidate": ["b"]}, 6, 1, 60)
    assert "".join(calls) == "abbaabbaabbaab"
    assert result["baseline"]["samples_ms"] == [4, 5, 8, 9, 12, 13]
    assert result["candidate"]["samples_ms"] == [3, 6, 7, 10, 11, 14]


@pytest.mark.parametrize(
    ("bad", "verdict"), [(2, "incorrect"), (4, "invalid"), (11, "incorrect"), (13, "invalid")]
)
def test_any_wrong_result_is_fatal(monkeypatch: pytest.MonkeyPatch, bad: int, verdict: str) -> None:
    calls = 0

    def sample(_cmd: list[str], _timeout: int) -> tuple[float, dict[str, Any]]:
        nonlocal calls
        calls += 1
        return 1.0, {"bytes": 12, "sha256": "diff" if calls == bad else "same"}

    monkeypatch.setattr(verify, "_sample", sample)
    result = verify._measure({"baseline": ["a"], "candidate": ["b"]}, 6, 1, 60)
    assert result["verdict"] == verdict
    assert result["speedup"] is None
    assert calls == bad


def test_commands_registered() -> None:
    assert {f.__name__ for f in server._TOOLS} >= {"cpu_info", "verify_cpu", "profile_cpu"}


def test_cpu_cli(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    def check(**kwargs: object) -> dict[str, Any]:
        return {**kwargs, "verdict": "incorrect"}

    monkeypatch.setattr(cli, "verify_cpu", check)
    monkeypatch.setattr(sys, "argv", ["hotkernel", "cpu-verify", "a 1", "b 1", "--core", "3"])
    with pytest.raises(SystemExit) as status:
        cli.main()
    assert status.value.code == 1
    result = json.loads(capsys.readouterr().out)
    assert result["core"] == 3
    assert result["candidate"] == "b 1"


@pytest.mark.skipif(
    not sys.platform.startswith("linux") or shutil.which("taskset") is None,
    reason="uses Linux affinity",
)
def test_pinned_binary_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HK_STAGES", "1")
    core = host.cpu_info()["core"]
    code = (
        f"import os,sys; assert os.sched_getaffinity(0) == {{{core}}}; "
        "assert os.environ['OMP_NUM_THREADS']=='1'; "
        "assert 'HK_STAGES' not in os.environ; "
        "sys.stdout.buffer.write(bytes([int(sys.argv[1])])+b'X'*25000)"
    )
    path = tmp_path / "print bytes.py"
    path.write_text(code)
    cmd = shlex.join([sys.executable, str(path)])
    good = f"{cmd} 255"
    result = verify.verify_cpu(good, good, n=6, warmup=0)
    assert result["output"]["sha256"] == hashlib.sha256(b"\xff" + b"X" * 25000).hexdigest()
    assert len(result["baseline"]["samples_ms"]) == 6
    assert verify.verify_cpu(good, f"{cmd} 254")["verdict"] == "incorrect"
    assert "exit 1" in verify.verify_cpu(good, f"{cmd} oops")["error"]
    assert "empty" in verify.verify_cpu("true", good)["error"]
    assert "not found" in verify.verify_cpu("no-such-app-hotkernel", good)["error"]
