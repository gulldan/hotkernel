"""Full-workload checks and separate stage metrics."""

from __future__ import annotations

from typing import IO, Any

import pytest

from hotkernel.cpu import audit


@pytest.fixture(autouse=True)
def _standins(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(audit, "prepare", lambda command, cpu: ([command], cpu))
    monkeypatch.setattr(audit, "_binary", lambda cmd: {"path": cmd[0]})


def test_audit_is_descriptive(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    times = iter([4, 2, 4, 12])

    def sample(cmd: list[str], timeout: int) -> tuple[int, dict[str, Any]]:
        assert timeout == 10
        calls.append(cmd[0])
        return next(times), {"bytes": 5, "sha256": "same"}

    monkeypatch.setattr(audit, "_sample", sample)
    result = audit.audit_cpu("a", "b", core=12, timeout=10)
    assert calls == ["a", "b", "b", "a"]
    assert result["verdict"] == "matched"
    assert result["speedup"] == 2.5
    assert result["baseline"]["median_ms"] == 8
    assert result["candidate"]["samples_ms"] == [2, 4]
    assert result["executables"]["candidate"] == {"path": "b"}
    assert result["output"]["bytes"] == 5


@pytest.mark.parametrize(
    ("bad", "expected"), [(0, "invalid"), (1, "incorrect"), (2, "incorrect"), (3, "invalid")]
)
def test_audit_checks_every_output(
    monkeypatch: pytest.MonkeyPatch, bad: int, expected: str
) -> None:
    counter = iter(range(4))
    monkeypatch.setattr(
        audit, "_sample", lambda *_: (1, {"bytes": 0 if next(counter) == bad else 3})
    )
    result = audit.audit_cpu("a", "b", core=1, timeout=1)
    assert result["verdict"] == expected
    assert result["reason"]
    assert result["speedup"] is None


def test_audit_rejects_changes_and_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    seq = iter(range(4))
    monkeypatch.setattr(audit, "_sample", lambda *_: (1, {"bytes": 5}))
    monkeypatch.setattr(audit, "_binary", lambda _: {"version": next(seq)})
    assert "changed" in audit.audit_cpu("a", "b", core=1, timeout=1)["reason"]

    def fail(*_: object) -> None:
        msg = "timed out"
        raise RuntimeError(msg)

    monkeypatch.setattr(audit, "_binary", fail)
    result = audit.audit_cpu("a", "b", core=1, timeout=1)
    assert result["verdict"] == "invalid"
    assert result["speedup"] is None


def test_diagnostic_run(monkeypatch: pytest.MonkeyPatch) -> None:
    def run(
        cmd: list[str], *, env: dict[str, str], stdout_file: IO[bytes], timeout: int
    ) -> dict[str, Any]:
        assert timeout == 1
        assert cmd == ["app"]
        assert env["HK_STAGES"] == "1"
        assert stdout_file.writable()
        assert stdout_file.seekable()
        return {"returncode": 0, "stderr": 'log\n{"read_ms":1}\n{"read_ms":0,"tokens":5,"id":"x"}'}

    monkeypatch.setattr(audit.process, "run", run)
    assert audit.collect_stages("app", core=0, timeout=1) == {"read_ms": 0, "tokens": 5}


@pytest.mark.parametrize(
    "line", ["", "{}", '{"x_ms":NaN}', '{"x_ms":false}', '{"x_ms":"2"}', '{"x_ms":-1}']
)
def test_bad_metrics(monkeypatch: pytest.MonkeyPatch, line: str) -> None:
    monkeypatch.setattr(audit.process, "run", lambda *_, **__: {"returncode": 0, "stderr": line})
    assert "error" in audit.collect_stages("app", core=1, timeout=1)
