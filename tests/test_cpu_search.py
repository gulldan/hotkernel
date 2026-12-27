"""Selection, confirmation and the on-disk report under scripted measurements."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from hotkernel.cpu import search

_BASE = {"mode": ["stock", "one", "two", "three"]}
_PLAN = {
    "name": "bench </script><img>",
    "command": "app {mode} {case}",
    "parameters": _BASE,
    "screen": "dev",
    "holdout": "test",
    "audit": "full",
    "stages": True,
    "pairs": 12,
}


class _Bench:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.calls: list[tuple[str, int]] = []
        self.diagnostics: list[str] = []
        self.results: list[float | str] = [1.0, 2.0, 1.9, 1.1, 1.1, 1.9, 1.6, 1.8, 1.7, 1.5]
        self.saved: dict[str, Any] = {}

    def measure(self, base: str, test: str, **options: int) -> dict[str, Any]:
        n = options.pop("n", 0)
        if n:
            assert options.pop("warmup") == 1
        assert options == {"core": 9, "timeout": 60}
        case = test.rsplit(maxsplit=1)[-1]
        assert base == f"app stock {case}"
        if case != "dev":
            frozen = json.loads((self.path / "out/search.json").read_text())
            assert test == f"app {frozen['selected']['mode']} {case}"
        self.calls.append((test, n))
        value = self.results.pop(0)
        if value == "error":
            return {"error": "timeout"}
        if value in ("incorrect", "invalid"):
            return {"verdict": value, "reason": "output mismatch", "speedup": None}
        ratio = value if isinstance(value, float) else 1.5
        verdict = "faster" if ratio > 1.01 and value != "noisy" else "inconclusive"
        return {
            "verdict": verdict if n else "matched",
            "speedup": ratio,
            "output": {"bytes": 7, "sha256": "different" if value == "output" else case},
            "executables": {
                "baseline": {"path": "app", "sha256": "changed" if value == "binary" else "stable"}
            },
        }

    def diagnose(self, command: str, *, core: int, timeout: int) -> dict[str, Any]:
        assert (core, timeout) == (9, 60)
        self.diagnostics.append(command)
        return {"decode_ms": 10}

    def run(self, **updates: object) -> dict[str, Any]:
        plan = self.path / "plan.json"
        plan.write_text(json.dumps({**_PLAN, **updates}))
        result = search.search_cpu(str(plan), str(self.path / "out"))
        if "status" in result:
            self.saved = json.loads(Path(result["results"]).read_text())
            assert self.saved["phase"] == "finished"
            assert self.saved["status"] == result["status"]
            html = Path(result["report"]).read_text()
            assert "bench " in html
            assert "</script><img>" not in html
            assert "__HOTKERNEL_DATA__" not in html
        return result


@pytest.fixture
def bench(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Bench:
    rig = _Bench(tmp_path)
    monkeypatch.setattr(search, "cpu_info", lambda _: {"core": 9})
    for name in ("verify_cpu", "audit_cpu"):
        monkeypatch.setattr(search, name, rig.measure)
    for name in ("profile_cpu", "collect_stages"):
        monkeypatch.setattr(search, name, rig.diagnose)
    return rig


def test_freeze_one_finalist_before_holdout(bench: _Bench) -> None:
    result = bench.run()
    assert result["status"] == "confirmed"
    assert result["speedup"] == 1.7
    assert result["selected"] == {"mode": "two"}
    assert bench.calls == [
        ("app stock dev", 12),
        ("app one dev", 6),
        ("app two dev", 6),
        ("app three dev", 6),
        ("app one dev", 12),
        ("app two dev", 12),
        *(("app two test", 12) for _ in range(3)),
        ("app two full", 0),
    ]
    assert bench.diagnostics == ["app stock test"] * 2 + ["app two test"] * 2
    assert "error" in bench.run()


def test_budget_skips_invalid_trials(bench: _Bench) -> None:
    bench.results = [1.0, "error", 2.0, 1.3, 1.3, 1.3, 1.3]
    result = bench.run(budget=2, audit="", profile=False, stages=False)
    assert result["status"] == "confirmed"
    assert result["tested"] == 2
    assert not bench.diagnostics
    assert bench.saved["trials"][0]["screen"]["error"] == "timeout"
    assert "audit" not in bench.saved


@pytest.mark.parametrize("failure", [1.8, "incorrect", "invalid", "error"])
def test_failed_control_stops_before_selection(bench: _Bench, failure: float | str) -> None:
    bench.results = [failure]
    assert bench.run()["status"] == "error"
    assert len(bench.calls) == 1
    assert not bench.diagnostics


def test_no_repeatable_finalist(bench: _Bench) -> None:
    bench.results = [1.0, "incorrect", 1.4, 1.5, "error", "incorrect"]
    assert bench.run()["status"] == "error"
    assert not bench.saved["checks"]
    assert "selected" not in bench.saved


@pytest.mark.parametrize(("index", "changed"), [(3, "output"), (7, "output"), (8, "binary")])
def test_reference_drift_aborts(bench: _Bench, index: int, changed: str) -> None:
    bench.results[index] = changed
    result = bench.run()
    assert result["status"] == "error"
    assert "changed" in result["error"]
    assert "audit" not in bench.saved


@pytest.mark.parametrize(
    ("index", "value", "status"),
    [
        (6, "incorrect", "rejected"),
        (7, "error", "rejected"),
        (8, 1.0, "unconfirmed"),
        (8, "noisy", "unconfirmed"),
        (9, "incorrect", "rejected"),
        (9, 1.01, "unconfirmed"),
    ],
)
def test_confirmation_and_audit_gates(
    bench: _Bench, index: int, value: float | str, status: str
) -> None:
    bench.results[index] = value
    assert bench.run()["status"] == status
    if status == "rejected":
        assert len(bench.calls) == index + 1
        assert not bench.diagnostics


@pytest.mark.parametrize(
    "bad",
    [
        {"name": " "},
        {"holdout": "abc\0"},
        {"audit": "  "},
        {"audit": "test\0"},
        {"labels": "text"},
        {"stage_labels": []},
        {"tips": {"bad": 3}},
        {"holdout": "dev"},
        {"pairs": 5},
        {"core": True},
        {"budget": 129},
        {"timeout": 0},
        {"finalists": 0},
        {"stages": 1},
        {"profile": "no"},
        {"parameters": {}},
        {"command": "app {mode}"},
    ],
)
def test_invalid_plan_never_executes(bench: _Bench, bad: dict[str, object]) -> None:
    assert "error" in bench.run(**bad)
    assert not bench.calls
    assert not (bench.path / "out").exists()
