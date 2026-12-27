"""Portable reports combine saved measurements without executing a workload."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from hotkernel import cli
from hotkernel.report import report_results

_SEARCH = {
    "schema": 1,
    "plan": {"name": "Энергия </script><img src=x>", "command": "energy {mode} {case}"},
    "baseline": {"mode": "portable"},
    "phase": "screen",
    "status": "running",
    "trials": [],
    "checks": [],
    "diagnostics": {},
}
_VERIFY = {
    "cpu": {"core": 2},
    "pairs_requested": 16,
    "baseline": {"median_ms": 25},
    "candidate": {"median_ms": 20},
    "verdict": "faster",
    "speedup": 1.25,
    "speedup_ci95": [1.2, 1.3],
    "output": {"bytes": 8000},
}
_PROFILE = {
    "event": "cycles:u",
    "cmd": ["taskset", "-c", "2", "energy", "asm"],
    "core": 2,
    "samples": 20,
    "hotspots": [{"symbol": "energy_asm", "dso": "energy", "samples": 12, "cycles_pct": 60}],
    "counters": {"cycles": 3200, "instructions": 4800, "branches": 20, "branch-misses": 1},
}
_MODEL = {
    "device": {"name": "RTX 4090", "sm": "sm_89"},
    "latency": {"n": 20, "p50_ms": 0.9, "p95_ms": 1.2},
    "profile": {
        "profiled_calls": 3,
        "kernels": [{"name": "project", "device_time_us": 900, "pct": 45, "calls": 3}],
        "total_kernel_time_us": 2000,
        "stages": [],
        "cpu_ops": [],
    },
}


def _write(path: Path, data: object) -> str:
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return str(path)


def test_mixed_report_keeps_inputs_inert_and_in_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*_: object, **__: object) -> None:
        pytest.fail("Rendering saved results must not launch a subprocess")

    monkeypatch.setattr("subprocess.Popen", fail)
    monkeypatch.chdir(tmp_path)
    runs = [_SEARCH, _MODEL, _VERIFY, _PROFILE]
    files = [_write(Path(f"{i}.json"), run) for i, run in enumerate(runs)]
    result = report_results(files, "nested/report.html")
    assert result["workloads"] == len(runs)
    html = Path(result["report"]).read_text(encoding="utf-8")
    assert "connect-src 'none'" in html
    assert '<html lang="en">' in html
    assert "font-src data:" in html
    assert html.count("data:font/woff2;base64,") == 2
    assert "The Inter Project Authors" in html
    assert "IBM Corp." in html
    assert "__HOTKERNEL_" not in html
    assert "</script><img src=x>" not in html
    payload = re.search(r'id="runs"[^>]*>(.*?)</script>', html, re.DOTALL)
    assert payload is not None
    assert json.loads(payload[1]) == runs


@pytest.mark.parametrize(
    "raw", [b"", b"{", b"[]", b"{}", b'{"schema":1,"trials":[]}', b'{"profile":0,"latency":{}}']
)
def test_invalid_result_aborts_entire_report(tmp_path: Path, raw: bytes) -> None:
    bad = tmp_path / "bad.json"
    bad.write_bytes(raw)
    output = tmp_path / "report.html"
    files = [_write(tmp_path / "verify.json", _VERIFY), str(bad)]
    assert "error" in report_results(files, str(output))
    assert not output.exists()


def test_report_needs_inputs_and_an_unused_html_path(tmp_path: Path) -> None:
    files = [_write(tmp_path / "model.json", _MODEL)]
    output = tmp_path / "report.html"
    assert "error" in report_results([], str(output))
    assert not output.exists()
    wrong = output.with_suffix(".txt")
    assert "error" in report_results(files, str(wrong))
    assert not wrong.exists()
    output.write_text("preserve")
    assert "error" in report_results(files, str(output))
    assert output.read_text() == "preserve"


def test_report_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    files = [_write(tmp_path / "profile.json", _PROFILE), _write(tmp_path / "model.json", _MODEL)]
    output = tmp_path / "report.html"
    monkeypatch.setattr("sys.argv", ["hotkernel", "report", *files, "--output", str(output)])
    with pytest.raises(SystemExit) as result:
        cli.main()
    assert result.value.code == 0
    data = json.loads(capsys.readouterr().out)
    assert data["workloads"] == len(files)
    assert Path(data["report"]).samefile(output)
