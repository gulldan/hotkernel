"""Exercise terminal detection, explicit formats and report writes via the CLI."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from hotkernel import cli


def _run(*args: str, tty: bool = False, exit_code: int = 0) -> str:
    output = io.StringIO()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(output, "isatty", lambda: tty)
        patch.setattr(sys, "stdout", output)
        patch.setattr(sys, "argv", ["hotkernel", *args])
        with pytest.raises(SystemExit) as status:
            cli.main()
    assert status.value.code == exit_code, output.getvalue()
    return output.getvalue()


@pytest.fixture
def profile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """Use a real saved profile with no dependency on the host's terminal or perf."""
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    path = tmp_path / "profile.json"
    data = {
        "core": 3,
        "event": "cycles:u",
        "samples": 80,
        "hotspots": [{"dso": "audio", "symbol": "sum_frames", "samples": 60, "cycles_pct": 75}],
        "counters": {"instructions": 500, "cycles": 400, "branches": 120, "branch-misses": 1},
    }
    path.write_text(json.dumps(data))
    return str(path)


def test_pipe_defaults_to_json_and_explicit_formats_override_tty(profile: str) -> None:
    piped = json.loads(_run("explain", profile))
    assert piped["source"] == "profile_cpu"
    assert json.loads(_run("explain", profile, "--json", tty=True)) == piped
    assert _run("explain", profile, "--summary", tty=True).strip() == piped["summary"]
    forced = _run("explain", profile, "--visual")
    assert "sum_frames" in forced
    assert "█" in forced
    assert "\033[" not in forced


@pytest.mark.parametrize("disable_color", ["", "NO_COLOR", "TERM"])
def test_terminal_keeps_bars_without_color(
    profile: str, monkeypatch: pytest.MonkeyPatch, disable_color: str
) -> None:
    if disable_color:
        monkeypatch.setenv(disable_color, "dumb" if disable_color == "TERM" else "1")
    text = _run("explain", profile, tty=True)
    assert "75 %" in text
    assert "█" in text
    assert ("\033[" in text) == (not disable_color)


def test_analyze_writes_html_and_keeps_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def analyze(script: str, **_: object) -> dict[str, Any]:
        assert script == "model.py"
        return {
            "device": {"name": "RTX 4090"},
            "latency": {"n": 10, "p50_ms": 1.1, "p95_ms": 2.2},
            "profile": {
                "profiled_calls": 2,
                "kernels": [{"name": "projection_kernel", "device_time_us": 34, "pct": 25}],
            },
        }

    monkeypatch.setattr(cli, "analyze_model", analyze)
    path = tmp_path / "report.html"
    data = json.loads(_run("analyze", "model.py", "--html", str(path)))
    assert Path(data["report"]).samefile(path)
    assert data["latency"]["p50_ms"] == 1.1
    assert "projection_kernel" in path.read_text(encoding="utf-8")


def test_existing_report_stops_before_analysis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli, "analyze_model", lambda **_: pytest.fail("Unexpected model run"))
    path = tmp_path / "report.html"
    path.write_text("existing report")
    failure = json.loads(_run("analyze", "model.py", "--html", str(path), exit_code=1))
    assert "error" in failure
    assert path.read_text() == "existing report"


def test_failed_analysis_exits_without_html(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli, "analyze_model", lambda **_: {"error": "missing profile"})
    path = tmp_path / "failed.html"
    output = _run("analyze", "model.py", "--html", str(path), exit_code=1)
    assert "missing profile" in json.loads(output)["error"]
    assert not path.exists()
