"""Offline reports must remain inert, complete and independent of the current directory."""

import json
from pathlib import Path

import pytest

from hotkernel.cpu.host import cpu_env
from hotkernel.cpu.report import report_cpu


def test_no_diagnostic_env_leak(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HK_STAGES", "1")
    assert "HK_STAGES" not in cpu_env()


def test_offline_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    data = {
        "plan": {"name": "замер </script><img src=x>"},
        "trials": [],
        "checks": [],
        "schema": 1,
    }
    Path("data.json").write_text(json.dumps(data))
    result = report_cpu(["data.json", "data.json"], "nested/report.html")
    assert result["workloads"] == 2
    html = Path(result["report"]).read_text()
    assert "__HOTKERNEL_" not in html
    assert "renderGraph" in html
    assert "<img" not in html
    assert "connect-src 'none'" in html
    embedded = html.split('id="runs">', 1)[1].split("</script>", 1)[0]
    assert json.loads(embedded) == [data, data]
    assert "error" in report_cpu(["data.json"], "nested/report.html")
    assert "error" in report_cpu(["data.json"], "unsafe.txt")
    assert "error" in report_cpu([], "empty.html")


@pytest.mark.parametrize("text", ["{}", "null", "[", '{"schema": 1, "plan": {}, "trials": 3}'])
def test_invalid_search(tmp_path: Path, text: str) -> None:
    path = tmp_path / "wrong.json"
    path.write_text(text)
    output = tmp_path / "wrong.html"
    assert "error" in report_cpu([str(path)], str(output))
    assert not output.exists()
