"""Saved profiles can be explained and visualized without invoking a workload."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from hotkernel.explain import explain_result
from hotkernel.profiling.insights import inspect_nsight
from hotkernel.report import report_results


def _json(path: Path, **fields: Any) -> str:  # noqa: ANN401
    path.write_text(json.dumps(fields))
    return str(path)


def test_timed_range_wins_without_opening_embedded_paths(tmp_path: Path) -> None:
    row = {"name": "run", "time_pct": 100, "calls": 1, "total_ns": 120000}
    path = _json(
        tmp_path / "capture.json",
        tool="nsys",
        sqlite_file="nonexistent.sqlite",
        report="nonexistent.nsys-rep",
        top=[dict(row, name="setup")],
        timed={"range": "hotkernel:timed", "kernels": [row]},
        memory_transfers={"copies": [{"direction": "setup only"}]},
    )
    result = inspect_nsight(path)
    assert "hotkernel:timed" in result["diagnosis"]["scope"]
    assert result["diagnosis"]["hotspot"]["label"] == "run"
    assert "error" in inspect_nsight(path, view="timeline")
    output = tmp_path / "report.html"
    assert report_results([path], str(output))["workloads"] == 1
    assert "setup only" not in output.read_text()


def test_mixed_html_embeds_matching_agent_evidence_and_inert_labels(tmp_path: Path) -> None:
    hazard = "</script><img src=x>"
    row = {"name": hazard, "metrics": {"dram_throughput_pct": 0}, "id": "42", "duration_us": 1}
    saved = _json(tmp_path / "result.json", tool="ncu", top=[row], n_launches=2)
    result = explain_result(saved)
    assert result["diagnosis"]["missing"] == ["sm_throughput_pct"]
    assert result["diagnosis"]["hotspot"]["metrics"]["dram_throughput_pct"] == 0
    assert "1 of 2" in result["summary"]
    output = tmp_path / "mixed.html"
    fixture = Path(__file__).parent / "fixtures/nsys_cuda_gpu_kern_sum.csv"
    assert report_results([saved, str(fixture)], str(output))["workloads"] == 2
    html = output.read_text()
    assert hazard not in html
    match = re.search(r'id="runs"[^>]*>(.*?)</script>', html, re.DOTALL)
    assert match
    compute, systems = json.loads(match[1])
    assert compute["brief"] == result
    assert systems["tool"] == "nsys"
    assert "__HOTKERNEL_" not in html
    assert "connect-src 'none'" in html


def test_agent_reports_measured_stalls_and_next_measurement(tmp_path: Path) -> None:
    row = {
        "name": "gemm",
        "metrics": {"sm_throughput_pct": 42.9, "dram_throughput_pct": 48.68},
        "duration_us": 55.424,
        "triage": {"decision": "3"},
        "top_stalls": [{"reason": "math_pipe_throttle", "share_pct": 61.6}],
    }
    result = inspect_nsight(_json(tmp_path / "capture.json", tool="ncu", top=[row]))
    assert result["diagnosis"]["hotspot"]["top_stall"] == row["top_stalls"][0]
    assert "61.6% of stall cycles" in result["summary"]
    assert "source counters" in result["diagnosis"]["next_step"]


def test_comparison_by_configuration_excludes_untimed_launches(tmp_path: Path) -> None:
    def save(name: str, durations: list[int]) -> str:
        rows = [{"name": "gemm", "grid_size": "128", "duration_us": x} for x in durations]
        rows.extend([{"name": "gemm", "grid_size": name, "duration_us": 7}, {"name": "no time"}])
        return _json(tmp_path / name, tool="ncu", kernels=rows)

    before, after = save("before.json", [10, 90, 20]), save("after.json", [15])
    diff = inspect_nsight(after, baseline_file=before)["comparison"]
    assert (diff["matched"], diff["only_before"], diff["only_after"]) == (1, 1, 1)
    assert diff["rows"][0]["change_pct"] == -25
    assert "error" in inspect_nsight(after, view="kernels", order_by="sm")
    assert "error" in inspect_nsight(after, view="kernels", limit=101)


@pytest.mark.parametrize(
    "data",
    [
        {"tool": "ncu", "top": []},
        {"tool": "nsys", "kernels": [{"name": "invalid"}]},
        {"tool": "ncu", "kernels": [{"name": "x", "metrics": {"dram_bytes": "many"}}]},
        {"tool": "ncu", "kernels": [{"name": "x", "duration_us": -5}]},
    ],
)
def test_invalid_captures_do_not_create_reports(tmp_path: Path, data: dict[str, Any]) -> None:
    path = _json(tmp_path / "broken.json", **data)
    output = tmp_path / "broken.html"
    assert "error" in inspect_nsight(path)
    assert "error" in explain_result(path)
    assert "error" in report_results([path], str(output))
    assert not output.exists()
