"""Offline paired timings from examples/launch_overhead.py."""

from __future__ import annotations

import json
import math
import re
from typing import TYPE_CHECKING, Any

import pytest

from hotkernel.explain import explain_result
from hotkernel.profiling.benchmark import summarize_graph
from hotkernel.report import report_results

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def run() -> dict[str, Any]:
    return {
        "benchmark": "cuda_graph",
        "mode": "compare",
        "device": "GPU",
        "shape": [32, 512],
        "checks": 3,
        "correct": True,
        "steps_per_sample": 50,
        "caveats": ["Fixed input shape."],
        "pairs": [
            {"first": "graph" if i % 2 else "eager", "eager_us": a, "graph_us": b, "speedup": 9}
            for i, (a, b) in enumerate([(4, 2), (20, 10), (6, 1)] * 7)
        ],
    }


def test_paired_ratio_is_recomputed_from_timings(run: dict[str, Any]) -> None:
    run.update(speedup=9, speedup_ci95=[8, 10], eager_p50_us=90, graph_p50_us=10, verdict="slower")
    result = summarize_graph(run)
    assert result["verdict"] == "faster"
    assert result["pairs_count"] == 21
    assert result["speedup"] == 2
    assert result["speedup_ci95"] == [2, 6]
    assert result["eager_p50_us"] == 6
    assert result["graph_p50_us"] == 2
    assert result["summary"].startswith(result["headline"])
    for key in ("device", "shape", "correct", "checks", "steps_per_sample", "caveats"):
        assert result[key] == run[key]


@pytest.mark.parametrize(
    ("lower", "verdict"),
    [(0.5, "slower"), (10 / 16, "inconclusive"), (10 / 6, "inconclusive"), (2.0, "faster")],
)
def test_interval_endpoints_decide_verdict(run: dict[str, Any], lower: float, verdict: str) -> None:
    for i, pair in enumerate(run["pairs"]):
        pair.update(eager_us=lower * (i + 1), graph_us=10)
    result = summarize_graph(run)
    assert result["speedup_ci95"] == pytest.approx([0.6 * lower, 1.6 * lower])
    assert result["verdict"] == verdict


def test_correctness_failure_overrides_fast_timings(run: dict[str, Any]) -> None:
    result = summarize_graph({**run, "correct": False})
    assert result["verdict"] == "incorrect"
    assert "mismatch" in result["summary"]
    assert "reduced" not in result["summary"]


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("mode", "eager"),
        ("benchmark", "other"),
        ("correct", 1),
        ("checks", False),
        ("steps_per_sample", 0),
        ("shape", [0]),
        ("shape", []),
        ("device", "  "),
        ("caveats", ["ok", {}]),
        ("pairs", [{"eager_us": 4, "graph_us": 2}] * 20),
        ("pairs", [None] * 21),
    ],
)
def test_invalid_benchmark(run: dict[str, Any], key: str, value: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        summarize_graph({**run, key: value})


@pytest.mark.parametrize("bad", [0, -1, False, None, "1", math.nan, math.inf, 10**400])
def test_bad_time_in_last_pair(run: dict[str, Any], bad: object) -> None:
    run["pairs"][-1]["graph_us"] = bad
    with pytest.raises((TypeError, ValueError), match="graph_us"):
        summarize_graph(run)


def test_ratio_must_be_representable(run: dict[str, Any]) -> None:
    run["pairs"][0].update(eager_us=1e308, graph_us=1e-308)
    with pytest.raises(ValueError, match="ratio"):
        summarize_graph(run)


def test_offline_report_uses_verified_numbers_and_inert_labels(
    run: dict[str, Any], tmp_path: Path
) -> None:
    run.update(speedup=80, device="</script><img src=x>")
    path = tmp_path / "timings.json"
    path.write_text(json.dumps(run))
    summary = explain_result(str(path))
    assert summary["speedup"] == 2
    output = tmp_path / "chart.html"
    assert report_results([str(path)], str(output))["workloads"] == 1
    html = output.read_text()
    assert run["device"] not in html
    assert "connect-src 'none'" in html
    match = re.search(r'id="runs"[^>]*>(.*?)</script>', html, re.DOTALL)
    assert match
    (body,) = json.loads(match[1])
    assert body["summary"] == summary["summary"]
    assert body["speedup"] == summary["speedup"]
    assert len(body["pairs"]) == summary["pairs_count"]


def test_invalid_samples_reject_report(run: dict[str, Any], tmp_path: Path) -> None:
    run["pairs"][0]["graph_us"] = 0
    path = tmp_path / "timings.json"
    path.write_text(json.dumps(run))
    output = tmp_path / "chart.html"
    assert "error" in explain_result(str(path))
    assert "error" in report_results([str(path)], str(output))
    assert not output.exists()
