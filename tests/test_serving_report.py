"""Saved serving reports only endorse configurations that passed the replay checks."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest

from hotkernel.report import render_report, report_results

if TYPE_CHECKING:
    from pathlib import Path

Record = dict[str, Any]


def _trial(name: str, status: str, rate: float, reason: str, misses: int = 0) -> Record:
    metrics = {
        "requests_per_second": rate,
        "tokens_per_second": rate * 47,
        "ttft_p50_ms": 6.23,
        "ttft_p95_ms": 11.7,
        "mean_ms": 185,
        "p50_ms": 169,
        "p95_ms": 329,
        "limit_hits": 14,
        "total": 120,
    }
    return {
        "name": name,
        "engine": name.split(maxsplit=1)[0].lower(),
        "settings": {"max_model_len": 4096, "graphs": {"sizes": [1, 2, 4, 8, 16]}},
        "version": "test",
        "status": status,
        "reason": reason,
        "speedup": rate / 64,
        "metrics": {**metrics, "total": 240, "limit_hits": 28},
        "rounds": [metrics, metrics.copy()],
        "quality": {"matches": 240 - misses, "total": 240, "repeatable": 120, "prompts": 120},
    }


def _result() -> Record:
    baseline = _trial("vLLM tuned", "baseline", 64, "Reference configuration")
    baseline["recheck"] = {key: baseline[key] for key in ("quality", "rounds", "metrics")}
    return {
        "kind": "serving",
        "status": "confirmed",
        "selected": "vLLM chunk 512",
        "model": "LFM2.5-350M",
        "gpu": "NVIDIA GeForce RTX 4090",
        "concurrency": 16,
        "requests": 120,
        "repeats": 2,
        "min_speedup": 1.03,
        "workload_sha256": "f" * 64,
        "trials": [
            baseline,
            _trial("vLLM chunk 512", "confirmed", 68.6, "Exact responses"),
            _trial("vLLM compile + fuse", "rejected", 64.6, "Below the minimum in one pass"),
            {
                "name": "vLLM FlashInfer",
                "engine": "vllm",
                "settings": {"attention_config": {"backend": "FLASHINFER"}},
                "status": "failed",
                "reason": "The engine failed to start.",
            },
            _trial("SGLang tuned", "rejected", 71.5, "14 responses differed", 14),
            _trial("SGLang chunk 512", "rejected", 70.3, "10 responses differed", 10),
            _trial("SGLang serial schedule", "rejected", 69.2, "12 responses differed", 12),
        ],
    }


def test_serving_report_embeds_safe_data_and_mixed_views(tmp_path: Path) -> None:
    data = _result()
    marker = "</script><img src=x onerror=alert(1)>"
    data["trials"][3]["reason"] = marker
    saved = tmp_path / "serving.json"
    saved.write_text(json.dumps(data))
    profile = tmp_path / "profile.json"
    profile.write_text(json.dumps({"event": "cycles:u", "hotspots": []}))
    output = tmp_path / "mixed.html"
    assert report_results([str(saved), str(profile)], str(output))["workloads"] == 2
    html = output.read_text(encoding="utf-8")
    assert marker not in html
    assert "connect-src 'none'" in html
    assert "__HOTKERNEL_" not in html
    assert 'const kinds = ["serving", "profile"]' in html
    assert "function showServing(" in html
    assert "ttft_p95_ms" in html
    assert "Exact outputs" in html


def test_serving_report_keeps_baseline_when_faster_outputs_differ(tmp_path: Path) -> None:
    data = _result()
    data.update(status="keep_baseline", selected=None)
    del data["trials"][1]
    output = tmp_path / "report.html"
    assert render_report([data], str(output))["report"] == str(output)


@pytest.mark.parametrize(
    ("section", "changes"),
    [
        ("quality", {"matches": 239}),
        ("quality", {"repeatable": 119}),
        ("metrics", {"requests_per_second": 50}),
        ("metrics", {"p95_ms": 332}),
        ("metrics", {"ttft_p95_ms": -1}),
    ],
)
def test_serving_rejects_contradictory_winner(
    tmp_path: Path, section: str, changes: Record
) -> None:
    data = _result()
    data["trials"][1][section].update(changes)
    output = tmp_path / "report.html"
    assert "optimize_serving" in render_report([data], str(output))["error"]
    assert not output.exists()


def test_serving_report_rejects_inflated_aggregate(tmp_path: Path) -> None:
    data = _result()
    trial = data["trials"][1]
    trial["speedup"] = 2
    trial["metrics"]["requests_per_second"] = 128
    output = tmp_path / "inflated.html"
    assert "optimize_serving" in render_report([data], str(output))["error"]
    assert not output.exists()
