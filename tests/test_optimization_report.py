"""Standalone model precision reports keep screening separate from held-out checks."""

from __future__ import annotations

import json
from copy import deepcopy
from typing import TYPE_CHECKING, Any

import pytest

from hotkernel.report import render_report, report_results

if TYPE_CHECKING:
    from pathlib import Path

_TRIAL: dict[str, Any] = {
    "precision": "fp16",
    "backend": "torch.addmm(fp16)",
    "status": "faster",
    "timing": {
        "pairs": 16,
        "baseline": {"mean_ms": 8.4, "p95_ms": 11.6},
        "candidate": {"mean_ms": 2.0, "p95_ms": 3.4},
        "speedup": 4.2,
        "speedup_ab": 4.1,
        "speedup_ba": 4.3,
        "speedup_ci95": [4.0, 4.5],
    },
    "quality": {
        "samples": 256,
        "passed": True,
        "agreement": {"same_top1": 0.99, "ranked_top5": 0.63},
        "metrics": {
            "top1": {"baseline": 0.82, "candidate": 0.82, "loss": 0.0},
            "top5": {"baseline": 0.95, "candidate": 0.96, "loss": -0.01},
        },
    },
}


@pytest.fixture
def result() -> dict[str, Any]:
    return {
        "kind": "optimization",
        "device": {"name": "RTX 4090"},
        "status": "confirmed",
        "selected": "fp16",
        "max_loss": 0.0,
        "diagnosis": {
            "headline": "FP16 sped up held-out inference by 4.20\N{MULTIPLICATION SIGN}",
            "scope": "16 paired batches · 256 held-out samples",
            "evidence": ["Matrix multiplication led the CUDA trace."],
            "limitations": ["CUDA events may overlap."],
        },
        "trials": [
            deepcopy(_TRIAL),
            {"precision": "fp8", "backend": "", "status": "unsupported", "reason": "No FP8"},
            {"precision": "int8", "backend": "", "status": "error", "reason": "Failed to load"},
        ],
        "holdout": deepcopy(_TRIAL),
    }


def test_optimization_and_model_in_same_offline_report(
    result: dict[str, Any], tmp_path: Path
) -> None:
    marker = "</script><img src=x onerror=alert(1)>"
    movement = {"transfers": {}, "views": {marker: {"calls_per_call": 1}}}
    result["profile"] = result["holdout"]["profile"] = {"movement": movement, "cuda_events": 1}
    result["trials"][1]["reason"] = marker
    for trial in (result["holdout"], result["trials"][0]):
        trial["quality"]["metrics"][marker] = _TRIAL["quality"]["metrics"]["top1"]
    model = {
        "device": result["device"],
        "latency": {"n": 8, "p50_ms": 8.1, "p95_ms": 10.2},
        "profile": {"kernels": []},
    }
    saved = tmp_path / "optimization.json"
    saved.write_text(json.dumps(result))
    source = tmp_path / "model.json"
    source.write_text(json.dumps(model))
    output = tmp_path / "report.html"
    report = report_results([str(saved), str(source)], str(output))
    assert report["workloads"] == 2
    html = output.read_text(encoding="utf-8")
    assert marker not in html
    assert "__HOTKERNEL_" not in html
    assert "connect-src 'none'" in html
    assert 'const kinds = ["optimization", "model"]' in html
    assert "function showOptimization(" in html
    assert "Data movement" in html
    assert "Operations by name" in html
    assert ".opt-trial" in html
    payload = html.split('id="runs">', 1)[1].split("</script>", 1)[0]
    assert json.loads(payload) == [result, model]


def test_optional_architecture_advice_is_inert_in_mixed_report(
    result: dict[str, Any], tmp_path: Path
) -> None:
    marker = "</script><img src=x onerror=alert(1)>"
    advised = {
        **result,
        "architecture": {
            "sm": "sm_89",
            "family": "Ada",
            "native": ["fp16", "fp8", "int8"],
            "suggested": ["fp32", "fp16"],
            "skipped": [{"precision": "fp8", "reason": marker}],
            "advice": {
                "title": "Use the verified FP16 path",
                "evidence": "Both execution orders were faster.",
                "change": "Keep the existing retrieval index.",
                "verify": marker,
            },
        },
    }
    output = tmp_path / "architectures.html"
    assert render_report([advised, result], str(output))["workloads"] == 2
    html = output.read_text(encoding="utf-8")
    assert marker not in html
    assert "optimizationAdvice(run.architecture)" in html
    assert "Evidence and checks" in html
    payload = html.split('id="runs">', 1)[1].split("</script>", 1)[0]
    assert json.loads(payload) == [advised, result]


@pytest.mark.parametrize("held", [None, "rejected", "slower", "inconclusive", "error"])
def test_keep_baseline_on_failed_or_missing_holdout(
    result: dict[str, Any], held: str | None, tmp_path: Path
) -> None:
    result.update(status="keep_baseline", selected=None)
    result["diagnosis"]["headline"] = "Keep the FP32 baseline"
    if held is None:
        result["trials"].pop(0)
        result["holdout"] = None
    else:
        check = result["holdout"]
        check["status"] = held
        if held == "error":
            del check["quality"], check["timing"]
        elif held == "rejected":
            check["quality"]["passed"] = False
            check["quality"]["metrics"]["top1"].update(candidate=0.79, loss=0.03)
        else:
            check["timing"].update(
                speedup=0.8, speedup_ci95=[0.7, 0.9 if held == "slower" else 1.1]
            )
            check["timing"]["candidate"]["mean_ms"] = 10.5
    output = tmp_path / "report.html"
    assert render_report([result], str(output))["workloads"] == 1
    assert "Keep the FP32 baseline" in output.read_text(encoding="utf-8")


def test_agreement_can_fail_with_no_accuracy_loss(result: dict[str, Any], tmp_path: Path) -> None:
    result.update(status="keep_baseline", selected=None, min_agreement=0.95)
    result["diagnosis"]["headline"] = "Keep the FP32 baseline"
    result["trials"][0]["quality"]["agreement"]["ranked_top5"] = 0.99
    result["holdout"]["status"] = "rejected"
    result["holdout"]["quality"]["passed"] = False
    output = tmp_path / "report.html"
    assert render_report([result], str(output))["workloads"] == 1
    html = output.read_text(encoding="utf-8")
    assert "Required agreement" in html
    assert "opt-match" in html


@pytest.fixture
def generation(result: dict[str, Any]) -> dict[str, Any]:
    result.update(
        reference_label="Transformers BF16",
        selected="cuda-graph",
        generated_tokens_per_sample=32,
        min_agreement=1.0,
    )
    for row in (result["trials"][0], result["holdout"]):
        row.update(precision="cuda-graph", backend="Static cache")
        row["quality"].update(
            samples=16,
            agreement={"exact_sequence": 1.0},
            metrics={"next_token_accuracy": {"baseline": 0.5, "candidate": 0.5, "loss": 0.0}},
        )
        for side in ("baseline", "candidate"):
            stats = row["timing"][side]
            stats["p50_ms"] = stats["mean_ms"]
            if row is result["holdout"]:
                stats["tokens_per_second"] = 32_000 / stats["mean_ms"]
    return result


def test_report_generation_and_first_token(generation: dict[str, Any], tmp_path: Path) -> None:
    first = deepcopy(generation)
    first["generated_tokens_per_sample"] = 1
    for side in ("baseline", "candidate"):
        first["holdout"]["timing"][side]["tokens_per_second"] /= 32
    output = tmp_path / "report.html"
    assert render_report([generation, first], str(output))["workloads"] == 2
    html = output.read_text(encoding="utf-8")
    assert "Time to first token" in html
    assert "Tokens/s" in html
    assert "Fused CUDA Graph" in html


def _assert_invalid(data: dict[str, Any], tmp_path: Path, path: str, value: object) -> None:
    record = data
    *parents, field = path.split(".")
    for name in parents:
        record = record[name]
    record[field] = value
    output = tmp_path / "invalid.html"
    assert "error" in render_report([data], str(output))
    assert not output.exists()


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("generated_tokens_per_sample", True),
        ("generated_tokens_per_sample", 0),
        ("generated_tokens_per_sample", 1.5),
        ("generated_tokens_per_sample", 8),
        ("reference_label", "  "),
        ("reference_label", []),
        ("holdout.quality.samples", 48),
        ("holdout.timing.baseline.tokens_per_second", 500),
        ("holdout.timing.candidate.tokens_per_second", -0.01),
    ],
)
def test_reject_invalid_generation(
    generation: dict[str, Any], tmp_path: Path, key: str, value: object
) -> None:
    _assert_invalid(generation, tmp_path, key, value)


@pytest.mark.parametrize("median", [None, 0, True, 6.0])
def test_first_token_requires_valid_median(
    generation: dict[str, Any], tmp_path: Path, median: object
) -> None:
    generation.update(
        generated_tokens_per_sample=1, status="keep_baseline", selected=None, holdout=None
    )
    generation["trials"][0]["timing"]["candidate"]["p50_ms"] = median
    assert "error" in render_report([generation], str(tmp_path / "invalid.html"))


@pytest.mark.parametrize(
    ("path", "invalid"),
    [
        ("max_loss", True),
        ("min_agreement", 1.1),
        ("min_agreement", 0.95),
        ("selected", "int8"),
        ("holdout", None),
        ("holdout.status", "rejected"),
        ("holdout.quality.passed", False),
        ("holdout.quality.agreement.ranked_top5", -0.1),
        ("holdout.quality.metrics", {}),
        ("holdout.quality.metrics.top1.loss", "0.01"),
        ("holdout.quality.metrics.top1.candidate", 1.01),
        ("holdout.timing.speedup_ci95", [0.9, 4.5]),
        ("holdout.timing.speedup_ci95", [4.5, 4.0]),
        ("holdout.timing.speedup", 7.0),
        ("holdout.timing.pairs", 1),
        ("holdout.timing.pairs", 4),
        ("holdout.timing.pairs", 7),
        ("holdout.timing.speedup_ab", 0.9),
        ("holdout.timing.speedup_ba", 1.0),
        ("holdout.backend", "changed runtime"),
        ("holdout.timing.baseline.p95_ms", float("nan")),
        ("holdout.timing.candidate.mean_ms", 0),
        ("diagnosis.evidence", "missing list"),
        ("trials", [{}]),
        ("trials", []),
    ],
)
def test_reject_invalid_confirmations(
    result: dict[str, Any], tmp_path: Path, path: str, invalid: object
) -> None:
    _assert_invalid(result, tmp_path, path, invalid)


@pytest.mark.parametrize("failure", ["quality", "precision", "timing", "status"])
def test_finalist_must_pass_development(
    result: dict[str, Any], tmp_path: Path, failure: str
) -> None:
    trial = result["trials"][0]
    if failure == "quality":
        trial["quality"]["passed"] = False
    elif failure == "timing":
        trial["timing"]["speedup_ba"] = 0.9
    elif failure == "precision":
        trial["precision"] = "fp32"
    else:
        trial["status"] = "inconclusive"
    assert "error" in render_report([result], str(tmp_path / "report.html"))


@pytest.mark.parametrize("field", ["metrics", "agreement", "speedup_ba"])
def test_confirmation_cannot_drop_required_evidence(
    result: dict[str, Any], tmp_path: Path, field: str
) -> None:
    result["min_agreement"] = 0.5
    if field == "speedup_ba":
        del result["holdout"]["timing"][field]
    else:
        result["holdout"]["quality"][field].popitem()
    assert "error" in render_report([result], str(tmp_path / "invalid.html"))
