"""Check advice from saved measurements through the Python, CLI and offline MCP interfaces."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import anyio
import pytest
from mcp import ClientSession, StdioServerParameters, stdio_client, types

from hotkernel.explain import explain_result
from hotkernel.mcp_results import text_response
from hotkernel.models.diagnosis import diagnose_model
from hotkernel.report import report_results
from hotkernel.suggestions import suggest_optimizations

_FIXTURES = Path(__file__).parent / "fixtures"
_OFFLINE = ["-m", "hotkernel.cli", "--offline"]
Row = dict[str, Any]


def _stage(name: str, us: int, op: str) -> Row:
    return {"name": name, "cpu_time_us": us, "device_time_us": 0, "operations": [op]}


def _model() -> Row:
    return {
        "device": {"name": "Test GPU"},
        "latency": {"n": 10, "p50_ms": 2, "p95_ms": 3},
        "profile": {
            "profiled_calls": 2,
            "kernels": [{"name": "matmul", "device_time_us": 420}],
            "cpu_stages": [
                _stage("preprocess", 240, "upsample_bilinear2d"),
                _stage("postprocess", 120, "argmax"),
            ],
            "stage_locations": {"preprocess": {"file": "model.py", "line": 19}},
        },
    }


def _candidate() -> Row:
    return {
        "correct": True,
        "comparison": {
            "verdict": "faster",
            "speedup": 2,
            "baseline_all_ok": True,
            "candidate_all_ok": True,
            "baseline": {"samples_ms": [2.0] * 10},
            "candidate": {"samples_ms": [1.0] * 10},
        },
        "profile": {
            "profiled_calls": 3,
            "kernels": [{"name": "matmul", "device_time_us": 600}],
            "cpu_stages": [_stage("postprocess", 75, "topk")],
        },
    }


def _save(folder: Path, data: Row) -> str:
    path = folder / "result.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return str(path)


def _check_actions(result: Row) -> None:
    assert result["actions"]
    for action in result["actions"]:
        for key in ("title", "evidence", "change", "verify"):
            assert action[key]
            assert action[key] in result["summary"]


def test_saved_model_ranks_distinct_baseline_stages(tmp_path: Path) -> None:
    model = _model()
    path = _save(tmp_path, model)
    result = suggest_optimizations(path)
    assert result["variant"] == "baseline"
    assert "trial" not in result
    first, second = result["actions"]
    assert first["kind"] == "preprocess"
    assert first["measurements"]["cpu_us_per_call"] == 120
    assert first["location"] == {"file": "model.py", "line": 19}
    assert "model.py:19" in result["summary"]
    assert second["kind"] == "postprocess"
    _check_actions(result)
    assert suggest_optimizations(path, variant="candidate")["error"]
    assert json.loads(Path(path).read_text(encoding="utf-8")) == model


def test_auto_uses_remaining_work_in_checked_candidate_then_compile(tmp_path: Path) -> None:
    model = {**_model(), "candidate": _candidate(), "compile": _candidate()}
    result = suggest_optimizations(_save(tmp_path, model))
    assert result["variant"] == "candidate"
    assert result["trial"]["verdict"] == "faster"
    assert result["trial"]["faster_pairs"] == result["trial"]["pairs"] == 10
    assert "remaining" not in result["trial"]
    (action,) = result["actions"]
    assert action["operations"] == ["topk"]
    assert action["measurements"]["cpu_us_per_call"] == 25
    assert "model.py:19" not in result["summary"]
    _check_actions(result)
    model["candidate"]["correct"] = False
    path = _save(tmp_path, model)
    assert suggest_optimizations(path)["variant"] == "compile"
    assert suggest_optimizations(path, variant="candidate")["error"]
    model["compile"]["comparison"]["candidate_all_ok"] = False
    assert suggest_optimizations(_save(tmp_path, model))["variant"] == "baseline"


def test_missing_stages_require_measurement_or_validation(tmp_path: Path) -> None:
    model = _model()
    del model["profile"]["cpu_stages"]
    baseline = suggest_optimizations(_save(tmp_path, model))
    (action,) = baseline["actions"]
    assert action["kind"] == "measure"
    model["candidate"] = _candidate()
    del model["candidate"]["profile"]["cpu_stages"]
    result = suggest_optimizations(_save(tmp_path, model))
    assert result["variant"] == "candidate"
    (action,) = result["actions"]
    assert action["kind"] == "validation"
    _check_actions(result)


def test_explain_roundtrip_keeps_checked_trial_and_baseline_actions(tmp_path: Path) -> None:
    path = _save(tmp_path, {**_model(), "candidate": _candidate()})
    trial = suggest_optimizations(path)
    baseline = suggest_optimizations(path, variant="baseline")
    short = explain_result(path)
    path = _save(tmp_path, short)
    assert explain_result(path) == short
    assert suggest_optimizations(path) == trial
    assert suggest_optimizations(path, variant="baseline") == baseline
    without_text = {k: v for k, v in short.items() if k != "summary"}
    assert explain_result(_save(tmp_path, without_text)) == short


@pytest.mark.parametrize("verdict", ["slower", "inconclusive"])
def test_nonwinning_candidate_prioritizes_validation(tmp_path: Path, verdict: str) -> None:
    candidate = _candidate()
    candidate["comparison"] = {"verdict": verdict}
    result = suggest_optimizations(_save(tmp_path, {**_model(), "candidate": candidate}))
    assert result["trial"]["verdict"] == verdict
    (action,) = result["actions"]
    assert action["kind"] == "validation"
    assert action["change"] == result["trial"]["next_check"]
    _check_actions(result)


@pytest.mark.parametrize(
    ("filename", "kind", "measurement"),
    [("nsys_cuda_gpu_kern_sum.csv", "kernel", "97.7%"), ("ncu_raw.csv", "memory", "92")],
)
def test_nsight_advice_keeps_profile_evidence(
    tmp_path: Path, filename: str, kind: str, measurement: str
) -> None:
    path = str(_FIXTURES / filename)
    result = suggest_optimizations(path)
    assert result["variant"] == "baseline"
    lead = result["actions"][0]
    assert lead["kind"] == kind
    assert measurement in lead["evidence"]
    assert "scenario" not in lead
    _check_actions(result)
    assert suggest_optimizations(_save(tmp_path, explain_result(path))) == result


@pytest.mark.parametrize(
    "raw",
    [
        "{",
        "[]",
        '{"latency": {}, "profile": {}}',
        '{"source":"analyze_model", "latency": {}, "profile": {}, "diagnosis": {}}',
    ],
)
def test_bad_file_returns_only_an_error(tmp_path: Path, raw: str) -> None:
    path = tmp_path / "broken.json"
    path.write_text(raw, encoding="utf-8")
    assert explain_result(str(path))["error"]
    result = suggest_optimizations(str(path))
    assert result.keys() == {"error"}
    assert result["error"]


def test_cpu_profile_does_not_trigger_gpu_suggestions(tmp_path: Path) -> None:
    path = _save(tmp_path, {"event": "cycles:u", "core": 2, "samples": 0, "hotspots": []})
    result = suggest_optimizations(path)
    assert "explain_result" in result["error"]
    assert "actions" not in result


def _cli(path: str, *args: str, code: int = 0) -> str:
    proc = subprocess.run(  # noqa: S603 -- local CLI and temporary profile
        [sys.executable, *_OFFLINE, "suggest", path, *args],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == code, (proc.stdout, proc.stderr)
    return proc.stdout.strip()


def test_cli_variant_limit_and_output_modes(tmp_path: Path) -> None:
    path = _save(tmp_path, {**_model(), "candidate": _candidate()})
    args = ("--variant", "baseline", "--limit", "1")
    limited = json.loads(_cli(path, *args, "--json"))
    assert limited["variant"] == "baseline"
    (action,) = limited["actions"]
    assert action["kind"] == "preprocess"
    assert _cli(path, *args, "--summary") == limited["summary"].strip()
    assert action["title"] in _cli(path, *args, "--visual")
    assert json.loads(_cli(path, "--limit", "0", "--json", code=1))["error"]
    assert json.loads(_cli(path, "--variant", "compile", "--json", code=1))["error"]


def test_mcp_plain_model_result_has_readable_text_and_full_profile() -> None:
    data = _model()
    data["diagnosis"] = diagnose_model(data)
    result = anyio.run(text_response(lambda: data))
    assert result.structured_content == data
    (content,) = result.content
    assert isinstance(content, types.TextContent)
    assert "Test GPU" in content.text
    assert "model.py:19" in content.text
    assert not content.text.startswith("{")


async def _session(path: str) -> None:
    params = StdioServerParameters(command=sys.executable, args=_OFFLINE)
    async with stdio_client(params) as (read, write), ClientSession(read, write) as client:
        await client.initialize()
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}
        assert "compare_hub" not in tools
        tool = tools["suggest_optimizations"]
        assert tool.output_schema is not None
        assert tool.input_schema["required"] == ["result_file"]
        args = tool.input_schema["properties"]
        assert set(args["variant"]["enum"]) == {"baseline", "candidate", "compile", "auto"}
        assert args["limit"]["default"] == 3
        assert tool.annotations is not None
        assert tool.annotations.read_only_hint is True
        assert tool.annotations.idempotent_hint is True
        assert tool.annotations.open_world_hint is False
        analyze = tools["analyze_model"]
        assert analyze.annotations is None or analyze.annotations.read_only_hint is not True
        assert "script" in analyze.input_schema["required"]
        for limit in (1, 6):
            result = await client.call_tool(tool.name, {"result_file": path, "limit": limit})
            assert isinstance(result, types.CallToolResult)
            assert result.structured_content == suggest_optimizations(path, limit=limit)
            assert result.is_error == (limit == 6)
            (content,) = result.content
            assert isinstance(content, types.TextContent)
            assert (
                content.text == result.structured_content["error" if result.is_error else "summary"]
            )


def test_offline_mcp_suggestions(tmp_path: Path) -> None:
    path = _save(tmp_path, {**_model(), "candidate": _candidate()})
    anyio.run(_session, path)


@pytest.mark.parametrize(
    "flag", ["correct", "contract_mismatch", "baseline_all_ok", "stream_escape"]
)
def test_invalid_comparisons_cannot_surface_as_speedups(tmp_path: Path, flag: str) -> None:
    trial = _candidate()
    if flag == "correct":
        trial[flag] = False
    else:
        trial["comparison"][flag] = False if flag == "baseline_all_ok" else ["invalid"]
    path = _save(tmp_path, {**_model(), "candidate": trial})
    replay = explain_result(path)
    assert "error" in replay["candidate"]
    assert "faster" not in replay["summary"]
    assert "trials" not in replay["diagnosis"]
    assert suggest_optimizations(path)["variant"] == "baseline"


def test_rank_top_cpu_roundtrip_and_offer_distinct_output_and_layout_changes(
    tmp_path: Path,
) -> None:
    report = _model()
    trace = report["profile"]
    trace.update(
        kernels=[{"name": "Memcpy DtoH", "device_time_us": 30}],
        roundtrips=[
            {
                "name": "offset",
                "pairs": 2,
                "dtoh_us": 20,
                "htod_us": 8,
                "cpu_time_us": 500,
                "operations": ["add_"],
            }
        ],
        downloads=[{"name": "download", "copies": 64, "dtoh_us": 10, "cpu_time_us": 90}],
    )
    layout = _stage("preprocess: layout", 80, "permute")
    layout["operations"].append("contiguous")
    trace["cpu_stages"].append(layout)
    path = _save(tmp_path, report)
    primary = suggest_optimizations(path)["actions"]
    assert [a["kind"] for a in primary] == ["roundtrip", "preprocess", "postprocess"]
    full = suggest_optimizations(path, limit=5)["actions"]
    assert full[:3] == primary
    assert [a["title"] for a in full[3:]] == ["Batch output downloads", "Check the input layout"]


def test_paired_summary_includes_timing_even_when_more_work_remains(tmp_path: Path) -> None:
    trial = _candidate()
    for name, ms in (("baseline", 2), ("candidate", 1)):
        trial["comparison"][name]["mean_ms"] = ms
    result = suggest_optimizations(_save(tmp_path, {**_model(), "candidate": trial}))
    assert "2 → 1 ms" in result["summary"]
    assert "95% interval 1 to 1 ms" in result["summary"]
    assert result["trial"]["mean_ms"] == {"before": 2, "after": 1}


def test_report_briefs_match_cli_for_each_variant(tmp_path: Path) -> None:
    model = {**_model(), "candidate": _candidate(), "compile": _candidate()}
    model["profile"]["cpu_stages"][0]["name"] = "preprocess: </script><em>example"
    raw = _save(tmp_path, model)
    dest = tmp_path / "timings.html"
    assert report_results([raw], str(dest))["workloads"] == 1
    html = dest.read_text()
    assert "</script><em>example" not in html
    (view,), _ = json.JSONDecoder().raw_decode(html.partition("const modelViews = ")[2])
    assert set(view["briefs"]) == {"baseline", "candidate", "compile"}
    for key in view["briefs"]:
        assert view["briefs"][key] == suggest_optimizations(raw, variant=key)["summary"]
