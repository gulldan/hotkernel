"""Exercise precision selection, local reports and replay without a GPU workload."""

from __future__ import annotations

import io
import json
import sys
from contextlib import nullcontext, redirect_stdout
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock, patch

import anyio
import pytest
from mcp import ClientSession, StdioServerParameters, stdio_client, types

from hotkernel import cli, server
from hotkernel.device import info
from hotkernel.explain import explain_result
from hotkernel.runtime import interpreter, process
from hotkernel.suggestions import suggest_optimizations

if TYPE_CHECKING:
    from pathlib import Path

_PRECISIONS = ["fp32", "fp16", "fp8", "int8"]


def _trial() -> dict[str, Any]:
    return {
        "precision": "fp16",
        "backend": "test-backend",
        "status": "faster",
        "timing": {
            "pairs": 6,
            "baseline": {"mean_ms": 2, "p95_ms": 2.2},
            "candidate": {"mean_ms": 1, "p95_ms": 1.1},
            "speedup": 2,
            "speedup_ab": 2,
            "speedup_ba": 2,
            "speedup_ci95": [1.8, 2.2],
        },
        "quality": {
            "samples": 60,
            "passed": True,
            "agreement": {"same_label": 1.0},
            "metrics": {"accuracy": {"baseline": 0.9, "candidate": 0.9, "loss": 0}},
        },
    }


@pytest.fixture
def worker(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Keep the real optimization entry point, replacing only hardware access."""
    report = {
        "status": "confirmed",
        "selected": "fp16",
        "device": {"name": "Test GPU"},
        "profile": {"profiled_calls": 2, "kernels": [{"name": "gemm", "device_time_us": 42}]},
        "trials": [_trial()],
        "holdout": _trial(),
    }
    run = Mock(return_value=report)
    monkeypatch.setenv("HOTKERNEL_OFFLINE", "1")
    monkeypatch.setattr(process, "gpu_lock", nullcontext)
    monkeypatch.setattr(info, "gpu_readings", list)
    monkeypatch.setattr(interpreter, "run_torch_worker", run)
    return run


def _cli(*args: str, code: int = 0) -> str:
    output = io.StringIO()
    with (
        patch.object(sys, "argv", ["hotkernel", "--offline", *args]),
        redirect_stdout(output),
        pytest.raises(SystemExit) as status,
    ):
        cli.main()
    assert status.value.code == code, output.getvalue()
    return output.getvalue().strip()


@pytest.mark.parametrize(("engine", "label"), [("onnx", "ONNX"), ("trt", "TensorRT")])
def test_opt_in_runtime_and_queue_throughput(worker: Mock, engine: str, label: str) -> None:
    report = worker.return_value
    choices = [f"{engine}-fp32", f"{engine}-fp16"]
    report.update(serial_baseline=True, selected=choices[0])
    report["holdout"]["precision"] = report["trials"][0]["precision"] = choices[0]
    data = json.loads(_cli("optimize", "work.py", "--precisions", *choices, "--json"))
    settings = json.loads(worker.call_args.kwargs["args"][0])
    assert settings["precisions"] == choices
    assert data["selected"] == choices[0]
    assert data["holdout"]["timing"]["candidate"]["samples_per_second"] == 10_000
    assert f"{label} FP32 increased throughput" in data["diagnosis"]["headline"]
    assert "Queue wait is excluded" in data["summary"]


@pytest.mark.parametrize("tokens", [1, 32])
def test_mcp_generation_distinguishes_first_token_and_whole_request(
    tmp_path: Path, worker: Mock, tokens: int
) -> None:
    report = worker.return_value
    report.update(
        reference_label="Transformers BF16",
        generated_tokens_per_sample=tokens,
        min_agreement=1.0,
        precision_source="adapter",
        selected="cuda-graph-fused",
    )
    report["device"].update(sm="sm_89")
    for row in (report["trials"][0], report["holdout"]):
        row["precision"] = report["selected"]
        row["quality"].update(samples=6, agreement={"exact_sequence": 1.0})
        for side in ("baseline", "candidate"):
            stats = row["timing"][side]
            stats["p50_ms"] = stats["mean_ms"]
    saved = tmp_path / "generation.json"
    service = server._mcp_server(offline=True)
    options = {"script": "task.py", "save": str(saved)}
    response = anyio.run(service.call_tool, "optimize_model", options)
    assert isinstance(response, types.CallToolResult)
    assert not response.is_error
    result = response.structured_content
    assert result is not None
    assert result["min_agreement"] == 1
    assert result["architecture"]["mode"] == "adapter"
    assert result["architecture"]["suggested"] == ["cuda-graph-fused"]
    assert "advice" not in result["architecture"]
    assert result["holdout"]["timing"]["baseline"]["tokens_per_second"] == tokens * 500
    assert result["holdout"]["timing"]["candidate"]["tokens_per_second"] == tokens * 1000
    summary = result["summary"]
    assert "FP32" not in summary
    assert "Fused CUDA Graph" in summary
    assert "Transformers BF16" in summary
    if tokens == 1:
        assert "Time to first token  p50 2.000 → 1.000 ms · p95 2.200 → 1.100 ms" in summary
        assert "tokens/s" not in summary
    else:
        assert "16,000.0 → 32,000.0 tokens/s including prefill" in summary
        assert "Time to first token" not in summary
    advice = suggest_optimizations(str(saved), variant="baseline")
    assert "Transformers BF16 baseline" in advice["scope"]


def test_generation_without_finalist_still_shows_development_timing(worker: Mock) -> None:
    report = worker.return_value
    report.update(
        status="keep_baseline",
        selected=None,
        holdout=None,
        reference_label="Transformers BF16",
        generated_tokens_per_sample=1,
    )
    trial = report["trials"][0]
    trial.update(precision="cuda-graph", status="inconclusive")
    trial["quality"]["samples"] = 6
    trial["timing"]["baseline"]["p50_ms"] = 2
    trial["timing"]["candidate"]["p50_ms"] = 1
    summary = _cli("optimize", "work.py", "--precisions", "cuda-graph", "--summary")
    assert "Keep the Transformers BF16 baseline" in summary
    assert "CUDA Graph  inconclusive" in summary
    assert "Holdout" not in summary
    assert "Time to first token" in summary.split("Development")[1]


def test_one_run_writes_json_and_html_then_replays_without_execution(
    tmp_path: Path, worker: Mock
) -> None:
    saved = tmp_path / "local" / "result.json"
    html = saved.with_suffix(".html")
    output = _cli(
        "optimize",
        "task.py",
        "--precisions",
        *_PRECISIONS,
        "--max-loss",
        "0.001",
        "--min-agreement",
        "0.99",
        "--cwd",
        str(tmp_path),
        "--timeout",
        "90",
        "--json",
        "--save",
        str(saved),
        "--html",
        str(html),
        "--args",
        "--batch",
        "16",
        "file with spaces",
    )
    result = json.loads(output)
    assert result.pop("report") == str(html)
    assert result["status"] == "confirmed"
    assert result["selected"] == "fp16"
    assert "test-backend" in html.read_text(encoding="utf-8")
    assert json.loads(saved.read_text(encoding="utf-8")) == result
    assert explain_result(str(saved)) == result
    assert _cli("explain", str(saved), "--summary") == result["summary"]
    assert result["diagnosis"]["headline"] in _cli("explain", str(saved), "--visual")
    worker.assert_called_once()
    assert worker.call_args.args[:2] == ("optimize", "task.py")
    options = worker.call_args.kwargs
    settings, *args = options["args"]
    assert json.loads(settings) == {
        "precisions": _PRECISIONS,
        "max_loss": 0.001,
        "min_agreement": 0.99,
    }
    assert args == ["--batch", "16", "file with spaces"]
    assert options["cwd"] == str(tmp_path)
    assert options["timeout"] == 90


@pytest.mark.parametrize("suffix", [".json", ".html"])
def test_existing_output_stops_before_either_write(
    tmp_path: Path, worker: Mock, suffix: str
) -> None:
    existing = tmp_path / ("saved" + suffix)
    existing.write_text("keep", encoding="utf-8")
    result = _cli(
        "optimize",
        "task.py",
        "--save",
        str(existing.with_suffix(".json")),
        "--html",
        str(existing.with_suffix(".html")),
        code=1,
    )
    assert json.loads(result)["error"]
    assert existing.read_text(encoding="utf-8") == "keep"
    assert list(tmp_path.iterdir()) == [existing]
    worker.assert_not_called()


def test_save_conflict_during_measurement_is_visible_in_summary(
    tmp_path: Path, worker: Mock
) -> None:
    path = tmp_path / "run.json"

    def competing_writer(*_: object, **__: object) -> dict[str, Any]:
        path.write_text("other run", encoding="utf-8")
        return worker.return_value

    worker.side_effect = competing_writer
    text = _cli("optimize", "task.py", "--summary", "--save", str(path), code=1)
    assert str(path) in text
    assert path.read_text(encoding="utf-8") == "other run"
    worker.assert_called_once()


@pytest.mark.parametrize(
    "options",
    [
        ["--precisions", "fp16", "fp16"],
        ["--max-loss", "-0.01"],
        ["--max-loss", "1.1"],
        ["--max-loss", "nan"],
        ["--min-agreement", "1.1"],
        ["--min-agreement", "-0.1"],
        ["--timeout", "0"],
    ],
)
def test_invalid_request_does_not_run_or_save(
    tmp_path: Path, worker: Mock, options: list[str]
) -> None:
    path = tmp_path / "out.json"
    result = _cli("optimize", "task.py", "--save", str(path), *options, code=1)
    assert json.loads(result)["error"]
    assert not path.exists()
    worker.assert_not_called()


def test_no_winner_is_a_valid_result_and_missing_confirmation_is_not(
    tmp_path: Path, worker: Mock
) -> None:
    worker.return_value.update(status="keep_baseline", selected=None, holdout=None, trials=[])
    saved = tmp_path / "run.json"
    summary = _cli("optimize", "task.py", "--summary", "--save", str(saved))
    result = explain_result(str(saved))
    assert result["status"] == "keep_baseline"
    assert result["summary"] == summary
    assert result["max_loss"] == 0
    assert result["min_agreement"] == 0
    assert result["selected"] is None
    result.update(status="confirmed", selected="fp16")
    saved.write_text(json.dumps(result), encoding="utf-8")
    assert explain_result(str(saved))["error"]
    worker.assert_called_once()


def test_mcp_optimization_has_readable_text_and_structured_evidence(
    tmp_path: Path, worker: Mock
) -> None:
    service = server._mcp_server(offline=True)
    saved = tmp_path / "trial.json"
    options = {
        "script": "task.py",
        "precisions": ["fp16", "trt-fp16", "trt-fp32"],
        "args": ["--batch", "8"],
        "min_agreement": 1.0,
        "save": str(saved),
    }
    response = anyio.run(service.call_tool, "optimize_model", options)
    assert isinstance(response, types.CallToolResult)
    assert not response.is_error
    data = response.structured_content
    assert data is not None
    assert data["kind"] == "optimization"
    assert data["selected"] == "fp16"
    assert data["min_agreement"] == 1.0
    assert data["holdout"]["quality"]["passed"]
    (text,) = response.content
    assert isinstance(text, types.TextContent)
    assert text.text == data["summary"]
    assert explain_result(str(saved)) == data
    html = tmp_path / "trial.html"
    rendered = anyio.run(
        service.call_tool, "report_results", {"results": [str(saved)], "output": str(html)}
    )
    assert isinstance(rendered, types.CallToolResult)
    assert not rendered.is_error
    assert "test-backend" in html.read_text(encoding="utf-8")
    worker.assert_called_once()
    assert json.loads(worker.call_args.kwargs["args"][0])["precisions"] == options["precisions"]
    assert worker.call_args.kwargs["args"][1:] == options["args"]


async def _session() -> None:
    service = StdioServerParameters(
        command=sys.executable, args=["-m", "hotkernel.cli", "--offline"]
    )
    async with stdio_client(service) as (read, write), ClientSession(read, write) as client:
        init = await client.initialize()
        assert "optimize_model" in (init.instructions or "")
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}
        tool = tools["optimize_model"]
        assert tool.output_schema is not None
        assert tool.annotations is None or tool.annotations.read_only_hint is not True
        assert tool.input_schema["required"] == ["script"]
        fields = tool.input_schema["properties"]
        assert {"precisions", "max_loss", "args", "cwd", "timeout", "save"} <= fields.keys()
        assert fields["max_loss"]["default"] == 0
        assert fields["min_agreement"]["default"] == 0
        prompt = await client.get_prompt("bottleneck", {"kind": "optimize", "target": "task.py"})
        assert isinstance(prompt, types.GetPromptResult)
        message = prompt.messages[0].content
        assert isinstance(message, types.TextContent)
        assert "optimize_model" in message.text
        assert "min_agreement" in message.text
        assert "trt-fp32" in message.text
        assert "trt-fp16" in message.text
        assert "profile.movement" in message.text
        assert "save" in message.text
        assert "task.py" in message.text
        response = await client.call_tool(tool.name, {"script": "task.py", "max_loss": 2})
        assert isinstance(response, types.CallToolResult)
        assert response.is_error
        assert response.structured_content is not None
        (error,) = response.content
        assert isinstance(error, types.TextContent)
        assert error.text == response.structured_content["error"]


def test_offline_stdio_registration_prompt_and_error() -> None:
    anyio.run(_session)


def test_saved_advice_uses_confirmed_profile_only(tmp_path: Path, worker: Mock) -> None:
    worker.return_value["holdout"]["profile"] = {
        "profiled_calls": 3,
        "kernels": [{"name": "reduce", "device_time_us": 17}],
    }
    saved = tmp_path / "search.json"
    _cli("optimize", "work.py", "--save", str(saved))
    advice = suggest_optimizations(str(saved))
    assert advice["variant"] == "candidate"
    assert advice["selected"] == "fp16"
    assert "reduce" in advice["headline"]
    assert "gemm" in suggest_optimizations(str(saved), variant="baseline")["headline"]
    assert "error" in suggest_optimizations(str(saved), variant="compile")
    worker.assert_called_once()


def test_auto_uses_quality_evidence_and_replays_without_host_lookup(
    tmp_path: Path, worker: Mock
) -> None:
    report = worker.return_value
    report["device"].update(sm="sm_89", capability=[8, 9])
    report["holdout"]["profile"] = report["profile"]
    rejected = _trial()
    rejected.update(precision="fp8", status="rejected")
    rejected["quality"].update(passed=False, agreement={"same_label": 0.83})
    report["trials"].extend(
        [
            rejected,
            {"precision": "int8", "status": "unsupported", "backend": ""},
        ]
    )
    saved = tmp_path / "search.json"
    summary = _cli(
        "optimize", "work.py", "--min-agreement", "0.95", "--save", str(saved), "--summary"
    )
    assert json.loads(worker.call_args.kwargs["args"][0])["precisions"] is None
    assert "83.00% (minimum 95.00%)" in summary
    with patch.object(info, "gpu_info", side_effect=AssertionError):
        advice = suggest_optimizations(str(saved))
        baseline = suggest_optimizations(str(saved), variant="baseline")
    assert advice["variant"] == "candidate"
    assert advice["architecture"] == report["architecture"]
    assert advice["architecture"]["mode"] == "automatic"
    assert "Keep the FP16 implementation" in advice["summary"]
    assert "INT8 is unavailable" in advice["summary"]
    assert "Quantize one matrix layer" in advice["summary"]
    assert "Keep the FP16 implementation" not in baseline["summary"]
    assert "advice" not in baseline["architecture"]


def test_preserve_verified_winner_without_substituting_baseline_profile(
    tmp_path: Path, worker: Mock
) -> None:
    worker.return_value["device"].update(sm="sm_86")
    saved = tmp_path / "result.json"
    _cli("optimize", "work.py", "--precisions", "fp16", "--save", str(saved))
    answer = suggest_optimizations(str(saved))
    assert answer["selected"] == "fp16"
    assert "No CUDA profile" in answer["summary"]
    assert "gemm" not in answer["summary"]
    assert answer["architecture"]["mode"] == "explicit"
    assert not answer["architecture"]["skipped"]
    assert "advice" not in answer["architecture"]


def test_missing_agreement_cannot_justify_a_quantization_change(
    tmp_path: Path, worker: Mock
) -> None:
    report = worker.return_value
    report["device"].update(sm="sm_86")
    failed = _trial()
    failed.update(precision="int8", status="rejected")
    failed["quality"].update(passed=False, agreement={})
    report.update(status="keep_baseline", selected=None, holdout=None, trials=[failed])
    saved = tmp_path / "result.json"
    summary = _cli(
        "optimize", "work.py", "--min-agreement", "0.99", "--summary", "--save", str(saved)
    )
    assert "Skipped FP8" in summary
    assert "Restore the required agreement metrics" in summary
    assert "Quantize" not in summary
    result = suggest_optimizations(str(saved))
    assert result["variant"] == "baseline"
    assert result["actions"][0]["title"] == "Keep the FP32 reference"


def test_mcp_replay_separates_device_traffic_from_views(tmp_path: Path, worker: Mock) -> None:
    report = worker.return_value
    report["profile"].update(
        cuda_events=20,
        movement={
            "transfers": {"DtoH": {"calls_per_call": 2, "device_us_per_call": 1.3}},
            "views": {"aten::view": {"calls_per_call": 42, "cpu_us_per_call": 30}},
        },
    )
    report["holdout"]["profile"] = {
        **report["profile"],
        "movement": {"transfers": {}, "views": {"aten::view": {"calls_per_call": 5}}},
    }
    saved = tmp_path / "movement.json"
    summary = _cli("optimize", "work.py", "--summary", "--save", str(saved))
    assert "GPU→CPU 2" in summary
    assert "GPU→CPU 0" in summary
    assert "views 42" in summary
    result = suggest_optimizations(str(saved))
    assert result["movement"]["transfers"] == {}
    assert "views 5" in result["summary"]
    assert "GPU→CPU 2" not in result["summary"]
    baseline = suggest_optimizations(str(saved), variant="baseline")
    assert "GPU→CPU 2" in baseline["summary"]
    worker.assert_called_once()


def test_generation_advice_uses_the_remaining_kernel(tmp_path: Path, worker: Mock) -> None:
    report = worker.return_value
    report.update(
        reference_label="Transformers BF16",
        generated_tokens_per_sample=32,
        selected="cuda-graph",
        min_agreement=1.0,
    )
    for trial in (report["trials"][0], report["holdout"]):
        trial["precision"] = "cuda-graph"
        trial["quality"].update(samples=6, agreement={"exact_sequence": 1.0})
    report["holdout"]["profile"] = {
        "profiled_calls": 1,
        "kernels": [{"name": "gemvx::kernel", "device_time_us": 4.5, "calls": 32}],
    }
    saved = tmp_path / "lfm.json"
    _cli("optimize", "work.py", "--precisions", "cuda-graph", "--save", str(saved))
    advice = suggest_optimizations(str(saved))
    assert advice["actions"][0]["kind"] == "generation"
    assert "every output token" in advice["summary"]
    assert "advice" not in suggest_optimizations(str(saved), variant="baseline")["architecture"]
