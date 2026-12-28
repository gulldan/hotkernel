"""Exercise the serving search via MCP and the CLI, replacing only the worker process."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import anyio
import pytest
from mcp import ClientSession, StdioServerParameters, stdio_client, types

from hotkernel import cli, server
from hotkernel.explain import explain_result
from hotkernel.runtime import process
from hotkernel.serving import optimize_serving

Record = dict[str, Any]


@pytest.fixture
def options(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Record:
    """Prepare two synthetic prompts with different stop conditions."""
    model = tmp_path / "local model"
    model.mkdir()
    (model / "config.json").write_text("{}", encoding="utf-8")
    workload = tmp_path / "prompts.json"
    data = {
        "eos": 7,
        "warm": [{"id": "warm", "prompt": [100], "limit": 1}],
        "queries": [
            {"id": "private-A", "prompt": [11, 12], "limit": 3},
            {"id": "private-B", "prompt": [13], "limit": 2},
        ],
    }
    workload.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setenv("HOTKERNEL_VLLM_PYTHON", "/env/vllm")
    monkeypatch.setenv("HOTKERNEL_SGLANG_PYTHON", "/env/sglang")
    return {"model": str(model), "workload": str(workload), "concurrency": 2}


def _round(wall: float) -> Record:
    return {
        "wall": wall,
        "samples": [
            {"id": "private-A", "ids": [8, 7], "first": 10, "elapsed": 160},
            {"id": "private-B", "ids": [9, 10], "first": 20, "elapsed": 200},
        ],
    }


def _worker(cmd: list[str], *, timeout: int, env: Record) -> Record:
    plan = json.loads(Path(cmd[-2]).read_bytes())
    index = int(Path(cmd[-1]).stem.split("-")[0])
    engine = plan["engine"]
    assert cmd[0] == f"/env/{engine}"
    assert Path(cmd[1]).name == "serving.py"
    assert env["HF_HUB_OFFLINE"] == env["TRANSFORMERS_OFFLINE"] == "1"
    assert timeout > 0
    assert Path(plan["workload"]).is_file()
    wall = [1.0, 0.5, 0.3, 0.7, 0.65, 0.4, 0.8, 1.0][index]
    runs = [_round(wall) for _ in range(plan["repeats"])]
    if index:
        runs[0]["samples"].reverse()
    if index == 2:
        runs[1]["samples"][0]["ids"] = [15, 7]
    raw = {"runs": runs, "engine": engine, "version": "test", "gpu": "RTX", "torch": "test"}
    Path(cmd[-1]).write_text(json.dumps(raw), encoding="utf-8")
    return {"returncode": 0, "stdout": "private output", "stderr": ""}


@pytest.fixture
def worker(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Keep GPU access outside unit tests."""
    mock = Mock(side_effect=_worker)
    monkeypatch.setattr(process, "run", mock)
    return mock


def test_mcp_replay_and_private_evidence(options: Record, worker: Mock, tmp_path: Path) -> None:
    service = server._mcp_server(offline=True)
    saved = tmp_path / "trial.json"
    evidence = tmp_path / "tokens"
    options.update(save=str(saved), evidence_dir=str(evidence))
    response = anyio.run(service.call_tool, "optimize_serving", options)
    assert isinstance(response, types.CallToolResult)
    assert not response.is_error
    data = response.structured_content
    assert data is not None
    assert worker.call_count == 8
    assert data["kind"] == "serving"
    assert data["status"] == "confirmed"
    assert data["selected"] == "SGLang chunk 512"
    assert data["trials"][5]["speedup"] == 2.5
    assert data["trials"][0]["metrics"]["tokens_per_second"] == 3
    assert data["trials"][0]["metrics"]["limit_hits"] == 2
    assert data["trials"][1]["quality"]["matches"] == 4
    assert data["trials"][2]["quality"]["matches"] == 3
    assert data["trials"][2]["quality"]["stable_matches"] == 1
    assert data["trials"][2]["quality"]["stable_prompts"] == 2
    assert data["trials"][0]["recheck"]["quality"]["matches"] == 4
    assert data["trials"][2]["status"] == "rejected"
    assert "private-A" not in saved.read_text(encoding="utf-8")
    assert "private output" not in saved.read_text(encoding="utf-8")
    assert "private" in (evidence / "01-vllm.log").read_text(encoding="utf-8")
    assert evidence.stat().st_mode & 0o077 == 0
    original = Path(options["workload"]).read_bytes()
    assert (evidence / "workload.json").read_bytes() == original
    assert data["workload_sha256"] == hashlib.sha256(original).hexdigest()
    (text,) = response.content
    assert isinstance(text, types.TextContent)
    assert data["summary"] == text.text
    assert "Use SGLang chunk 512" in text.text
    assert explain_result(str(saved)) == data
    report = tmp_path / "report.html"
    rendered = anyio.run(
        service.call_tool, "report_results", {"results": [str(saved)], "output": str(report)}
    )
    assert isinstance(rendered, types.CallToolResult)
    assert not rendered.is_error
    assert "SGLang chunk 512" in report.read_text(encoding="utf-8")
    assert "error" in optimize_serving(**options)
    assert worker.call_count == 8


def test_cli_summary_and_html(
    options: Record,
    worker: Mock,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    html = tmp_path / "local.html"
    argv = [
        "hotkernel",
        "optimize-serving",
        options["model"],
        options["workload"],
        "--concurrency",
        "2",
        "--engines",
        "sglang",
        "--summary",
        "--html",
        str(html),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as stopped:
        cli.main()
    assert stopped.value.code == 0
    assert worker.call_count == 4
    assert "Use SGLang chunk 512" in capsys.readouterr().out
    assert html.is_file()


@pytest.mark.parametrize("case", ["varies", "tail", "one_slow_pass", "crash", "different_gpu"])
def test_retain_reference(options: Record, worker: Mock, case: str) -> None:
    def changed(cmd: list[str], *, timeout: int, env: Record) -> Record:
        status = _worker(cmd, timeout=timeout, env=env)
        path = Path(cmd[-1])
        baseline = path.name.startswith("00-")
        raw = json.loads(path.read_bytes())
        if case == "varies" and baseline:
            raw["runs"][1]["samples"][0]["ids"] = [4, 7]
        elif not baseline:
            if case == "tail":
                raw["runs"][0]["samples"][0]["elapsed"] = 250
            elif case == "one_slow_pass":
                raw["runs"][1]["wall"] = 1.01
            elif case == "different_gpu":
                raw["gpu"] = "other"
            elif case == "crash":
                return {"returncode": 1, "stderr": "out of memory: private error", "stdout": ""}
        path.write_text(json.dumps(raw), encoding="utf-8")
        return status

    worker.side_effect = changed
    data = optimize_serving(**options, engines=["vllm"])
    assert data["status"] == "keep_baseline"
    assert data["selected"] is None
    assert "private error" not in json.dumps(data)
    expected = "failed" if case in ("crash", "different_gpu") else "rejected"
    assert {row["status"] for row in data["trials"][1:]} == {expected}
    if case == "crash":
        assert "Insufficient memory" in data["summary"]
    if case == "varies":
        assert data["trials"][0]["quality"]["repeatable"] == 1
    assert case != "one_slow_pass" or data["trials"][1]["speedup"] > 1.03


@pytest.mark.parametrize(
    "change",
    [
        {"engines": []},
        {"engines": ["vllm", "vllm"]},
        {"engines": ["unknown"]},
        {"min_speedup": 1},
        {"min_speedup": float("nan")},
        {"repeats": 1},
        {"timeout": 0},
        {"concurrency": 3},
        {"concurrency": True},
        {"memory_fraction": 1},
        {"kv_cache_mib": 0},
        {"max_model_len": 3},
    ],
)
def test_invalid_settings_never_launch(options: Record, worker: Mock, change: Record) -> None:
    assert "error" in optimize_serving(**(options | change))
    worker.assert_not_called()


@pytest.mark.parametrize(
    "change",
    [{"prompt": [100]}, {"prompt": [True]}, {"limit": 4096}, {"id": "warm"}, {"limit": 0}],
)
def test_invalid_queries_never_launch(options: Record, worker: Mock, change: Record) -> None:
    path = Path(options["workload"])
    data = json.loads(path.read_bytes())
    data["queries"][0].update(change)
    path.write_text(json.dumps(data), encoding="utf-8")
    assert "error" in optimize_serving(**options)
    worker.assert_not_called()


@pytest.mark.parametrize(
    "change",
    [
        {"ids": [3]},
        {"ids": [7, 8]},
        {"ids": [True, 7]},
        {"id": "private-B"},
        {"elapsed": float("inf")},
        {"first": 200},
    ],
)
def test_invalid_reference_stops_search(options: Record, worker: Mock, change: Record) -> None:
    def broken(cmd: list[str], *, timeout: int, env: Record) -> Record:
        status = _worker(cmd, timeout=timeout, env=env)
        path = Path(cmd[-1])
        raw = json.loads(path.read_bytes())
        raw["runs"][0]["samples"][0].update(change)
        path.write_text(json.dumps(raw), encoding="utf-8")
        return status

    worker.side_effect = broken
    data = optimize_serving(**options)
    assert "Baseline failed" in data["error"]
    worker.assert_called_once()


@pytest.mark.parametrize("failure", ["drift", "quality", "timeout"])
def test_final_reference_check(options: Record, worker: Mock, failure: str) -> None:
    def drifting(cmd: list[str], *, timeout: int, env: Record) -> Record:
        status = _worker(cmd, timeout=timeout, env=env)
        path = Path(cmd[-1])
        if path.name.startswith("07-"):
            raw = json.loads(path.read_bytes())
            if failure == "drift":
                raw["runs"][0]["wall"] = 0.4
            elif failure == "quality":
                raw["runs"][0]["samples"][0]["ids"] = [9, 11]
            else:
                return {"error": "timed out"}
            path.write_text(json.dumps(raw), encoding="utf-8")
        return status

    worker.side_effect = drifting
    result = optimize_serving(**options)
    assert worker.call_count == 8
    assert result["status"] == "keep_baseline"
    assert result["selected"] is None
    assert "recheck" in result["trials"][0]


def test_engine_settings_and_workload_shape(options: Record, worker: Mock) -> None:
    path = Path(options["workload"])
    data = json.loads(path.read_bytes())
    data["queries"][0]["prompt"] = [12] * 1025
    path.write_text(json.dumps(data), encoding="utf-8")
    result = optimize_serving(**options, kv_cache_mib=None, memory_fraction=0.7)
    assert worker.call_count == 8
    baseline, chunked, fused, wide, overlap, dense, serial = result["trials"]
    assert baseline["settings"]["gpu_memory_utilization"] == 0.7
    for trial in baseline, chunked, fused, wide:
        assert "kv_cache_memory_bytes" not in trial["settings"]
        assert trial["settings"]["enable_prefix_caching"] is False
    assert fused["settings"]["max_num_batched_tokens"] == 1024
    assert wide["settings"]["max_num_batched_tokens"] == 4096
    assert wide["settings"]["compilation_config"]["pass_config"]["enable_qk_norm_rope_fusion"]
    assert overlap["settings"]["disable_radix_cache"]
    assert dense["settings"]["chunked_prefill_size"] == 1024
    assert serial["settings"]["disable_overlap_schedule"]


def test_baseline_process_error_is_an_mcp_error(options: Record, worker: Mock) -> None:
    worker.side_effect = None
    worker.return_value = {"error": "timed out after 60s"}
    response = anyio.run(server._mcp_server(offline=True).call_tool, "optimize_serving", options)
    assert isinstance(response, types.CallToolResult)
    assert response.is_error
    assert response.structured_content is not None
    assert "timed out" in response.structured_content["error"]
    worker.assert_called_once()


def test_real_mcp_progress_is_private(options: Record, tmp_path: Path) -> None:
    events: list[tuple[float, str | None]] = []

    async def collect(progress: float, total: float | None, message: str | None) -> None:
        assert total is None
        events.append((progress, message))

    async def run() -> None:
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "hotkernel.cli", "--offline"],
            env={**os.environ, "HOTKERNEL_VLLM_PYTHON": str(tmp_path / "missing")},
        )
        async with stdio_client(params) as streams, ClientSession(*streams) as client:
            await client.initialize()
            tools = {tool.name: tool for tool in (await client.list_tools()).tools}
            tool = tools["optimize_serving"]
            assert tool.input_schema["required"] == ["model", "workload"]
            properties = tool.input_schema["properties"]
            assert "ctx" not in properties
            assert "progress" not in properties
            assert properties["concurrency"]["default"] == 16
            assert tool.output_schema is not None
            response = await client.call_tool(
                "optimize_serving", options, progress_callback=collect
            )
            assert isinstance(response, types.CallToolResult)
            assert response.is_error
            assert response.structured_content is not None
            assert "executable not found" in response.structured_content["error"]

    anyio.run(run)
    assert events == [(1, "Testing vLLM tuned (1/7)"), (2, "vLLM tuned  failed")]


def test_reject_prompt_outside_checkpoint_vocabulary(options: Record, worker: Mock) -> None:
    config = Path(options["model"]) / "config.json"
    config.write_text('{"text_config":{"vocab_size":100}}', encoding="utf-8")
    assert "vocabulary" in optimize_serving(**options)["error"]
    worker.assert_not_called()
