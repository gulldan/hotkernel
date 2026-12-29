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
from hotkernel.serving.plan import Search, read_workload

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
        "peak": 2,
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
    wall = [1.0, 0.5, 0.3, 0.7, 0.65, 0.4, 0.8, 1.0, 0.9, 0.8, 1.0][index]
    runs = [_round(wall) for _ in range(plan["repeats"])]
    if index:
        runs[0]["samples"].reverse()
    if index == 2:
        runs[1]["samples"][0]["ids"] = [15, 7]
    protocol = {k: plan[k] for k in ("model", "workload_sha256", "concurrency", "replay", "seed")}
    protocol.update(precision="BF16", order="alternating")
    assert env["PYTHONHASHSEED"] == str(plan["seed"])
    assert env["VLLM_BATCH_INVARIANT"] == str(int(plan["replay"] == "invariant"))
    raw = {
        "runs": runs,
        "engine": engine,
        "name": plan["name"],
        "protocol": protocol,
        "version": "test",
        "gpu": "RTX",
        "torch": "test",
    }
    if plan["settings"].get("worker_cls") == "hotkernel_dense.DenseWorker":
        raw["runtime"] = {"projections": {"eligible_layers": 7, "launched_shapes": 3}}
    Path(cmd[-1]).write_text(json.dumps(raw), encoding="utf-8")
    return {"returncode": 0, "stdout": "private output", "stderr": ""}


@pytest.fixture
def worker(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Keep GPU access outside unit tests."""
    mock = Mock(side_effect=_worker)
    monkeypatch.setattr(process, "run", mock)
    return mock


def test_mcp_can_reject_higher_throughput_with_unchanged_ttft(
    options: Record, worker: Mock
) -> None:
    service = server._mcp_server(offline=True)
    params = options | {"experiment": "control", "require_faster_ttft": True}
    response = anyio.run(service.call_tool, "optimize_serving", params)
    assert isinstance(response, types.CallToolResult)
    assert not response.is_error
    data = response.structured_content
    assert data is not None
    assert data["require_faster_ttft"] is True
    assert data["selected"] is None
    assert data["diagnosis"]["comparison"]["failed_checks"] == ["ttft"]
    assert worker.call_count == 2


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
    facts = data["diagnosis"]
    assert facts["action"] == "validate_candidate"
    assert facts["model_label"] == "local model"
    assert facts["comparison"]["name"] == data["selected"]
    assert facts["comparison"]["failed_checks"] == []
    assert facts["rejected_fastest"]["name"] == facts["fastest"] == data["trials"][2]["name"]
    assert facts["rejected_fastest"]["failed_checks"] == ["outputs"]
    assert facts["task_accuracy"] == "not_measured"
    assert "Faster but rejected" in data["summary"]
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


def _check_decision(data: Record, case: str, expected: str) -> None:
    facts = data["diagnosis"]
    if expected == "failed":
        assert facts["action"] == "inspect_failures"
        assert "comparison" not in facts
    elif case == "varies":
        assert facts["action"] == "repeat_baseline"
        assert facts["baseline_variable_prompts"] == 1
        assert "unstable_baseline" in facts["comparison"]["failed_checks"]
    else:
        assert facts["action"] == "keep_baseline"
        comparison = facts["comparison"]
        assert ("throughput" if case == "one_slow_pass" else "latency") in comparison[
            "failed_checks"
        ]
        assert comparison["below_target_passes"] == ([2] if case == "one_slow_pass" else [])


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
    _check_decision(data, case, expected)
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
        {"require_faster_ttft": 1},
        {"max_ttft_ms": float("nan")},
        {"max_response_ms": float("inf")},
        {"max_ttft_ms": False},
        {"max_response_ms": -1},
        {"max_ttft_ms": 0},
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
    facts = result["diagnosis"]
    assert facts["action"] == "keep_baseline"
    expected = {
        "drift": "recheck_throughput",
        "quality": "recheck_changed",
        "timeout": "recheck_failed",
    }
    assert facts["comparison"]["failed_checks"] == [expected[failure]]
    if failure == "drift":
        assert facts["comparison"]["below_target_passes"] == []
        assert facts["comparison"]["below_recheck_passes"] == [1]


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


def test_invariant_engine_options(options: Record, worker: Mock, tmp_path: Path) -> None:
    folder = tmp_path / "evidence"
    result = optimize_serving(
        **options,
        experiment="control",
        replay="invariant",
        seed=17,
        evidence_dir=str(folder),
        sglang_backend="flashinfer",
    )
    assert result["selected"] is None
    assert "recheck" in result["trials"][1]["reason"]
    assert worker.call_count == 3
    plan = json.loads((folder / "01-sglang.plan.json").read_bytes())
    assert plan["settings"]["enable_deterministic_inference"]
    assert plan["settings"]["attention_backend"] == "flashinfer"
    assert plan["seed"] == 17
    assert plan["replay"] == "invariant"


def test_prefix_search_skips_disjoint_inputs(options: Record, worker: Mock) -> None:
    result = optimize_serving(**options, engines=["vllm"], experiment="prefix")
    worker.assert_called_once()
    assert len(result["trials"]) == 1
    assert result["status"] == "keep_baseline"


@pytest.mark.parametrize(
    ("hits", "cleared", "expected"),
    [
        ([1, 1], True, "confirmed"),
        ([0, 1], True, "rejected"),
        ([1, None], True, "rejected"),
        ([1, 1], False, "rejected"),
    ],
)
def test_prefix_gate(
    options: Record, worker: Mock, hits: list[int | None], *, cleared: bool, expected: str
) -> None:
    workload = Path(options["workload"])
    data = json.loads(workload.read_bytes())
    data["queries"][1]["prompt"] = [11, 10]
    workload.write_text(json.dumps(data), encoding="utf-8")

    def run(cmd: list[str], *, timeout: int, env: Record) -> Record:
        result = _worker(cmd, timeout=timeout, env=env)
        path = Path(cmd[-1])
        raw = json.loads(path.read_bytes())
        enabled = raw["name"] == "vLLM prefix"
        raw["runtime"] = {
            "cache_enabled": enabled,
            "reset_per_pass": enabled and cleared,
            "block_size": 1,
        }
        for i, r in enumerate(raw["runs"]):
            if not enabled:
                r["wall"] = 1.0
            for sample in r["samples"]:
                sample["cached_tokens"] = hits[i] if enabled and sample["id"] == "private-B" else 0
                if sample["id"] == "private-A":
                    sample["ids"] = [8, 7]
        path.write_text(json.dumps(raw), encoding="utf-8")
        return result

    worker.side_effect = run
    result = optimize_serving(**options, engines=["vllm"], experiment="prefix")
    assert result["trials"][1]["status"] == expected
    assert (result["selected"] == "vLLM prefix") == (expected == "confirmed")


def test_live_replay_separates_scopes(options: Record, worker: Mock) -> None:
    workload = Path(options["workload"])
    data = json.loads(workload.read_bytes())
    data["queries"][1]["scope"] = "isolated"
    workload.write_text(json.dumps(data), encoding="utf-8")
    assert "scope" in optimize_serving(**options)["error"]
    worker.assert_not_called()


@pytest.mark.parametrize(
    "change",
    [
        {"experiment": "invalid"},
        {"seed": True},
        {"replay": "serial"},
        {"sglang_backend": "unknown"},
    ],
)
def test_bad_replay_options(options: Record, worker: Mock, change: Record) -> None:
    assert "error" in optimize_serving(**options, **change)
    worker.assert_not_called()


def _alignment(size: int, chunk: int) -> Record:
    return {
        "stdout": "",
        "stderr": (
            f"ValueError: Chunked prefill is aligned to {size} tokens, "
            f"but each rank's chunked prefill size is {chunk}; a prompt longer than "
            f"{chunk} tokens could never be scheduled. Raise --chunked-prefill-size."
        ),
        "returncode": 1,
    }


@pytest.mark.parametrize(
    ("size", "expected"), [(4096, 4096), (832, 832), (8192, None), (256, None)]
)
def test_scheduler_alignment_is_bounded(
    options: Record, worker: Mock, size: int, expected: int | None, tmp_path: Path
) -> None:
    def run(cmd: list[str], *, timeout: int, env: Record) -> Record:
        plan = json.loads(Path(cmd[-2]).read_bytes())
        if plan["settings"].get("chunked_prefill_size") == 512:
            return _alignment(size, 512)
        return _worker(cmd, timeout=timeout, env=env)

    worker.side_effect = run
    saved = tmp_path / "adjusted.json"
    result = optimize_serving(**options, engines=["sglang"], replay="invariant", save=str(saved))
    rows = result["trials"]
    assert rows[1]["status"] == "failed"
    assert rows[1]["prefill_minimum"] == size
    if expected is not None:
        assert [r["settings"]["chunked_prefill_size"] for r in rows[1:]] == [
            512,
            expected,
            expected,
        ]
        assert not rows[2]["settings"]["disable_overlap_schedule"]
        assert rows[3]["settings"]["disable_overlap_schedule"]
        assert rows[3]["settings"]["enable_deterministic_inference"]
        assert rows[2]["name"] != rows[3]["name"]
    else:
        assert len(rows) == 3
    assert explain_result(str(saved)) == result


@pytest.mark.parametrize("reported", [None, 512])
def test_engine_feedback_never_creates_an_unbounded_retry(
    options: Record, worker: Mock, reported: int | None
) -> None:
    def run(cmd: list[str], *, timeout: int, env: Record) -> Record:
        settings = json.loads(Path(cmd[-2]).read_bytes())["settings"]
        chunk = settings.get("chunked_prefill_size")
        if chunk is not None:
            return _alignment(chunk * 2, chunk if reported is None else reported + 1)
        return _worker(cmd, timeout=timeout, env=env)

    worker.side_effect = run
    result = optimize_serving(**options, engines=["sglang"])
    assert result["selected"] is None
    assert worker.call_count == (4 if reported is None else 3)
    assert all(r["status"] == "failed" for r in result["trials"][1:])


def test_serving_tasks_are_opt_in_and_independent_of_order(options: Record, worker: Mock) -> None:
    path = Path(options["workload"])
    payload = json.loads(path.read_bytes())
    for q, label in zip(payload["queries"], ["Support", "Review"], strict=True):
        q["category"] = label
    path.write_text(json.dumps(payload), encoding="utf-8")
    options.update(experiment="control")
    assert "Review" not in json.dumps(optimize_serving(**options))
    response = anyio.run(
        server._mcp_server(offline=True).call_tool,
        "optimize_serving",
        options | {"by_category": True},
    )
    assert isinstance(response, types.CallToolResult)
    result = response.structured_content
    assert result is not None
    assert worker.call_count == 6
    assert result["context"]["configured"] == 4096
    assert result["context"]["max_requested"] == 5
    assert "private-A" not in json.dumps(result)
    for trial in result["trials"]:
        a, b = trial["categories"]
        assert a["input_p50"] == a["input_max"] == 2
        assert a["output_p50"] == 1
        assert a["max_used"] == 4
        assert a["ttft_p95_ms"] == 10
        assert a["p95_ms"] == 160
        assert b["label"] == "Review"
        assert b["limit_hits"] == 2
        assert b["output_tokens"] == 4
        assert b["p95_ms"] == 200
    assert "Review" in result["summary"]
    assert result["diagnosis"]["slowest_task"] == {"label": "Review", "p95_ms": 200}
    path.write_text(json.dumps(result), encoding="utf-8")
    assert explain_result(str(path)) == result


def test_missing_task_does_not_start_engine(options: Record, worker: Mock) -> None:
    result = optimize_serving(**options, by_category=True)
    assert "category" in result["error"]
    worker.assert_not_called()


@pytest.mark.parametrize(
    "config",
    [
        {},
        {"model_type": "unseen", "hidden_size": 768, "num_hidden_layers": 5},
        {"text_config": {"vocab_size": 375, "architectures": ["DifferentDecoder"]}},
    ],
)
def test_kernel_mcp_isolates_projections_and_scheduler(
    options: Record, worker: Mock, tmp_path: Path, config: Record
) -> None:
    (Path(options["model"]) / "config.json").write_text(json.dumps(config), encoding="utf-8")
    saved = tmp_path / "kernels.json"
    options.update(experiment="kernels", replay="invariant", save=str(saved))
    service = server._mcp_server(offline=True)
    response = anyio.run(service.call_tool, "optimize_serving", options)
    assert isinstance(response, types.CallToolResult)
    data = response.structured_content
    assert data
    assert not response.is_error
    base, kernel, scheduled, both, sglang = data["trials"]
    patch = {"worker_cls": "hotkernel_dense.DenseWorker"}
    assert kernel["settings"] == base["settings"] | patch
    assert both["settings"] == scheduled["settings"] | patch
    assert base["settings"]["max_num_batched_tokens"] == 4096
    assert scheduled["settings"]["max_num_batched_tokens"] == 512
    graphs = scheduled["settings"]["compilation_config"]["prefill_cudagraph_capture_token_sizes"]
    assert graphs == sorted(set(graphs))
    assert graphs[-1] == 512
    assert "worker_cls" not in sglang["settings"]
    assert "chunked_prefill_size" not in sglang["settings"]
    assert "3 weight shapes executed" in data["summary"]
    assert sglang["settings"]["enable_deterministic_inference"]
    assert scheduled["status"] == "rejected"
    assert "responses differed" in scheduled["reason"]
    assert worker.call_count == 6
    assert explain_result(str(saved)) == data
    result = anyio.run(
        service.call_tool,
        "report_results",
        {"results": [str(saved)], "output": str(tmp_path / "report.html")},
    )
    assert isinstance(result, types.CallToolResult)
    assert not result.is_error


@pytest.mark.parametrize(
    "settings",
    [
        {"replay": "continuous"},
        {"engines": ["sglang"]},
        {"engines": ["sglang", "vllm"]},
        {"replay": "fixed"},
    ],
)
def test_kernels_reject_incompatible_replays_before_launch(
    options: Record, worker: Mock, settings: Record
) -> None:
    options.update(experiment="kernels", replay="invariant")
    result = optimize_serving(**(options | settings))
    assert "kernels" in result["error"]
    worker.assert_not_called()


@pytest.mark.parametrize("peak", [None, True, 0, 1, 3])
def test_underfilled_and_invalid_captures_cannot_win(
    options: Record, worker: Mock, peak: int | None
) -> None:
    def underload(cmd: list[str], *, timeout: int, env: Record) -> Record:
        result = _worker(cmd, timeout=timeout, env=env)
        output = Path(cmd[-1])
        raw = json.loads(output.read_bytes())
        if raw["name"] != "vLLM tuned":
            if peak is None:
                del raw["runs"][0]["peak"]
            else:
                raw["runs"][0]["peak"] = peak
        output.write_text(json.dumps(raw), encoding="utf-8")
        return result

    worker.side_effect = underload
    data = optimize_serving(**options, engines=["vllm"])
    assert data["status"] == "keep_baseline"
    assert all("concurrency" in r["reason"] for r in data["trials"][1:])


@pytest.mark.parametrize(
    ("length", "clients", "chunk"), [(3, 17, 512), (73, 24, 1024), (168, 16, 2048), (512, 64, 4096)]
)
def test_tuning_uses_observed_prompt_lengths_and_load(
    options: Record, length: int, clients: int, chunk: int
) -> None:
    path = Path(options["workload"])
    data = json.loads(path.read_bytes())
    data["queries"] = [{"id": str(i), "prompt": [i] * length, "limit": 1} for i in range(clients)]
    workload = read_workload(json.dumps(data).encode(), 4096, clients)
    search = Search(("vllm",), clients, 2, 4096, 0.3, 1.03, 600, replay="invariant")
    trials = search.trials(workload)
    assert len({x.name for x in trials}) == len(trials)
    assert sum("worker_cls" in t.settings for t in trials) == 2
    selected = trials[-1].settings
    assert selected["max_num_seqs"] == clients
    assert selected["max_num_batched_tokens"] == chunk
    assert selected["max_model_len"] == 4096
    assert selected["compilation_config"]["prefill_cudagraph_capture_token_sizes"][-1] == chunk


def test_inactive_kernel_cannot_win(options: Record, worker: Mock) -> None:
    def inactive(cmd: list[str], *, timeout: int, env: Record) -> Record:
        result = _worker(cmd, timeout=timeout, env=env)
        output = Path(cmd[-1])
        raw = json.loads(output.read_bytes())
        raw.pop("runtime", None)
        output.write_text(json.dumps(raw), encoding="utf-8")
        return result

    worker.side_effect = inactive
    result = optimize_serving(**options, engines=["vllm"], experiment="kernels", replay="invariant")
    assert result["status"] == "keep_baseline"
    base, kernel, scheduled, both = result["trials"]
    assert base["status"] == "baseline"
    assert kernel["status"] == both["status"] == "failed"
    assert "projection counts" in kernel["reason"]
    assert scheduled["status"] == "rejected"


def test_default_invariant_search_includes_kernels_only_for_vllm(
    options: Record, worker: Mock
) -> None:
    data = optimize_serving(**options, replay="invariant")
    trials = data["trials"]
    assert len(trials) == 10
    assert all(row["status"] != "failed" for row in trials)
    assert worker.call_count == len(trials) + 1
    assert [t["engine"] for t in trials if "worker_cls" in t["settings"]] == ["vllm", "vllm"]
    assert all("worker_cls" not in t["settings"] for t in trials if t["engine"] == "sglang")


@pytest.mark.parametrize("recheck", [False, True])
def test_late_responses_can_block_a_faster_candidate(
    options: Record, worker: Mock, tmp_path: Path, *, recheck: bool
) -> None:
    def change_first_token(cmd: list[str], *, timeout: int, env: Record) -> Record:
        status = _worker(cmd, timeout=timeout, env=env)
        path = Path(cmd[-1])
        raw = json.loads(path.read_bytes())
        if recheck and path.name.startswith("02-"):
            raw["runs"] = [_round(0.8), _round(0.8)]
            raw["runs"][1]["samples"][1]["first"] = 5
        elif not recheck and path.name.startswith("01-"):
            for sample in raw["runs"][1]["samples"]:
                sample["first"] = 30
        path.write_text(json.dumps(raw), encoding="utf-8")
        return status

    worker.side_effect = change_first_token
    file = str(tmp_path / "result.json")
    data = optimize_serving(**options, experiment="control", max_ttft_ms=10, save=file)
    assert data["status"] == "keep_baseline"
    assert data["selected"] is None
    comparison = data["diagnosis"]["comparison"]
    assert comparison["speedup"] == 2
    assert comparison["failed_checks"] == (["recheck_goodput"] if recheck else ["goodput"])
    key = "below_goodput_recheck_passes" if recheck else "below_goodput_passes"
    assert comparison[key] == [2]
    assert worker.call_count == (3 if recheck else 2)
    assert explain_result(file) == data


def test_selects_highest_on_time_rate_among_qualified_trials(
    options: Record, worker: Mock, tmp_path: Path
) -> None:
    def change_first_token(cmd: list[str], *, timeout: int, env: Record) -> Record:
        status = _worker(cmd, timeout=timeout, env=env)
        path = Path(cmd[-1])
        if path.name.startswith("01-"):
            raw = json.loads(path.read_bytes())
            for run in raw["runs"]:
                for sample in run["samples"]:
                    sample["first"] = 5
            path.write_text(json.dumps(raw), encoding="utf-8")
        return status

    worker.side_effect = change_first_token
    file = tmp_path / "best.json"
    data = optimize_serving(**options, max_ttft_ms=10, save=str(file))
    winner, faster = data["trials"][1], data["trials"][5]
    assert faster["status"] == winner["status"] == "confirmed"
    assert faster["speedup"] > winner["speedup"]
    assert faster["metrics"]["goodput_rps"] < winner["metrics"]["goodput_rps"]
    assert data["selected"] == winner["name"]
    assert data["diagnosis"]["actions"][0]["kind"] == "validate_candidate"
    assert explain_result(str(file)) == data
    data["selected"] = faster["name"]
    file.write_text(json.dumps(data), encoding="utf-8")
    assert "error" in explain_result(str(file))


@pytest.mark.parametrize(("length", "budgets"), [(5, [4096, 512]), (2200, [4096, 1024, 8192])])
def test_scheduler_changes_only_prefill_budgets(
    options: Record, worker: Mock, length: int, budgets: list[int]
) -> None:
    path = Path(options["workload"])
    raw = json.loads(path.read_bytes())
    raw["queries"][0]["prompt"] = [1] * length
    path.write_text(json.dumps(raw), encoding="utf-8")
    response = anyio.run(
        server._mcp_server(offline=True).call_tool,
        "optimize_serving",
        options | {"experiment": "scheduler", "max_response_ms": 200},
    )
    assert isinstance(response, types.CallToolResult)
    data = response.structured_content
    assert data is not None
    assert data["diagnosis"]["baseline_latency"]["fraction"] == 1
    assert data["experiment"] == "scheduler"
    vllm = [t["settings"] for t in data["trials"] if t["engine"] == "vllm"]
    assert [t["max_num_batched_tokens"] for t in vllm] == budgets
    for trial, n in zip(vllm, budgets, strict=True):
        assert trial == vllm[0] | {"max_num_batched_tokens": n}
        assert trial["enable_chunked_prefill"]
    control, tuned = [t["settings"] for t in data["trials"] if t["engine"] == "sglang"]
    assert tuned == control | {"chunked_prefill_size": budgets[1]}
    assert worker.call_count == len(budgets) + 3
