"""Check the CLI and a real MCP client across an offline stdio boundary."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from mcp import ClientSession, StdioServerParameters, stdio_client, types

from hotkernel import server
from hotkernel.cpu.host import cpu_env
from hotkernel.hub.compare import compare_hub
from hotkernel.runtime import process


def test_offline_workload_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOTKERNEL_OFFLINE", "1")
    monkeypatch.setenv("HK_STAGES", "1")
    result = process.run(
        [
            sys.executable,
            "-c",
            (
                "import os; print(os.environ['UV_OFFLINE'], os.environ['HF_HUB_OFFLINE'], "
                "'HK_STAGES' in os.environ)"
            ),
        ],
        env=cpu_env(),
    )
    assert result["stdout"].strip() == "1 1 False"
    assert os.environ["HK_STAGES"] == "1"
    assert "Offline" in compare_hub("missing.py")["error"]


def test_cli_offline_and_summary(tmp_path: Path) -> None:
    command = [sys.executable, "-m", "hotkernel.cli", "--offline"]
    hub = subprocess.run(  # noqa: S603 -- local CLI with fixed test arguments
        [*command, "hub", "missing.py"], capture_output=True, text=True, check=False
    )
    assert hub.returncode == 1
    assert "Offline" in json.loads(hub.stdout)["error"]
    data = tmp_path / "profile.json"
    data.write_text(json.dumps({"event": "cycles:u", "error": "perf record failed: no permission"}))
    output = subprocess.run(  # noqa: S603 -- local CLI with fixed test arguments
        [*command, "explain", str(data), "--summary"], capture_output=True, text=True, check=False
    )
    assert output.returncode == 1
    assert "no permission" in output.stdout
    assert "verify_cpu" in output.stdout


async def _offline_session(path: str) -> None:
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "hotkernel.cli", "--offline"]
    )
    async with (
        stdio_client(params) as (read, write),
        ClientSession(read, write) as client,
    ):
        init = await client.initialize()
        assert init.instructions is not None
        assert "Offline mode" in init.instructions
        tools = {t.name: t for t in (await client.list_tools()).tools}
        assert set(tools) == {func.__name__ for func in server._TOOLS} - {"compare_hub"}
        assert set(tools["search_cpu"].input_schema["properties"]) == {"plan_file", "out_dir"}
        explanation = tools["explain_result"]
        assert explanation.output_schema is not None
        assert explanation.annotations is not None
        assert explanation.annotations.read_only_hint is True
        assert "bottleneck" in {p.name for p in (await client.list_prompts()).prompts}
        prompt = await client.get_prompt("bottleneck", {"kind": "saved", "target": path})
        assert isinstance(prompt, types.GetPromptResult)
        content = prompt.messages[0].content
        assert isinstance(content, types.TextContent)
        assert "explain_result" in content.text
        result = await client.call_tool("explain_result", {"result_file": path})
        assert isinstance(result, types.CallToolResult)
        assert not result.is_error
        value = result.structured_content
        assert value is not None
        assert value["diagnosis"]["next_tool"] == "explain_result"
        message = result.content[0]
        assert isinstance(message, types.TextContent)
        assert json.loads(message.text) == value
        output = Path(path).with_suffix(".html")
        assert not output.exists()
        report = await client.call_tool(
            "report_results", {"results": [path], "output": str(output)}
        )
        assert isinstance(report, types.CallToolResult)
        assert report.structured_content == {"report": str(output), "workloads": 1}
        assert "snapshot" in output.read_text(encoding="utf-8")


def test_offline_mcp_replays_progress_without_launching_a_command(tmp_path: Path) -> None:
    path = tmp_path / "search.json"
    path.write_text(
        json.dumps(
            {
                "schema": 1,
                "plan": {"name": "snapshot", "command": "does-not-exist"},
                "trials": [],
                "checks": [],
                "status": "running",
                "phase": "control",
                "baseline": {},
            }
        )
    )
    asyncio.run(_offline_session(str(path)))


@pytest.mark.skipif(
    not sys.platform.startswith("linux") or shutil.which("taskset") is None,
    reason="requires Linux taskset",
)
def test_search_sends_progress_even_on_failed_control(tmp_path: Path) -> None:
    plan = tmp_path / "plan.json"
    plan.write_text(
        json.dumps(
            {
                "name": "failing control",
                "screen": "one",
                "holdout": "two",
                "parameters": {"mode": ["a", "b"]},
                "command": "false {mode} {case}",
            }
        )
    )
    out = tmp_path / "search"
    events = []

    async def collect(progress: float, total: float | None, message: str | None) -> None:
        events.append((progress, total, message))

    async def run() -> None:
        params = StdioServerParameters(
            command=sys.executable, args=["-m", "hotkernel.cli", "--offline"]
        )
        async with stdio_client(params) as (read, write), ClientSession(read, write) as client:
            await client.initialize()
            response = await client.call_tool(
                "search_cpu",
                {"plan_file": str(plan), "out_dir": str(out)},
                progress_callback=collect,
            )
            assert isinstance(response, types.CallToolResult)
            assert response.structured_content is not None
            assert response.structured_content["status"] == "error"

    asyncio.run(run())
    assert [event[0] for event in events] == [1, 2]
    assert events[0][2].startswith("control")
    assert events[1][2].startswith("finished")
    assert json.loads((out / "search.json").read_text())["status"] == "error"
