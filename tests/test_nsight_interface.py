"""Exercise the public CLI and a real offline MCP session on saved Nsight files."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from mcp import ClientSession, StdioServerParameters, stdio_client, types

_FIXTURES = Path(__file__).parent / "fixtures"
_COMPUTE = str(_FIXTURES / "ncu_raw.csv")
_SYSTEMS = str(_FIXTURES / "nsys_cuda_gpu_kern_sum.csv")
_OFFLINE = ["-m", "hotkernel.cli", "--offline"]


def _cli(path: str, *args: str, code: int = 0) -> str:
    run = subprocess.run(  # noqa: S603 -- local CLI and fixed fixture arguments
        [sys.executable, *_OFFLINE, "nsight", path, *args],
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == code, (run.stdout, run.stderr)
    return run.stdout.strip()


def _check_summary(data: dict[str, Any], path: str, tool: str, count: int) -> None:
    assert data["tool"] == tool
    assert data["source"] == path
    assert data["row_count"] == count
    assert isinstance(data["summary"], str)
    assert data["summary"].strip()
    diagnosis = data["diagnosis"]
    for key in ("headline", "scope", "next_step", "next_tool"):
        assert diagnosis[key]
    for key in ("evidence", "limitations"):
        assert isinstance(diagnosis[key], list)
        assert diagnosis[key]


def test_nsight_cli_output_modes_and_launch_filter() -> None:
    summary = json.loads(_cli(_COMPUTE))
    _check_summary(summary, _COMPUTE, "ncu", 2)
    assert _cli(_COMPUTE, "--summary") == summary["summary"].strip()
    visual = _cli(_COMPUTE, "--visual")
    assert visual
    assert not visual.startswith("{")
    page = json.loads(
        _cli(
            _COMPUTE,
            "--view",
            "kernels",
            "--kernel",
            "gather_rows",
            "--order-by",
            "dram",
            "--limit",
            "1",
            "--json",
        )
    )
    (launch,) = page["kernels"]
    assert launch["metrics"]["dram_throughput_pct"] == 9.8
    assert page["next_offset"] is None


def test_nsight_cli_selects_timeline_window(tmp_path: Path) -> None:
    path = tmp_path / "activity.sqlite"
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (deviceId, start, end, name);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (1, 1000, 5000, 'gather');
        """)
    data = json.loads(
        _cli(str(path), "--view", "timeline", "--device", "1", "--start-us", "0.5", "--end-us", "3")
    )
    (event,) = data["timeline"]["events"]
    assert (event["start_us"], event["end_us"]) == (0.5, 3)
    assert json.loads(_cli(_SYSTEMS, "--view", "timeline", code=1))["error"]


def test_nsight_cli_compares_matching_kernels_in_microseconds(tmp_path: Path) -> None:
    baseline = tmp_path / "before.csv"
    baseline.write_text(Path(_SYSTEMS).read_text().replace("8006003", "9006003"))
    result = json.loads(_cli(_SYSTEMS, "--baseline-file", str(baseline), "--limit", "1"))
    assert result["comparison"]["matched"] == 3
    (changed,) = result["comparison"]["rows"]
    assert changed["delta_us"] == pytest.approx(-1000)
    assert result["next_offset"] == 1


async def _call(client: ClientSession, name: str, **args: object) -> dict[str, Any]:
    result = await client.call_tool(name, args)
    assert isinstance(result, types.CallToolResult)
    assert not result.is_error
    data = result.structured_content
    assert data is not None
    assert "error" not in data, data
    text = result.content[0]
    assert isinstance(text, types.TextContent)
    assert text.text.strip()
    assert not text.text.startswith("{")
    if name == "report_results":
        assert data["report"] in text.text
        assert str(data["workloads"]) in text.text
    else:
        assert text.text == data["summary"]
    return data


async def _session(output: Path) -> None:
    params = StdioServerParameters(command=sys.executable, args=_OFFLINE)
    async with stdio_client(params) as (read, write), ClientSession(read, write) as client:
        await client.initialize()
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}
        inspect = tools["inspect_nsight"]
        assert inspect.annotations is not None
        assert inspect.annotations.read_only_hint is True
        assert inspect.output_schema is not None
        assert {
            "result_file",
            "view",
            "kernel",
            "order_by",
            "offset",
            "limit",
            "device",
            "start_us",
            "end_us",
            "baseline_file",
        } <= inspect.input_schema["properties"].keys()
        assert "instructions" in inspect.input_schema["properties"]["view"]["enum"]
        assert {"device", "start_us", "end_us", "include_source"} <= tools[
            "report_results"
        ].input_schema["properties"].keys()
        prompt = await client.get_prompt("bottleneck", {"kind": "nsight", "target": _COMPUTE})
        assert isinstance(prompt, types.GetPromptResult)
        text = prompt.messages[0].content
        assert isinstance(text, types.TextContent)
        assert "inspect_nsight" in text.text
        assert _COMPUTE in text.text

        for path, tool, count in ((_COMPUTE, "ncu", 2), (_SYSTEMS, "nsys", 3)):
            result = await _call(client, "inspect_nsight", result_file=path)
            _check_summary(result, path, tool, count)
            replay = await _call(client, "explain_result", result_file=path)
            assert replay["diagnosis"]["headline"] == result["diagnosis"]["headline"]

        query = {"result_file": _SYSTEMS, "view": "kernels", "limit": 2}
        first = await _call(client, "inspect_nsight", **query)
        assert first["next_offset"] == 2
        last = await _call(client, "inspect_nsight", offset=first["next_offset"], **query)
        assert last["next_offset"] is None
        rows = first["kernels"] + last["kernels"]
        assert [row["total_ns"] for row in rows] == [8_006_003, 121_568, 64_768]

        report = await _call(
            client, "report_results", results=[_COMPUTE, _SYSTEMS], output=str(output)
        )
        assert report["workloads"] == 2
        assert report["report"] == str(output)


def test_nsight_mcp_inspection_replay_and_report(tmp_path: Path) -> None:
    output = tmp_path / "nsight.html"
    asyncio.run(_session(output))
    html = output.read_text(encoding="utf-8")
    assert "gather_rows_kernel" in html
    assert "vectorized_elementwise_kernel" in html
