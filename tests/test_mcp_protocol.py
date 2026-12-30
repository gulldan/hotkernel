"""Exercise actual stdio frames, including protocol errors and cancellation, without a GPU."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import pytest
from jsonschema import Draft202012Validator
from mcp import Client, MCPError, StdioServerParameters, types

from hotkernel import server
from hotkernel.mcp_catalog import CATALOG
from hotkernel.mcp_results import response

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

_CSV = str(Path(__file__).parent / "fixtures" / "nsys_cuda_gpu_kern_sum.csv")
_MODERN = "2026-07-28"
_LEGACY = "2025-11-25"
_CLIENT = {"name": "hotkernel-tests", "version": "1"}
_FRAME = dict[str, Any]
_RESULT_TYPES = {
    "initialize": "InitializeResult",
    "server/discover": "DiscoverResult",
    "tools/list": "ListToolsResult",
    "tools/call": "CallToolResult",
    "prompts/get": "GetPromptResult",
    "completion/complete": "CompleteResult",
}


class _Peer:
    def __init__(self, process: asyncio.subprocess.Process, version: str) -> None:
        self.process = process
        self.methods: dict[int, str] = {}
        self.schema = None
        root = os.environ.get("HOTKERNEL_MCP_SCHEMAS")
        if root is not None and version in (_LEGACY, _MODERN):
            source = Path(root) / version / "schema.json"
            self.schema = Draft202012Validator(json.loads(source.read_bytes()))
        self.meta = (
            {
                "io.modelcontextprotocol/protocolVersion": version,
                "io.modelcontextprotocol/clientCapabilities": {},
                "io.modelcontextprotocol/clientInfo": _CLIENT,
            }
            if version == _MODERN
            else {}
        )

    async def send(self, method: str, params: _FRAME, request: int | None = None) -> None:
        stream = self.process.stdin
        assert stream is not None
        message: _FRAME = {"jsonrpc": "2.0", "method": method, "params": params}
        if request is not None:
            message["id"] = request
            self.methods[request] = method
            if self.meta:
                params["_meta"] = {**self.meta, **params.get("_meta", {})}
        stream.write((json.dumps(message) + "\n").encode())
        await stream.drain()

    async def receive(self, request: int | None = None) -> _FRAME:
        stream = self.process.stdout
        assert stream is not None
        async with asyncio.timeout(8):
            frame = json.loads(await stream.readline())
        assert frame["jsonrpc"] == "2.0"
        assert frame.get("id") == request
        if self.schema is not None:
            self._validate(request, frame)
        return frame

    def _validate(self, request: int | None, frame: _FRAME) -> None:
        assert self.schema is not None
        if request is None:
            kind = "ProgressNotification"
        elif "error" in frame:
            kind = "JSONRPCErrorResponse"
        else:
            result = _RESULT_TYPES[self.methods[request]]
            self.schema.evolve(schema={"$ref": f"#/$defs/{result}"}).validate(frame["result"])
            kind = f"{result}Response" if self.meta else "JSONRPCResultResponse"
        self.schema.evolve(schema={"$ref": f"#/$defs/{kind}"}).validate(frame)

    async def call(self, request: int, name: str, **arguments: object) -> _FRAME:
        await self.send("tools/call", {"name": name, "arguments": arguments}, request)
        return await self.receive(request)


@asynccontextmanager
async def _stdio(version: str, root: Path) -> AsyncGenerator[_Peer]:
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "hotkernel.cli",
        "--offline",
        env={
            **os.environ,
            "HOTKERNEL_PYTHON": sys.executable,
            "HOTKERNEL_LOCK": str(root / "device.lock"),
            "HOTKERNEL_VLLM_PYTHON": str(root / "absent"),
            "PATH": str(root),
        },
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
    )
    peer = _Peer(process, version)
    try:
        if version == _MODERN:
            await peer.send("server/discover", {}, 0)
        else:
            await peer.send(
                "initialize",
                {"protocolVersion": version, "capabilities": {}, "clientInfo": _CLIENT},
                0,
            )
        start = (await peer.receive(0))["result"]
        assert {"tools", "resources", "prompts", "completions"} <= start["capabilities"].keys()
        if version != _MODERN:
            assert start["protocolVersion"] == version
            await peer.send("notifications/initialized", {})
        else:
            assert version in start["supportedVersions"]
        yield peer
    finally:
        assert process.stdin is not None
        process.stdin.close()
        try:
            async with asyncio.timeout(5):
                assert await process.wait() == 0
        finally:
            if process.returncode is None:
                process.kill()
                await process.wait()


def test_catalog_matches_execution_and_schema_defaults() -> None:
    service = server._mcp_server(offline=False)
    tools = asyncio.run(service.list_tools())
    assert {tool.name for tool in tools} == set(CATALOG) == {f.__name__ for f in server._TOOLS}
    for tool in tools:
        assert tool.title is not None
        assert tool.description is not None
        assert len(tool.description) < 130
        assert tool.annotations is not None
        assert tool.annotations.read_only_hint is not None
        assert tool.annotations.open_world_hint is not None
        assert tool.input_schema["additionalProperties"] is False
        assert tool.output_schema is not None
        Draft202012Validator.check_schema(tool.input_schema)
        Draft202012Validator.check_schema(tool.output_schema)
        assert not Draft202012Validator(tool.output_schema).is_valid({})
        for name, field in tool.input_schema["properties"].items():
            assert name not in ("ctx", "progress")
            if "default" in field:
                Draft202012Validator(field).validate(field["default"])


def test_tiered_queue_schema_requires_a_decode_search() -> None:
    tools = asyncio.run(server._mcp_server(offline=True).list_tools())
    serving = next(t for t in tools if t.name == "optimize_serving")
    validator = Draft202012Validator(serving.input_schema)
    tiered = {
        "model": "unused",
        "workload": "unused",
        "engines": ["vllm"],
        "replay": "invariant",
        "queue_policy": "tiered",
    }
    assert not validator.is_valid(tiered)
    assert not validator.is_valid({**tiered, "experiment": "adaptive"})
    for mode in ("decode", "full_vocab", "draft"):
        validator.validate({**tiered, "experiment": mode})
    calibrated = {**tiered, "experiment": "draft", "draft_head": "/weights/head.safetensors"}
    validator.validate(calibrated)
    for change in ({"experiment": "decode"}, {"replay": "fixed"}, {"draft_head": "bad.pt"}):
        assert not validator.is_valid(calibrated | change)


@pytest.mark.parametrize("version", [_LEGACY, _MODERN])
def test_stdio_discovery_calls_errors_and_completion(version: str, tmp_path: Path) -> None:
    async def run() -> None:
        async with _stdio(version, tmp_path) as peer:
            await peer.send("tools/list", {}, 1)
            tools = {t["name"]: t for t in (await peer.receive(1))["result"]["tools"]}
            assert set(tools) == set(CATALOG) - {"compare_hub"}
            assert tools["profile"]["annotations"]["openWorldHint"] is True
            assert tools["report_results"]["annotations"]["destructiveHint"] is False
            assert tools["top_kernels"]["annotations"]["readOnlyHint"] is True
            serving = tools["optimize_serving"]["inputSchema"]
            assert {"nsight", "adaptive", "decode", "nvfp4"} <= set(
                serving["properties"]["experiment"]["enum"]
            )
            validator = Draft202012Validator(serving)
            for mode in ("adaptive", "decode", "nvfp4"):
                args = {"model": "unused", "workload": "unused", "experiment": mode}
                plan = {**args, "engines": ["vllm"], "replay": "invariant"}
                validator.validate(plan)
                validator.validate({**plan, "require_faster_ttft": True})
                assert not validator.is_valid(args)
                assert not validator.is_valid({**plan, "engines": ["vllm", "sglang"]})
                assert not validator.is_valid({**plan, "replay": "continuous"})
            success = tools["optimize_serving"]["outputSchema"]["anyOf"][0]
            architecture = success["properties"]["architecture"]
            assert "architecture" not in success["required"]
            assert {"device", "priority", "trials"} <= set(architecture["required"])
            await peer.send(
                "completion/complete",
                {
                    "ref": {"type": "ref/prompt", "name": "bottleneck"},
                    "argument": {"name": "kind", "value": "ns"},
                },
                2,
            )
            assert (await peer.receive(2))["result"]["completion"]["values"] == ["nsight"]
            await peer.send(
                "prompts/get",
                {"name": "bottleneck", "arguments": {"kind": "bad", "target": "x"}},
                3,
            )
            assert (await peer.receive(3))["error"]["code"] == -32602
            assert (await peer.call(4, "compare_hub"))["error"]["code"] == -32602
            await peer.send("tools/call", {"name": "profile", "arguments": []}, 5)
            assert (await peer.receive(5))["error"]["code"] == -32602
            output = tmp_path / "absent.html"
            result = (
                await peer.call(6, "report_results", results=[_CSV], output=str(output), limmit=3)
            )["result"]
            assert result["isError"]
            assert "limmit" in result["structuredContent"]["error"]
            assert not output.exists()
            result = (await peer.call(7, "profile", cmd="private input"))["result"]
            assert result["isError"]
            assert "cmd" in result["structuredContent"]["error"]
            assert "private input" not in json.dumps(result)
            result = (await peer.call(8, "top_kernels", summary_csv=_CSV, n=1))["result"]
            assert not result.get("isError")
            assert "vectorized_elementwise_kernel" in result["content"][0]["text"]
            assert "8.006 ms" in result["content"][0]["text"]
            assert len(result["structuredContent"]["kernels"]) == 1
            Draft202012Validator(tools["top_kernels"]["outputSchema"]).validate(
                result["structuredContent"]
            )
            error = (await peer.call(9, "memory_transfers", sqlite_file=str(output)))["result"]
            assert error["isError"]
            assert error["content"][0]["text"] == error["structuredContent"]["error"]
            Draft202012Validator(tools["memory_transfers"]["outputSchema"]).validate(
                error["structuredContent"]
            )

    asyncio.run(run())


def test_adaptive_serving_guidance_and_validation_over_stdio() -> None:
    async def run() -> None:
        params = StdioServerParameters(
            command=sys.executable, args=["-m", "hotkernel.cli", "--offline"]
        )
        async with Client(params, validate_tool_results=True) as client:
            manual = await client.read_resource("hotkernel://tools/optimize_serving")
            assert isinstance(manual.contents[0], types.TextResourceContents)
            assert "experiment=adaptive" in manual.contents[0].text
            prompt = await client.get_prompt(
                "bottleneck", {"kind": "serving", "target": "requests.json"}
            )
            content = prompt.messages[0].content
            assert isinstance(content, types.TextContent)
            assert "experiment='adaptive'" in content.text
            result = await client.call_tool(
                "optimize_serving",
                {
                    "model": "unused",
                    "workload": "unused",
                    "engines": ["vllm"],
                    "replay": "continuous",
                    "experiment": "adaptive",
                },
            )
            assert isinstance(result, types.CallToolResult)
            assert result.is_error
            assert result.structured_content is not None
            assert "invariant" in result.structured_content["error"]

    asyncio.run(run())


def test_reports_only_has_no_workload_tools_resources_or_prompts(tmp_path: Path) -> None:
    async def run() -> None:
        params = StdioServerParameters(
            command=sys.executable, args=["-m", "hotkernel.cli", "--reports-only"]
        )
        async with Client(params, validate_tool_results=True) as client:
            tools = (await client.list_tools()).tools
            names = {t.name for t in tools}
            assert names == {f.__name__ for f in server._REPORT_QUERIES}
            assert all(t.annotations and t.annotations.read_only_hint for t in tools)
            resources = (await client.list_resources()).resources
            assert {str(r.uri) for r in resources} == {f"hotkernel://tools/{n}" for n in names}
            doc = await client.read_resource("hotkernel://tools/inspect_nsight")
            assert isinstance(doc, types.ReadResourceResult)
            assert isinstance(doc.contents[0], types.TextResourceContents)
            assert "next_offset" in doc.contents[0].text
            result = await client.call_tool("inspect_nsight", {"result_file": _CSV})
            assert isinstance(result, types.CallToolResult)
            assert not result.is_error
            assert result.structured_content is not None
            assert result.structured_content["row_count"] == 3
            with pytest.raises(MCPError) as rejected:
                await client.call_tool("bench", {"script": str(tmp_path / "unknown.py")})
            assert rejected.value.code == -32602
            with pytest.raises(MCPError):
                await client.get_prompt("bottleneck", {"kind": "serving", "target": "a"})
            with pytest.raises(MCPError):
                await client.read_resource("hotkernel://tools/bench")

    asyncio.run(run())


@pytest.mark.parametrize("version", [_LEGACY, _MODERN])
def test_cancel_stops_workload_and_releases_lock(version: str, tmp_path: Path) -> None:
    script = tmp_path / "wait.py"
    pid_file = tmp_path / "running"
    script.write_text(
        "import os, sys, time\n"
        "assert sys.stdin.read(1) == ''\n"
        f"with open({str(pid_file)!r}, 'w') as f: f.write(str(os.getpid()))\n"
        "time.sleep(20)\n"
    )

    async def run() -> None:
        async with _stdio(version, tmp_path) as peer:
            arguments = {"script": str(script), "n": 1, "warmup": 0}
            await peer.send("tools/call", {"name": "bench", "arguments": arguments}, 1)
            async with asyncio.timeout(5):
                # The worker and test only share the filesystem.
                while not pid_file.exists() or not pid_file.stat().st_size:  # noqa: ASYNC110
                    await asyncio.sleep(0.02)
            pid = int(pid_file.read_text())
            assert not (await peer.call(2, "top_kernels", summary_csv=_CSV))["result"].get(
                "isError"
            )
            await peer.send("notifications/cancelled", {"requestId": 1})
            async with asyncio.timeout(4):
                while True:
                    try:
                        os.kill(pid, 0)
                    except ProcessLookupError:
                        break
                    await asyncio.sleep(0.03)
            script.write_text('print(\'{"ms":1.25,"ok":false}\')\n')
            result = (await peer.call(3, "bench", **arguments))["result"]
            assert not result.get("isError")
            assert result["structuredContent"]["all_ok"] is False
            assert "1.25 ms" in result["content"][0]["text"]

    asyncio.run(run())


def test_incorrect_candidate_is_a_measurement() -> None:
    data = {"speedup": None, "verdict": "incorrect", "reason": "Candidate output differs."}
    result = response("verify", data)
    assert not result.is_error
    assert result.structured_content == data
    assert isinstance(result.content[0], types.TextContent)
    assert "incorrect" in result.content[0].text


def test_server_rejects_result_outside_advertised_schema() -> None:
    service = server._mcp_server(offline=True)
    malformed = response("inspect_nsight", {"summary": "Missing tool and source."})
    with patch("mcp.server.mcpserver.MCPServer.call_tool", return_value=malformed):
        result = asyncio.run(service.call_tool("inspect_nsight", {"result_file": _CSV}))
    assert isinstance(result, types.CallToolResult)
    assert result.is_error
    assert result.structured_content is not None
    assert "output schema" in result.structured_content["error"]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("concurrency", "16"),
        ("concurrency", True),
        ("repeats", 1),
        ("experiment", "secret-input"),
        ("engines", ["vllm", "vllm"]),
        ("engines", ["secret-input"]),
        ("progress", "secret-input"),
    ],
)
def test_invalid_options_never_reach_a_workload(field: str, value: object) -> None:
    service = server._mcp_server(offline=True)
    arguments = {"model": "unused", "workload": "unused", field: value}
    with patch("mcp.server.mcpserver.MCPServer.call_tool") as dispatch:
        result = asyncio.run(service.call_tool("optimize_serving", arguments))
    dispatch.assert_not_called()
    assert isinstance(result, types.CallToolResult)
    assert result.is_error
    assert result.structured_content is not None
    assert field in result.structured_content["error"]
    assert "secret-input" not in result.model_dump_json()


@pytest.mark.parametrize("version", ["2024-11-05", "2025-03-26", "2025-06-18"])
def test_clients_before_structured_results_receive_lossless_text(
    version: str, tmp_path: Path
) -> None:
    async def run() -> None:
        async with _stdio(version, tmp_path) as peer:
            result = (await peer.call(1, "top_kernels", summary_csv=_CSV))["result"]
            message = result["content"][0]["text"]
            if version == "2025-06-18":
                assert message.startswith("vectorized_elementwise_kernel")
            else:
                assert json.loads(message) == result["structuredContent"]

    asyncio.run(run())


@pytest.mark.parametrize("version", [_LEGACY, _MODERN])
def test_progress_requires_a_token_and_preserves_zero(version: str, tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text("{}")
    queries = {
        "eos": 7,
        "warm": [{"id": "warm", "prompt": [100], "limit": 1}],
        "queries": [
            {"id": "private-A", "prompt": [11, 12], "limit": 3},
            {"id": "private-B", "prompt": [13], "limit": 2},
        ],
    }
    workload = tmp_path / "workload.json"
    workload.write_text(json.dumps(queries))
    arguments = {"model": str(tmp_path), "workload": str(workload), "concurrency": 2}

    async def run() -> None:
        async with _stdio(version, tmp_path) as peer:
            silent = (await peer.call(1, "optimize_serving", **arguments))["result"]
            assert silent["isError"]
            assert "executable not found" in silent["structuredContent"]["error"]
            await peer.send(
                "tools/call",
                {"name": "optimize_serving", "arguments": arguments, "_meta": {"progressToken": 0}},
                2,
            )
            for index in (1, 2):
                event = await peer.receive()
                assert event["method"] == "notifications/progress"
                assert event["params"]["progressToken"] == 0
                assert event["params"]["progress"] == index
                assert "private-" not in json.dumps(event)
            assert (await peer.receive(2))["result"]["isError"]

    asyncio.run(run())
