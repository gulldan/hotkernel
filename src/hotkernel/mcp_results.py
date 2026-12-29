"""Expose English text and structured evidence over the same MCP call."""

from __future__ import annotations

from functools import partial, wraps
from typing import TYPE_CHECKING, Any

import anyio
from mcp.types import CallToolResult, TextContent

from hotkernel.cpu.profile import render_profile_summary
from hotkernel.cpu.summary import render_search_summary, render_verify_summary
from hotkernel.mcp_search import progress_callback
from hotkernel.runtime import process
from hotkernel.terminal import render_terminal

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from types import FunctionType

    from mcp.server.mcpserver import Context

Result = dict[str, Any]


def _kernels(data: Result) -> str:
    timed = data.get("timed", {}).get("kernels")
    rows = timed or data.get("kernels") or data.get("top") or []
    lines = []
    for row in rows[:5]:
        label = row.get("short_name") or row.get("name") or "Unnamed kernel"
        parts = [str(label)[:120]]
        if "total_ns" in row:
            parts.append(f"{row['total_ns'] / 1e6:.4g} ms total")
        elif "duration_us" in row:
            parts.append(f"{row['duration_us']:.4g} µs per launch")
        elif "device_time_us" in row:
            parts.append(f"{row['device_time_us'] / 1e3:.4g} ms on GPU")
        if "calls" in row:
            parts.append(f"{row['calls']:,} calls")
        lines.append(" · ".join(parts))
    if not lines:
        lines.append("No CUDA kernels recorded.")
    if path := data.get("report"):
        scope = "Timed range" if timed else "Full capture"
        lines.insert(0, f"{scope} · {path}")
    elif note := data.get("note"):
        lines.append(note)
    return "\n".join(lines)


def _copies(data: Result) -> str:
    return (
        "\n".join(
            f"GPU {row['device_id']} · {row['direction'] or row['kind']} · "
            f"{row['bytes']:,} bytes · {row['sum_duration_ms']:.4g} ms summed"
            for row in data["copies"][:8]
        )
        or "No CUDA copies recorded."
    )


def _roofline(data: Result) -> str:
    parts = [str(data.get("gpu") or data.get("sm") or "GPU"), data["dtype"]]
    if "bound" in data:
        parts.append(f"{data['bound']} bound")
    for key, unit in (
        ("peak_tflops", "TFLOP/s"),
        ("mem_gbs", "GB/s"),
        ("attainable_ms", "ms estimated"),
    ):
        if (rate := data.get(key)) is not None:
            parts.append(f"{rate:g} {unit}")
    return " · ".join(parts)


def _verify(data: Result) -> str:
    ratio = data.get("speedup")
    speed = f" · {ratio:.4g}\N{MULTIPLICATION SIGN}" if ratio is not None else ""
    return f"{data['verdict']}{speed}\n{data['reason']}"


def _hardware(data: Result) -> str:
    return (
        "\n".join(
            f"{gpu['name']} · {gpu['sm'] or 'unknown SM'} · driver {gpu['driver']}"
            for gpu in data["gpus"]
        )
        or "No GPUs detected."
    )


def _brief(name: str, data: Result) -> str:
    if "error" in data:
        return str(data["error"] or f"{name} failed.")
    if summary := data.get("summary"):
        return str(summary)
    if name in _RENDERERS:
        return _RENDERERS[name](data)
    if name in _FORMATS:
        return _FORMATS[name].format_map(data)
    return render_terminal(data)


_RENDERERS: dict[str, Callable[[Result], str]] = {
    "profile_cpu": render_profile_summary,
    "verify_cpu": render_verify_summary,
    "search_cpu": render_search_summary,
    "gpu_info": _hardware,
    "roofline": _roofline,
    "profile": _kernels,
    "top_kernels": _kernels,
    "torch_trace": _kernels,
    "memory_transfers": _copies,
    "verify": _verify,
}
_REPORT = "HTML report  {report}\nWorkloads  {workloads}"
_FORMATS = {
    "report_cpu": _REPORT,
    "report_results": _REPORT,
    "cpu_info": "{model} · core {core} · {architecture}",
    "calibrate": "GPU calibration  {calibration_file}\nReused cached measurements  {cached}",
    "bench": "{mean_ms:.5g} ms mean · {n} runs · all checks passed  {all_ok}",
    "profile_tensorrt": (
        "TensorRT · {samples} samples\n"
        "Top layer  {top_layers[0][name]} · {top_layers[0][mean_ms]:.4g} ms"
    ),
    "disasm": "{path} · {level} · {n_lines:,} lines\n{text:.1800}",
    "compare_hub": "Hub kernels · {status}\nRecommended candidate  {recommended}",
    "record": "{verdict} · {advice}\nLeaderboard  {leaderboard}",
    "new_target": "Baseline  {files[baseline]}\nCandidate  {files[candidate]}",
}


def response(name: str, data: Result) -> CallToolResult:
    """Preserve negative verdicts as measurements. Mark failed operations as tool errors."""
    if name == "profile" and data.get("parse_error") and "error" not in data:
        data = {**data, "error": f"Cannot parse the Nsight capture. {data['parse_error']}"}
    return CallToolResult(
        content=[TextContent(type="text", text=_brief(name, data))],
        structured_content=data,
        is_error="error" in data,
    )


def text_response(
    tool: FunctionType,
) -> Callable[..., Awaitable[CallToolResult]]:
    """Keep workload execution off the event loop and preserve the callable's input schema."""

    @wraps(tool)
    async def query(*, progress: Context | None = None, **options: object) -> CallToolResult:
        if progress is not None:
            options["progress"] = progress_callback(progress)
        with process.cancellable(anyio.from_thread.check_cancelled):
            data = await anyio.to_thread.run_sync(partial(tool, **options))
        return response(tool.__name__, data)

    return query
