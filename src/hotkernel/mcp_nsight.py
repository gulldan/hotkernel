"""Expose an English text response and structured evidence over the same MCP call."""

from __future__ import annotations

from functools import partial, wraps

import anyio
from mcp.types import CallToolResult, TextContent

from hotkernel.profiling.insights import inspect_nsight


@wraps(inspect_nsight)
async def query_profile(**options: object) -> CallToolResult:
    """Keep native exports off the server event loop and preserve the tool schema."""
    data = await anyio.to_thread.run_sync(partial(inspect_nsight, **options))
    text = data.get("error") or data.get("summary")
    return CallToolResult(
        content=[TextContent(type="text", text=str(text))],
        structured_content=data,
        is_error="error" in data,
    )
