"""Expose an English text response and structured evidence over the same MCP call."""

from __future__ import annotations

from functools import partial, wraps
from typing import TYPE_CHECKING, Any

import anyio
from mcp.types import CallToolResult, TextContent

from hotkernel.terminal import render_terminal

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable


def text_response(
    tool: Callable[..., dict[str, Any]],
) -> Callable[..., Awaitable[CallToolResult]]:
    """Keep profiles off the server event loop and preserve the wrapped tool's schema."""

    @wraps(tool)
    async def query(**options: object) -> CallToolResult:
        data = await anyio.to_thread.run_sync(partial(tool, **options))
        text = data.get("error") or data.get("summary") or render_terminal(data)
        return CallToolResult(
            content=[TextContent(type="text", text=str(text))],
            structured_content=data,
            is_error="error" in data,
        )

    return query
