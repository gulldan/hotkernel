"""Bridge search checkpoints to the current MCP request."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import anyio

if TYPE_CHECKING:
    from collections.abc import Callable

    from mcp.server.mcpserver import Context


def _cpu_message(data: dict[str, Any]) -> str:
    trials = data["trials"]
    repeats = sum("repeat" in trial for trial in trials)
    return (
        f"{data['phase']}  {data['status']}  {len(trials)}/{data['plan']['budget']} screened"
        f"  {repeats} retested  {len(data['checks'])} holdout checks  {data['elapsed_s']:g}s"
    )


def progress_callback(ctx: Context) -> Callable[[str | dict[str, Any]], None]:
    """Keep request tokens in the SDK and workload contents out of notifications."""
    checkpoint = 0
    try:
        request = ctx.request_context
    except ValueError:  # Direct call_tool() has no transport.
        request = None

    def notify(update: str | dict[str, Any]) -> None:
        nonlocal checkpoint
        anyio.from_thread.check_cancelled()
        if request is not None:
            message = update if isinstance(update, str) else _cpu_message(update)
            checkpoint += 1
            anyio.from_thread.run(ctx.report_progress, checkpoint, None, message)

    return notify
