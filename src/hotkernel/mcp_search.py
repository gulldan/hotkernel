"""Send a progress notification after each durable CPU search checkpoint."""

from __future__ import annotations

from functools import partial

import anyio
from mcp.server.mcpserver import Context  # noqa: TC002 -- MCP injects this at runtime

from hotkernel.cpu.search import Result, search_cpu


async def run_search(plan_file: str, out_dir: str, ctx: Context) -> Result:
    """Keep the MCP event loop responsive while a local search runs."""
    checkpoint = 0

    def notify(data: Result) -> None:
        nonlocal checkpoint
        anyio.from_thread.check_cancelled()
        checkpoint += 1
        trials = data["trials"]
        repeats = sum("repeat" in trial for trial in trials)
        message = (
            f"{data['phase']}  {data['status']}  {len(trials)}/{data['plan']['budget']} screened"
            f"  {repeats} retested  {len(data['checks'])} holdout checks  {data['elapsed_s']:g}s"
        )
        anyio.from_thread.run(ctx.report_progress, checkpoint, None, message)

    return await anyio.to_thread.run_sync(partial(search_cpu, plan_file, out_dir, progress=notify))
