"""Send a progress notification for CPU checkpoints and LLM serving trials."""

from __future__ import annotations

from functools import partial
from typing import Annotated

import anyio
from mcp.server.mcpserver import Context  # noqa: TC002 -- MCP injects this at runtime
from mcp.types import CallToolResult  # noqa: TC002 -- MCP reads the schema at registration

from hotkernel.cpu.search import Result, search_cpu
from hotkernel.mcp_results import text_response
from hotkernel.serving import optimize_serving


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


async def run_serving(  # noqa: PLR0913 -- MCP injects only the context
    model: str,
    workload: str,
    ctx: Context,
    *,
    engines: list[str] | None = None,
    experiment: str = "tune",
    replay: str = "continuous",
    seed: int = 42,
    sglang_backend: str = "auto",
    concurrency: int = 16,
    repeats: int = 2,
    max_model_len: int = 4096,
    by_category: bool = False,
    memory_fraction: float = 0.23,
    kv_cache_mib: int | None = 1024,
    min_speedup: float = 1.03,
    timeout: int = 600,  # noqa: ASYNC109 -- subprocess deadline
    save: str | None = None,
    evidence_dir: str | None = None,
) -> Annotated[CallToolResult, Result]:
    """Send progress without exposing prompts, output tokens or process logs."""
    checkpoint = 0
    try:
        session = ctx.session
    except ValueError:  # An in-process call_tool has no transport.
        session = None

    def notify(message: str) -> None:
        nonlocal checkpoint
        anyio.from_thread.check_cancelled()
        checkpoint += 1
        if session is not None:
            anyio.from_thread.run(ctx.report_progress, checkpoint, None, message)

    return await text_response(optimize_serving)(
        model=model,
        workload=workload,
        engines=engines,
        experiment=experiment,
        replay=replay,
        seed=seed,
        sglang_backend=sglang_backend,
        concurrency=concurrency,
        repeats=repeats,
        max_model_len=max_model_len,
        by_category=by_category,
        memory_fraction=memory_fraction,
        kv_cache_mib=kv_cache_mib,
        min_speedup=min_speedup,
        timeout=timeout,
        save=save,
        evidence_dir=evidence_dir,
        progress=notify,
    )
