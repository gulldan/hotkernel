"""Tune local vLLM and SGLang deployments with exact-response gates."""

from __future__ import annotations

import json
from collections.abc import Callable  # noqa: TC003 -- MCP resolves progress annotations
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from hotkernel.results import INPUT_ERRORS, read_json
from hotkernel.runtime import process
from hotkernel.serving.analysis import analyze
from hotkernel.serving.latency import latency_limits
from hotkernel.serving.plan import ENGINES, Search, read_workload
from hotkernel.serving.runner import Runner
from hotkernel.serving.summary import describe_serving

Result = dict[str, Any]


def _finish(result: Result, output: Path | None) -> Result:
    if "error" in result:
        return result
    result = describe_serving(result)
    if output is not None:
        with output.open("x", encoding="utf-8") as f:
            json.dump(result, f, allow_nan=False, indent=2)
            f.write("\n")
    return result


def analyze_serving(  # noqa: PLR0913 -- explicit MCP fields
    workload: str,
    *,
    captures: list[str] | None = None,
    block_sizes: list[int] | None = None,
    by_category: bool = False,
    max_ttft_ms: float | None = None,
    max_response_ms: float | None = None,
    save: str | None = None,
) -> Result:
    """Estimate prefix reuse or compare saved token-level traces from any backend offline.

    Use tokenized JSON with eos and queries (id, prompt, limit, optional scope).
    Each scope is isolated. Supply optional block_sizes in tokens. Estimates exclude
    warmup and other passes. Optional captures are paths to compatible local traces
    with protocol, engine, version, gpu, name and repeated runs. Only compare like
    workloads and conditions. Set by_category to include public query category labels
    and per-task latency, token counts, output limits and agreement.
    Set max_ttft_ms and/or max_response_ms to count on-time requests from raw captures.
    Read diagnosis.action and diagnosis.next_step. Imported traces are observational.
    Never launches an engine or approves deployment.
    """
    try:
        workload_data = read_workload(workload, 2**31 - 1, 1, offline=True, by_category=by_category)
        limits = latency_limits(max_ttft_ms, max_response_ms)
        result = analyze(workload_data, captures, block_sizes, limits)
        return _finish(result, _target(save))
    except INPUT_ERRORS as exc:
        return {"error": f"Serving analysis failed. {exc}"}


def _target(save: str | None) -> Path | None:
    if save is None:
        return None
    path = Path(save).expanduser()
    if path.suffix.lower() != ".json" or path.exists() or path.is_symlink():
        msg = "Choose an unused local .json output path."
        raise ValueError(msg)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def optimize_serving(  # noqa: PLR0913 -- explicit MCP fields
    model: str,
    workload: str,
    *,
    engines: list[str] | None = None,
    experiment: str = "tune",
    queue_policy: str = "default",
    draft_head: str | None = None,
    replay: str = "continuous",
    seed: int = 42,
    sglang_backend: str = "auto",
    concurrency: int = 16,
    repeats: int = 2,
    max_model_len: int = 4096,
    by_category: bool = False,
    max_ttft_ms: float | None = None,
    max_response_ms: float | None = None,
    memory_fraction: float = 0.23,
    sglang_memory_fraction: float | None = None,
    kv_cache_mib: int | None = 1024,
    min_speedup: float = 1.03,
    require_faster_ttft: bool = False,
    timeout: int = 600,
    save: str | None = None,
    evidence_dir: str | None = None,
    progress: Callable[[str], None] | None = None,
) -> Result:
    """Tune local vLLM and SGLang using a trusted model directory and tokenized JSON.

    Supply eos, warm and queries. Each request has a distinct string id, prompt token
    list and positive limit. Set HOTKERNEL_VLLM_PYTHON and HOTKERNEL_SGLANG_PYTHON
    for isolated engine environments. The first engine is the baseline (default vllm).
    vLLM uses a fixed KV cache in MiB. Use kv_cache_mib=null for automatic sizing
    with memory_fraction. Override SGLang separately with sglang_memory_fraction.
    These fractions do not cap total process memory.
    Try scheduling, chunking, fusion and CUDA Graph settings at fixed concurrency.
    Use experiment=control to check repeatability, prefix for off vs reset-per-pass
    cache, scheduler to isolate prefill token budgets, or tune for scheduling
    and fusion. Use experiment=adaptive with engines=["vllm"] and replay=invariant
    to choose trials from GPU capabilities and observed request timing. Read
    architecture.device, architecture.priority and architecture.trials[].phases.
    First-token latency includes queueing.
    Adaptive can test prompt budgets, BF16 projections, fusion and an FP8
    shortlist with BF16 rescoring. Shortlisting can miss the best token.
    Use only for greedy replay and reject any changed token.
    With the same restrictions, experiment=decode compares short-prompt
    priority, native prompt processing, small-batch CUDA projections and
    speculative decoding from each request's own token history. It does
    not use reference answers to propose tokens. Check the first-token
    and full-response tails for long prompts before accepting a priority policy.
    On SM120/121, decode can refine a winning decode worker with NVFP4 ranking.
    Use full_vocab to test both queues, reversible packing and request-local
    drafts while scoring the entire vocabulary in BF16 on every step.
    With experiment="draft", compare two-token lookahead with and without
    fused SwiGLU on packed projections. Optionally supply draft_head, a local
    calibrated .safetensors file for this target. Target verification stays on.
    Use queue_policy="tiered" to fix the same queue for both draft trials.
    For decode or full_vocab, set queue_policy="tiered" to retest the leading configuration
    with priorities based on prompt cost and submission order. Inspect long-prompt
    latency across both launches. The default keeps the original queue trials.
    Both decode modes can fill empty suffix slots with previously discarded
    predictions from the same request. The target verifies each guess before use.
    Adaptive and decode can retest the fastest verified projection with reversible
    BF16 packing. Read architecture.trials[].packing.extra_bytes for the additional
    weight buffers. Large batches retain the original weights and execution path.
    Use experiment=nvfp4 to isolate FP8 vs NVFP4 with the same priority and budget.
    Both rescore the shortlist in BF16 and require full output verification.
    With vLLM and replay=invariant, tune also tests compatible BF16 CUDA
    projections. Use experiment=kernels with vLLM first to isolate projections,
    scheduling and both together.
    Use experiment=nsight to trace a separate warmed pass of each engine control
    and the winner with local Nsight Systems. Inspect trials[].nsight for ranked
    kernel symbols and possible fusion chains. Test supported changes on the same
    inputs. Only unprofiled runs decide speed and exact token agreement.
    Replay continuous refills slots, fixed waits for whole waves, and invariant
    requests batch-independent kernels. All use a greedy BF16 reference and
    alternate request order. Use sglang_backend=auto or a compatible backend.
    Verify actual repeatability regardless of mode. Use by_category only for public
    category labels to inspect latency, output limits and agreement per task.
    Set max_model_len for the tested window including the response budget.
    Require stable reference outputs, identical full responses, min_speedup
    in requests/s on every pass and no P95 regression. Recheck the baseline after a
    provisional win. Set require_faster_ttft=True to require a strictly lower
    first-token p95 than both baseline launches, including on candidate restart.
    With max_ttft_ms or max_response_ms also require min_speedup
    in on-time requests/s in every pass. Rank passing trials by that rate.
    Read diagnosis.comparison for failed checks and pass numbers.
    Use selected only with status=confirmed. Score task accuracy separately.
    Save compact local JSON for report_results. A fresh optional evidence_dir retains
    private token IDs, plans and logs. Nothing is deployed.
    """
    try:
        limits = latency_limits(max_ttft_ms, max_response_ms)
        search = Search(
            tuple(ENGINES if engines is None else engines),
            concurrency,
            repeats,
            max_model_len,
            memory_fraction,
            min_speedup,
            timeout,
            kv_cache_mib,
            experiment,
            replay,
            seed,
            sglang_backend,
            sglang_memory_fraction,
            require_faster_ttft=require_faster_ttft,
            queue_policy=queue_policy,
            draft_head=draft_head,
        )
        path = Path(model).expanduser().resolve(strict=True)
        if not path.is_dir() or not (path / "config.json").is_file():
            return {"error": "Expected a trusted local model directory with config.json."}
        config = read_json(path / "config.json")
        text_config = config.get("text_config") or config
        data = read_workload(
            workload,
            max_model_len,
            concurrency,
            vocab_size=text_config.get("vocab_size"),
            by_category=by_category,
        )
        output = _target(save)
        folder = Path(evidence_dir).expanduser().absolute() if evidence_dir is not None else None
        if folder is not None:
            folder.mkdir(mode=0o700, parents=True)
        with (
            nullcontext(str(folder)) if folder is not None else TemporaryDirectory() as directory,
            process.gpu_lock(),
        ):
            result = Runner(path, data, search, Path(directory), progress, limits=limits).run()
        return _finish(result, output)
    except INPUT_ERRORS as exc:
        return {"error": f"Serving search failed. {exc}"}
