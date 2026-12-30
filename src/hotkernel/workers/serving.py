"""Replay a tokenized workload in an isolated vLLM or SGLang interpreter."""

from __future__ import annotations

import asyncio
import hashlib
import itertools
import json
import os
import platform
import shutil
import sys
from collections.abc import Callable, Coroutine, Generator, Iterator
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Any, NoReturn

Record = dict[str, Any]
Query = Callable[[Record, str], Coroutine[Any, Any, Record]]
_RANGE = "hotkernel:serving"
_FIRST_TOKEN: ContextVar[Callable[[], None] | None] = ContextVar("first_token", default=None)
_QUEUE_POLICY = "hotkernel_queue_policy"


def _launch_nsight(output: Path) -> NoReturn:
    """Start inside the engine environment so the profiler follows its subprocesses."""
    exe = os.environ.get("HOTKERNEL_NSYS") or shutil.which("nsys")
    if exe is None:
        msg = "Nsight Systems executable not found"
        raise RuntimeError(msg)
    os.environ["NSYS_NVTX_PROFILER_REGISTER_ONLY"] = "0"
    os.execv(  # noqa: S606 -- fixed worker and profiler options
        exe,
        [
            exe,
            "profile",
            "--trace=cuda,nvtx",
            "--sample=none",
            "--cpuctxsw=none",
            "--cuda-graph-trace=node",
            "--capture-range=nvtx",
            f"--nvtx-capture={_RANGE}",
            "--capture-range-end=stop",
            "--kill=none",
            "--export=sqlite",
            "-o",
            str(output.with_suffix(".nsight") / "trace"),
            sys.executable,
            *sys.argv,
            "--under-nsys",
        ],
    )


@contextmanager
def _profile_range() -> Generator[Callable[[str], None]]:
    import torch  # noqa: PLC0415

    def mark(label: str) -> None:
        torch.cuda.nvtx.mark(label)

    with torch.cuda.nvtx.range(_RANGE):
        yield mark


def _validate_stop(ids: list[int], reason: str, limit: int, eos: int) -> None:
    if not ids or len(ids) > limit or eos in ids[:-1]:
        msg = "Empty response, overlong response or tokens after EOS"
        raise ValueError(msg)
    if (reason == "stop" and ids[-1] == eos) or (reason == "length" and len(ids) == limit):
        return
    msg = "Unexpected finish reason or token count"
    raise ValueError(msg)


@dataclass
class _Stream:
    """Collect arrival gaps only when the engine streams one token at a time."""

    first: float | None = None
    last: float | None = None
    count: int = 0
    gaps: list[float] = field(default_factory=list)

    def mark(self, length: int) -> None:
        if length <= self.count:
            return
        now = perf_counter()
        if self.last is None:
            self.first = now
            if notify := _FIRST_TOKEN.get():
                notify()
        else:
            self.gaps.append((now - self.last) * 1000)
        self.last = now
        self.count = length

    def result(
        self, q: Record, ids: list[int], start: float, end: float, cached: int | None
    ) -> Record:
        if self.first is None or self.count != len(ids):
            msg = "Missing streamed tokens"
            raise ValueError(msg)
        return {
            "id": q["id"],
            "ids": ids,
            "first": (self.first - start) * 1000,
            "elapsed": (end - start) * 1000,
            "cached_tokens": cached,
            "gaps_ms": self.gaps if len(self.gaps) == len(ids) - 1 else None,
        }


def _request_priority(options: Record) -> Callable[[list[int]], int] | None:
    """Consume the client-side queue rule before handing the copied options to vLLM."""
    priority = options.get("scheduling_policy") == "priority"
    extra = options.get("additional_config", {})
    if _QUEUE_POLICY not in extra:
        return len if priority else None
    if extra.pop(_QUEUE_POLICY) != "tiered" or not priority:
        msg = "The tiered queue requires the vLLM priority scheduler."
        raise ValueError(msg)
    if not extra:
        del options["additional_config"]
    budget = options.get("max_num_batched_tokens")
    width = options.get("max_num_seqs")
    if type(budget) is not int or budget < 1 or type(width) is not int or width < 1:
        msg = "Tiered priority requires a positive token budget and sequence count."
        raise ValueError(msg)
    quantum = (budget + 4 * width - 1) // (4 * width)
    arrivals = itertools.count()

    def tiered(prompt: list[int]) -> int:
        # Lower scores run first. The cost stays below three budgets, so the
        # increasing submission penalty bounds how many later requests can pass.
        length = len(prompt)
        cost = length if 4 * length <= budget else budget + max(0, 2 * budget - length)
        return next(arrivals) * quantum + cost

    return tiered


def _vllm(model: str, eos: int, settings: Record, seed: int = 42) -> tuple[Any, Query]:
    from vllm import SamplingParams  # noqa: PLC0415
    from vllm.engine.arg_utils import AsyncEngineArgs  # noqa: PLC0415
    from vllm.v1.engine.async_llm import AsyncLLM  # noqa: PLC0415

    options = deepcopy(settings)
    rank = _request_priority(options)
    args = AsyncEngineArgs(
        model=model,
        tokenizer=model,
        dtype="bfloat16",
        skip_tokenizer_init=True,
        seed=seed,
        generation_config="vllm",
        disable_log_stats=True,
        trust_remote_code=False,
        **options,
    )
    runtime = AsyncLLM.from_engine_args(args)

    async def query(q: Record, rid: str) -> Record:
        start = perf_counter()
        params = SamplingParams(
            temperature=0,
            seed=seed,
            max_tokens=q["limit"],
            stop_token_ids=[eos],
            ignore_eos=False,
            detokenize=False,
            repetition_penalty=1.0,
        )
        timings = _Stream()
        final = None
        priority = {"priority": rank(q["prompt"])} if rank is not None else {}
        async for chunk in runtime.generate(
            {"prompt_token_ids": q["prompt"]}, params, rid, **priority
        ):
            if chunk.outputs:
                timings.mark(len(chunk.outputs[0].token_ids))
            final = chunk
        end = perf_counter()
        if (
            final is None
            or not final.finished
            or final.request_id != rid
            or list(final.prompt_token_ids) != q["prompt"]
            or len(final.outputs) != 1
        ):
            msg = "Missing or mismatched vLLM response"
            raise ValueError(msg)
        item = final.outputs[0]
        ids = list(item.token_ids)
        _validate_stop(ids, item.finish_reason, q["limit"], eos)
        return timings.result(q, ids, start, end, getattr(final, "num_cached_tokens", None))

    return runtime, query


def _sglang(model: str, eos: int, settings: Record, seed: int = 42) -> tuple[Any, Query]:
    import sglang  # noqa: PLC0415

    runtime = sglang.Engine(
        model_path=model,
        dtype="bfloat16",
        skip_tokenizer_init=True,
        random_seed=seed,
        trust_remote_code=False,
        log_level="warning",
        **settings,
    )

    async def query(q: Record, rid: str) -> Record:
        start = perf_counter()
        stream = await runtime.async_generate(
            input_ids=q["prompt"],
            sampling_params={
                "temperature": 0,
                "max_new_tokens": q["limit"],
                "stop_token_ids": [eos],
                "ignore_eos": False,
                "repetition_penalty": 1.0,
                "no_stop_trim": True,
                "stream_interval": 1,
            },
            rid=rid,
            stream=True,
        )
        timings = _Stream()
        ids: list[int] = []
        info: Record = {}
        async for chunk in stream:
            tokens = chunk["output_ids"]
            info = chunk["meta_info"]
            timings.mark(info["completion_tokens"])
            # SGLang supports both cumulative chunks and incremental token deltas.
            if len(tokens) == info["completion_tokens"]:
                ids = list(tokens)
            else:
                ids.extend(tokens)
        end = perf_counter()
        if (
            info.get("id") != rid
            or info["prompt_tokens"] != len(q["prompt"])
            or info["completion_tokens"] != len(ids)
        ):
            msg = "Missing or mismatched SGLang response"
            raise ValueError(msg)
        _validate_stop(ids, info["finish_reason"]["type"], q["limit"], eos)
        return timings.result(q, ids, start, end, info.get("cached_tokens"))

    return runtime, query


async def _clear(runtime: Any, engine: str, flush_timeout: int) -> None:  # noqa: ANN401
    if engine == "vllm":
        cleared = await runtime.reset_prefix_cache()
    else:
        response = await runtime.tokenizer_manager.flush_cache(timeout_s=flush_timeout)
        cleared = getattr(response, "success", response)
    if cleared is not True:
        msg = "Cannot verify a clean prefix cache"
        raise RuntimeError(msg)


def _prefix(plan: Record) -> bool:
    settings = plan.get("settings", {})
    return bool(
        settings.get("enable_prefix_caching") or settings.get("disable_radix_cache") is False
    )


_COUNTERS = (
    "lookahead_proposals",
    "steps",
    "sampled_rows",
    "verified_slots",
    "accepted",
    "accepted_pairs",
    "invalid",
)


async def _draft_snapshot(runtime: Any) -> dict[str, int]:  # noqa: ANN401
    (snapshot,) = await runtime.collective_rpc("lookahead_counters")
    if (
        not isinstance(snapshot, list)
        or len(snapshot) != len(_COUNTERS)
        or any(type(n) is not int or n < 0 for n in snapshot)
    ):
        msg = "Invalid draft verification counters."
        raise ValueError(msg)
    return dict(zip(_COUNTERS, snapshot, strict=True))


async def _draft_delta(runtime: object, before: dict[str, int]) -> Record:
    after = await _draft_snapshot(runtime)
    counts = {k: n - before[k] for k, n in after.items()}
    if counts.pop("invalid") or min(counts.values()) < 0:
        msg = "Invalid draft rows or counter reset during a measured pass."
        raise ValueError(msg)
    proposals = counts.pop("lookahead_proposals")
    return {"lookahead_proposals": proposals, "draft_counts": counts}


async def _replay(
    plan: Record, data: Record, query: Query, runtime: object | None = None
) -> list[Record]:
    warm, queries = data["warm"], data["queries"]
    concurrency = plan["concurrency"]
    serial = itertools.count()
    lookahead = plan.get("settings", {}).get("additional_config", {}).get("hotkernel_lookahead")

    async def one(q: Record) -> Record:
        async with asyncio.timeout(plan["timeout_s"]):
            return await query(q, f"hk{next(serial)}")

    for q in warm:
        await one(q)
    runs: list[Record] = []
    for index, requests in _order(queries, plan):
        await asyncio.gather(*(one(warm[i % len(warm)]) for i in range(concurrency)))
        if _prefix(plan):
            await _clear(runtime, plan["engine"], plan["timeout_s"])
        before = await _draft_snapshot(runtime) if lookahead else None
        with _profile_range() if plan.get("nsight") else nullcontext() as emit:
            run = await _timed_pass(plan, requests, one, emit)
        if before is not None:
            run.update(await _draft_delta(runtime, before))
        if index is not None:
            run["batch"] = index
        runs.append(run)
    return runs


async def _timed_pass(
    plan: Record,
    requests: list[Record],
    one: Callable[[Record], Coroutine[Any, Any, Record]],
    emit: Callable[[str], None] | None = None,
) -> Record:
    active = peak = 0
    indices = itertools.count()

    async def timed(q: Record) -> Record:
        nonlocal active, peak
        active += 1
        peak = max(active, peak)
        try:
            if emit is None:
                return await one(q)
            # Async requests overlap on one thread. Point markers do not require LIFO nesting.
            index = next(indices)
            prefix = f"hotkernel:request:{index}:"
            token = _FIRST_TOKEN.set(lambda: emit(prefix + "first"))
            try:
                emit(prefix + "start")
                result = await one(q)
                emit(prefix + "end")
                return {**result, "trace_index": index}
            finally:
                _FIRST_TOKEN.reset(token)
        finally:
            active -= 1

    async def worker(pending: Iterator[Record], samples: list[Record]) -> None:
        for q in pending:
            response = await timed(q)
            samples.append(response)

    concurrency = plan["concurrency"]
    pending = iter(requests)
    samples: list[Record] = []

    start = perf_counter()
    if plan.get("replay") == "fixed":
        while wave := list(itertools.islice(pending, concurrency)):
            async with asyncio.TaskGroup() as group:
                tasks = [group.create_task(timed(q)) for q in wave]
            samples.extend(task.result() for task in tasks)
    else:
        async with asyncio.TaskGroup() as group:
            for _ in range(concurrency):
                group.create_task(worker(pending, samples))
    return {"wall": perf_counter() - start, "samples": samples, "peak": peak}


def _order(queries: list[Record], plan: Record) -> Iterator[tuple[int | None, list[Record]]]:
    batches = plan.get("batches")
    groups = [queries]
    if batches:
        by_id = {row["id"]: row for row in queries}
        groups = [[by_id[k] for k in ids] for ids in batches]
    for repeat in range(plan["repeats"]):
        order = range(len(groups))
        for index in order if repeat % 2 == 0 else reversed(order):
            group = groups[index]
            yield index if batches else None, group if repeat % 2 == 0 else group[::-1]


def _runtime(plan: Record, runtime: Any) -> Record:  # noqa: ANN401 -- engine-specific API
    if plan["engine"] == "vllm":
        config = runtime.vllm_config.cache_config
        requested = plan["settings"].get("compilation_config", {}).get("pass_config", {})
        if "enable_qk_norm_rope_fusion" in requested:
            effective = getattr(runtime.vllm_config.compilation_config, "pass_config", None)
            if (
                getattr(effective, "enable_qk_norm_rope_fusion", None)
                is not requested["enable_qk_norm_rope_fusion"]
            ):
                msg = "Engine did not activate the QK norm and RoPE fusion pass"
                raise RuntimeError(msg)
        block = getattr(config, "block_size", None)
        enabled = getattr(config, "enable_prefix_caching", None)
    else:
        config = runtime.server_args
        block = getattr(config, "page_size", None)
        disabled = getattr(config, "disable_radix_cache", None)
        enabled = None if disabled is None else not disabled
    if isinstance(enabled, bool) and enabled != _prefix(plan):
        msg = "Engine did not apply requested prefix cache policy"
        raise RuntimeError(msg)
    return {
        "attention_backend": getattr(config, "attention_backend", None),
        "block_size": block if type(block) is int and block > 0 else None,
        "cache_enabled": enabled if isinstance(enabled, bool) else None,
        "reset_per_pass": _prefix(plan),
        "python": platform.python_version(),
        "platform": platform.system(),
        "machine": platform.machine(),
    }


async def _measure(
    plan: Record,
    data: Record,
    query: Query,
    runtime: Any,  # noqa: ANN401
) -> tuple[list[Record], Record]:
    runs = await _replay(plan, data, query, runtime)
    metadata = _runtime(plan, runtime)
    if plan["settings"].get("worker_cls") in (
        "hotkernel_dense.DenseWorker",
        "hotkernel_dense.PrefillWorker",
        "hotkernel_dense.HeadWorker",
        "hotkernel_dense.DecodeWorker",
        "hotkernel_dense.NVFP4Worker",
    ):
        (stats,) = await runtime.collective_rpc("projection_stats")
        if not stats["launched_shapes"]:
            msg = "No active projections in this worker."
            raise RuntimeError(msg)
        metadata["projections"] = stats
        if plan["settings"].get("additional_config", {}).get("hotkernel_lookahead"):
            stats["lookahead_proposals"] = sum(r["lookahead_proposals"] for r in runs)
            metadata["draft_counts"] = {
                k: sum(r["draft_counts"][k] for r in runs) for k in runs[0]["draft_counts"]
            }
    if plan.get("adaptive"):
        import torch  # noqa: PLC0415

        props = torch.cuda.get_device_properties(0)
        metadata["device"] = {
            "sm": props.major * 10 + props.minor,
            "sms": props.multi_processor_count,
            "l2_bytes": props.L2_cache_size,
            "shared_bytes": props.shared_memory_per_block_optin,
            "cuda": bool(torch.version.cuda),
        }
        config = runtime.vllm_config.compilation_config
        fusion = getattr(getattr(config, "pass_config", None), "enable_qk_norm_rope_fusion", None)
        metadata["qk_rope_fusion"] = fusion if isinstance(fusion, bool) else None
        if "scheduling_policy" in plan["settings"]:
            metadata["scheduling_policy"] = runtime.vllm_config.scheduler_config.policy
            if policy := plan["settings"].get("additional_config", {}).get(_QUEUE_POLICY):
                metadata["queue_policy"] = policy
        if "speculative_config" in plan["settings"]:
            spec = runtime.vllm_config.speculative_config
            metadata["speculative_config"] = {
                key: getattr(spec, key, None) for key in plan["settings"]["speculative_config"]
            }
    return runs, metadata


def _run(plan: Record) -> Record:
    raw = Path(plan["workload"]).read_bytes()
    if "workload_sha256" in plan and hashlib.sha256(raw).hexdigest() != plan["workload_sha256"]:
        msg = "Workload changed after validation"
        raise ValueError(msg)
    data = json.loads(raw)
    prompts = [*data["warm"], *data["queries"]]
    if (
        not data["warm"]
        or not data["queries"]
        or len({r["id"] for r in prompts}) != len(prompts)
        or len({tuple(r["prompt"]) for r in prompts}) != len(prompts)
    ):
        msg = "Warmup and measured requests must have distinct IDs and tokenized prompts"
        raise ValueError(msg)
    engine = plan["engine"]
    factory = {"vllm": _vllm, "sglang": _sglang}[engine]
    runtime, query = factory(plan["model"], data["eos"], plan["settings"], plan.get("seed", 42))
    try:
        import torch  # noqa: PLC0415

        replay = _measure(plan, data, query, runtime)
        runs, metadata = (
            runtime.loop.run_until_complete(replay) if engine == "sglang" else asyncio.run(replay)
        )
        return {
            "engine": engine,
            "name": plan["name"],
            "protocol": {
                "workload_sha256": plan["workload_sha256"],
                "model": plan["model"],
                "concurrency": plan["concurrency"],
                "replay": plan["replay"],
                "seed": plan["seed"],
                "precision": "BF16",
                "order": "alternating",
            },
            "runtime": metadata,
            "version": version(engine),
            "torch": str(torch.__version__),
            "gpu": torch.cuda.get_device_name(0),
            "runs": runs,
        }
    finally:
        runtime.shutdown()


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = os.getenv("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    plan = json.loads(Path(sys.argv[1]).read_bytes())
    output = Path(sys.argv[2])
    if plan.get("nsight") and sys.argv[3:] != ["--under-nsys"]:
        _launch_nsight(output)
    result = _run(plan)
    if plan.get("nsight"):
        result["profiled"] = True
    output.write_text(json.dumps(result), encoding="utf-8")
