"""Replay a tokenized workload in an isolated vLLM or SGLang interpreter."""

from __future__ import annotations

import asyncio
import itertools
import json
import os
import sys
from collections.abc import Callable, Coroutine, Iterator
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Any

Record = dict[str, Any]
Query = Callable[[Record, str], Coroutine[Any, Any, Record]]


def _validate_stop(ids: list[int], reason: str, limit: int, eos: int) -> None:
    if not ids or len(ids) > limit or eos in ids[:-1]:
        msg = "Empty response, overlong response or tokens after EOS"
        raise ValueError(msg)
    if (reason == "stop" and ids[-1] == eos) or (reason == "length" and len(ids) == limit):
        return
    msg = "Unexpected finish reason or token count"
    raise ValueError(msg)


def _sample(q: Record, ids: list[int], start: float, first: float | None, end: float) -> Record:
    if first is None:
        msg = "No streamed tokens"
        raise ValueError(msg)
    return {
        "id": q["id"],
        "ids": ids,
        "first": (first - start) * 1000,
        "elapsed": (end - start) * 1000,
    }


def _vllm(model: str, eos: int, settings: Record) -> tuple[Any, Query]:
    from vllm import SamplingParams  # noqa: PLC0415
    from vllm.engine.arg_utils import AsyncEngineArgs  # noqa: PLC0415
    from vllm.v1.engine.async_llm import AsyncLLM  # noqa: PLC0415

    args = AsyncEngineArgs(
        model=model,
        tokenizer=model,
        dtype="bfloat16",
        skip_tokenizer_init=True,
        seed=42,
        generation_config="vllm",
        disable_log_stats=True,
        trust_remote_code=False,
        **settings,
    )
    runtime = AsyncLLM.from_engine_args(args)

    async def query(q: Record, rid: str) -> Record:
        start = perf_counter()
        params = SamplingParams(
            temperature=0,
            max_tokens=q["limit"],
            stop_token_ids=[eos],
            ignore_eos=False,
            detokenize=False,
            repetition_penalty=1.0,
        )
        first = final = None
        async for chunk in runtime.generate({"prompt_token_ids": q["prompt"]}, params, rid):
            if first is None and chunk.outputs and chunk.outputs[0].token_ids:
                first = perf_counter()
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
        return _sample(q, ids, start, first, end)

    return runtime, query


def _sglang(model: str, eos: int, settings: Record) -> tuple[Any, Query]:
    import sglang  # noqa: PLC0415

    runtime = sglang.Engine(
        model_path=model,
        dtype="bfloat16",
        skip_tokenizer_init=True,
        random_seed=42,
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
        first = None
        ids: list[int] = []
        info: Record = {}
        async for chunk in stream:
            tokens = chunk["output_ids"]
            if first is None and tokens:
                first = perf_counter()
            info = chunk["meta_info"]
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
        return _sample(q, ids, start, first, end)

    return runtime, query


async def _replay(plan: Record, data: Record, query: Query) -> list[Record]:
    warm, queries = data["warm"], data["queries"]
    concurrency = plan["concurrency"]
    serial = itertools.count()

    async def one(q: Record) -> Record:
        async with asyncio.timeout(plan["timeout_s"]):
            return await query(q, f"hk{next(serial)}")

    async def worker(pending: Iterator[Record], samples: list[Record]) -> None:
        for q in pending:
            response = await one(q)
            samples.append(response)

    for q in warm:
        await one(q)
    runs: list[Record] = []
    for repeat in range(plan["repeats"]):
        await asyncio.gather(*(one(warm[i % len(warm)]) for i in range(concurrency)))
        pending = iter(queries if repeat % 2 == 0 else queries[::-1])
        samples: list[Record] = []

        start = perf_counter()
        async with asyncio.TaskGroup() as group:
            for _ in range(concurrency):
                group.create_task(worker(pending, samples))
        runs.append({"wall": perf_counter() - start, "samples": samples})
    return runs


def _run(plan: Record) -> Record:
    data = json.loads(Path(plan["workload"]).read_bytes())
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
    runtime, query = factory(plan["model"], data["eos"], plan["settings"])
    try:
        import torch  # noqa: PLC0415

        replay = _replay(plan, data, query)
        runs = (
            runtime.loop.run_until_complete(replay) if engine == "sglang" else asyncio.run(replay)
        )
        return {
            "engine": engine,
            "version": version(engine),
            "torch": str(torch.__version__),
            "gpu": torch.cuda.get_device_name(0),
            "runs": runs,
        }
    finally:
        runtime.shutdown()


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = os.getenv("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    result = _run(json.loads(Path(sys.argv[1]).read_bytes()))
    Path(sys.argv[2]).write_text(json.dumps(result), encoding="utf-8")
