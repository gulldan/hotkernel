"""Exercise both serving protocols with local, token-only async streams."""

from __future__ import annotations

import asyncio
import json
import sys
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock

import pytest

from hotkernel.workers import serving

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Generator
    from pathlib import Path

    from hotkernel.workers.serving import Record

_PROMPT = {"id": "p", "prompt": [1, 2, 3], "limit": 6}


def test_reject_silently_disabled_fusion() -> None:
    flags = {"enable_qk_norm_rope_fusion": True}
    plan = {"engine": "vllm", "settings": {"compilation_config": {"pass_config": flags}}}
    config = SimpleNamespace(pass_config=SimpleNamespace(enable_qk_norm_rope_fusion=False))
    runtime = SimpleNamespace(
        vllm_config=SimpleNamespace(cache_config=SimpleNamespace(), compilation_config=config)
    )
    with pytest.raises(RuntimeError, match="fusion pass"):
        serving._runtime(plan, runtime)
    config.pass_config.enable_qk_norm_rope_fusion = True
    serving._runtime(plan, runtime)


def test_only_the_measured_pass_enters_nvtx(monkeypatch: pytest.MonkeyPatch) -> None:
    events = []

    @contextmanager
    def window() -> Generator[None]:
        events.append("begin")
        try:
            yield
        finally:
            events.append("end")

    async def query(q: Record, _rid: str) -> Record:
        events.append(q["id"])
        return q

    monkeypatch.setattr(serving, "_profile_range", window)
    plan = {"concurrency": 2, "repeats": 1, "timeout_s": 1, "nsight": True}
    data = {"warm": [{"id": "warm"}], "queries": [{"id": "a"}, {"id": "b"}]}
    asyncio.run(serving._replay(plan, data, query))
    assert events == ["warm"] * 3 + ["begin", "a", "b", "end"]
    events.clear()
    asyncio.run(serving._replay(plan | {"nsight": False}, data, query))
    assert events == ["warm"] * 3 + ["a", "b"]


def test_nsight_invokes_only_the_isolated_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "control profile.json"
    argv = ["serving.py", "plan.json", str(output)]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setenv("HOTKERNEL_NSYS", "/opt/nsys")
    monkeypatch.setenv("NSYS_NVTX_PROFILER_REGISTER_ONLY", "1")
    launch = Mock(side_effect=SystemExit)
    monkeypatch.setattr(serving.os, "execv", launch)
    with pytest.raises(SystemExit):
        serving._launch_nsight(output)
    exe, args = launch.call_args.args
    assert exe == "/opt/nsys"
    assert args[:2] == [exe, "profile"]
    assert "--capture-range=nvtx" in args
    assert "--nvtx-capture=hotkernel:serving" in args
    assert "--cuda-graph-trace=node" in args
    assert "--capture-range-end=stop" in args
    assert "--export=sqlite" in args
    assert args[-5:] == [sys.executable, *argv, "--under-nsys"]


def test_request_marks_follow_overlapping_streams(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    first_done = asyncio.Event()
    other_started = asyncio.Event()
    nvtx = SimpleNamespace(mark=events.append, range=lambda _: nullcontext())
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(nvtx=nvtx)))

    async def query(q: Record) -> Record:
        timings = serving._Stream()
        if q["id"] == "private-a":
            await other_started.wait()
            timings.mark(2)
            timings.mark(3)
            first_done.set()
        else:
            other_started.set()
            await first_done.wait()
            timings.mark(1)
        return {"id": q["id"]}

    items = [{"id": "private-a"}, {"id": "private-b"}]
    with serving._profile_range() as emit:
        run = asyncio.run(serving._timed_pass({"concurrency": 2}, items, query, emit))
    assert [sample["trace_index"] for sample in run["samples"]] == [0, 1]
    assert events == [
        f"hotkernel:request:{key}"
        for key in ("0:start", "1:start", "0:first", "0:end", "1:first", "1:end")
    ]
    assert serving._FIRST_TOKEN.get() is None


def test_lookahead_counts_only_proposals_made_in_timed_passes() -> None:
    workload = {"warm": [{"id": "w"}], "queries": [{"id": s} for s in "abc"]}
    plan = {
        "concurrency": 2,
        "repeats": 2,
        "timeout_s": 1,
        "settings": {"additional_config": {"hotkernel_lookahead": True}},
    }

    class Runtime:
        proposals = 0

        async def collective_rpc(self, method: str) -> tuple[list[int]]:
            assert method == "lookahead_counters"
            n = self.proposals
            return ([n, n, 2 * n, 3 * n, 2 * n, n, 0],)

    runtime = Runtime()

    async def query(item: Record, _rid: str) -> Record:
        runtime.proposals += 10 if item["id"] == "w" else 1
        return {"id": item["id"]}

    runs = asyncio.run(serving._replay(plan, workload, query, runtime))
    assert [r["lookahead_proposals"] for r in runs] == [3, 3]
    assert [r["draft_counts"] for r in runs] == [
        {"steps": 3, "sampled_rows": 6, "verified_slots": 9, "accepted": 6, "accepted_pairs": 3}
    ] * 2
    assert runtime.proposals == 56


@pytest.mark.parametrize("invalid", [[], [1] * 6, [1] * 8, [True] * 7, [1, 1, 1, 1, 1, 1, -1]])
def test_draft_snapshot_rejects_bad_counters(invalid: list[int]) -> None:
    runtime = SimpleNamespace(collective_rpc=AsyncMock(return_value=(invalid,)))
    with pytest.raises(ValueError, match="counters"):
        asyncio.run(serving._draft_snapshot(runtime))


@pytest.mark.parametrize("index", [0, 1, 2, 3, 4, 5, 6])
def test_draft_delta_rejects_resets_and_invalid_rows(index: int) -> None:
    after = [3] * 7
    after[index] = 4 if index == 6 else 1
    runtime = SimpleNamespace(collective_rpc=AsyncMock(return_value=(after,)))
    with pytest.raises(ValueError, match="counter reset"):
        asyncio.run(serving._draft_delta(runtime, dict.fromkeys(serving._COUNTERS, 3)))


def test_replay_refills_open_slots_and_reverses_order() -> None:
    workload = {"warm": [{"id": "w"}], "queries": [{"id": s} for s in "abc"]}
    plan = {"concurrency": 2, "repeats": 2, "timeout_s": 1}
    seen: list[str] = []
    serial: set[str] = set()
    started = asyncio.Event()

    async def query(item: Record, rid: str) -> Record:
        serial.add(rid)
        seen.append(item["id"])
        if item["id"] == "a":
            await started.wait()
        if item["id"] == "c":
            started.set()
        return {"id": item["id"]}

    runs = asyncio.run(serving._replay(plan, workload, query))
    assert "".join(seen) == "wwwabcwwcba"
    assert len(serial) == len(seen)
    assert [s["id"] for s in runs[0]["samples"]] == ["b", "c", "a"]
    assert [s["id"] for s in runs[1]["samples"]] == ["c", "b", "a"]
    assert all(r["wall"] > 0 for r in runs)
    assert [r["peak"] for r in runs] == [2, 1]


def test_timeout_closes_engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async def stall(_q: Record, _rid: str) -> Record:
        await asyncio.Event().wait()
        return {}

    runtime = Mock()
    mock = Mock(return_value=(runtime, stall))
    monkeypatch.setattr(serving, "_vllm", mock)
    monkeypatch.setitem(sys.modules, "torch", Mock())
    path = tmp_path / "workload.json"
    plan = {
        "workload": str(path),
        "engine": "vllm",
        "model": "/local",
        "settings": {},
        "concurrency": 1,
        "repeats": 2,
        "timeout_s": 0.001,
    }
    data = {"warm": [_PROMPT | {"id": "w"}], "queries": [_PROMPT], "eos": 7}
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="distinct"):
        serving._run(plan)
    mock.assert_not_called()
    data["warm"] = [{"id": "w", "prompt": [5]}]
    path.write_text(json.dumps(data))
    with pytest.raises(TimeoutError):
        serving._run(plan)
    runtime.shutdown.assert_called_once_with()


@pytest.mark.parametrize(
    ("ids", "reason"),
    [
        ([], "stop"),
        ([7, 1], "length"),
        ([3, 8, 7], "stop"),
        ([3], "stop"),
        ([3], "length"),
        ([3, 7], "abort"),
    ],
)
def test_incomplete_generation_rejected(ids: list[int], reason: str) -> None:
    with pytest.raises(ValueError, match=r"tokens|token count"):
        serving._validate_stop(ids, reason, 2, 7)


def test_tiered_priority_orders_by_cost_and_bounds_overtaking() -> None:
    options = {
        "scheduling_policy": "priority",
        "additional_config": {"hotkernel_queue_policy": "tiered"},
        "max_num_batched_tokens": 640,
        "max_num_seqs": 16,
    }
    rank = serving._request_priority(options)
    assert rank is not None
    assert "additional_config" not in options
    assert [rank([1] * n) for n in (160, 161, 640, 1280, 2048)] == [160, 1769, 1300, 670, 680]
    for budget, width in ((15, 3), (513, 16), (4096, 64)):
        options.update(
            additional_config={"hotkernel_queue_policy": "tiered"},
            max_num_batched_tokens=budget,
            max_num_seqs=width,
        )
        rank = serving._request_priority(options)
        assert rank is not None
        first = rank([1] * (budget // 4 + 1))
        for _ in range(12 * width - 1):
            rank([1])
        assert rank([1]) > first


@pytest.mark.parametrize(
    "changes",
    [
        {"scheduling_policy": "fcfs"},
        {"max_num_batched_tokens": 0},
        {"max_num_seqs": False},
        {"additional_config": {"hotkernel_queue_policy": "unknown"}},
    ],
)
def test_invalid_tiered_config_stops_before_launch(changes: Record) -> None:
    settings = {
        "scheduling_policy": "priority",
        "additional_config": {"hotkernel_queue_policy": "tiered"},
        "max_num_batched_tokens": 512,
        "max_num_seqs": 16,
    }
    with pytest.raises(ValueError, match=r"(?i)tiered"):
        serving._request_priority(settings | changes)


@pytest.mark.parametrize(
    ("policy", "expected"),
    [
        ({}, [{}, {}]),
        ({"scheduling_policy": "priority"}, [{"priority": 3}, {"priority": 3}]),
        (
            {
                "scheduling_policy": "priority",
                "max_num_batched_tokens": 8,
                "additional_config": {"hotkernel_queue_policy": "tiered", "keep": True},
            },
            [{"priority": 21}, {"priority": 22}],
        ),
    ],
)
def test_vllm_uses_stream_timing_and_verifies_prompt(
    monkeypatch: pytest.MonkeyPatch, policy: Record, expected: list[Record]
) -> None:
    priorities = iter(expected)
    args, runtime = Mock(), Mock()
    factory = Mock()
    factory.from_engine_args.return_value = runtime
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=dict))
    monkeypatch.setitem(sys.modules, "vllm.engine.arg_utils", SimpleNamespace(AsyncEngineArgs=args))
    monkeypatch.setitem(sys.modules, "vllm.v1.engine.async_llm", SimpleNamespace(AsyncLLM=factory))
    clock = iter([10.0, 10.5, 10.875, 11.0] * 2)
    monkeypatch.setattr(serving, "perf_counter", lambda: next(clock))
    final = SimpleNamespace(
        finished=True,
        prompt_token_ids=[1, 2, 3],
        request_id="hk1",
        outputs=[SimpleNamespace(token_ids=(9, 7), finish_reason="stop")],
    )

    async def generate(
        prompt: Record, params: Record, rid: str, **options: int
    ) -> AsyncIterator[SimpleNamespace]:
        assert rid == final.request_id
        assert prompt["prompt_token_ids"] == _PROMPT["prompt"]
        assert options == next(priorities)
        assert params["seed"] == 91
        assert params["stop_token_ids"] == [7]
        assert params["max_tokens"] == _PROMPT["limit"]
        assert not params["detokenize"]
        assert not params["ignore_eos"]
        yield SimpleNamespace(outputs=[])
        yield SimpleNamespace(outputs=[SimpleNamespace(token_ids=(9,))])
        yield final

    runtime.generate = generate
    spec = {"method": "ngram_gpu"}
    settings: Record = {"max_num_seqs": 16, "speculative_config": spec, **policy}
    _, query = serving._vllm("/local", 7, settings, 91)
    args.call_args.kwargs["speculative_config"]["target_model_config"] = object()
    assert spec == {"method": "ngram_gpu"}
    if "additional_config" in policy:
        assert args.call_args.kwargs["scheduling_policy"] == "priority"
        assert args.call_args.kwargs["additional_config"] == {"keep": True}
        assert settings["additional_config"]["hotkernel_queue_policy"] == "tiered"
    assert args.call_args.kwargs["seed"] == 91
    assert args.call_args.kwargs["max_num_seqs"] == 16
    assert not args.call_args.kwargs["trust_remote_code"]
    assert asyncio.run(query(_PROMPT, "hk1")) == {
        "id": "p",
        "ids": [9, 7],
        "elapsed": 1000,
        "cached_tokens": None,
        "gaps_ms": [375],
        "first": 500,
    }
    final.prompt_token_ids = [3, 2, 1]
    with pytest.raises(ValueError, match="mismatched vLLM"):
        asyncio.run(query(_PROMPT, "hk1"))


@pytest.mark.parametrize("last", [[7], [5, 7]])
def test_sglang_streams_both_protocols(monkeypatch: pytest.MonkeyPatch, last: list[int]) -> None:
    engine = Mock()
    monkeypatch.setitem(sys.modules, "sglang", SimpleNamespace(Engine=engine))
    info = {
        "id": "hk1",
        "prompt_tokens": 3,
        "completion_tokens": 2,
        "cached_tokens": 2,
        "finish_reason": {"type": "stop"},
    }

    async def chunks() -> AsyncIterator[Record]:
        yield {"output_ids": [5], "meta_info": {"completion_tokens": 1}}
        yield {"output_ids": last, "meta_info": info}

    async def generate(**kwargs: object) -> AsyncIterator[Record]:
        assert kwargs["rid"] == "hk1"
        assert kwargs["input_ids"] == [1, 2, 3]
        params = kwargs["sampling_params"]
        assert isinstance(params, dict)
        assert params["stop_token_ids"] == [7]
        assert params["no_stop_trim"]
        assert params["max_new_tokens"] == _PROMPT["limit"]
        return chunks()

    engine.return_value.async_generate = generate
    _, query = serving._sglang("/local", 7, {"max_running_requests": 24})
    assert engine.call_args.kwargs["max_running_requests"] == 24
    assert not engine.call_args.kwargs["trust_remote_code"]
    output = asyncio.run(query(_PROMPT, "hk1"))
    assert output["id"] == "p"
    assert output["ids"] == [5, 7]
    assert output["cached_tokens"] == 2
    assert len(output["gaps_ms"]) == 1
    info["id"] = "another request"
    with pytest.raises(ValueError, match="mismatched SGLang"):
        asyncio.run(query(_PROMPT, "hk1"))


@pytest.mark.parametrize("engine", ["vllm", "sglang"])
def test_fixed_schedule_clears_after_warmup_before_every_pass(engine: str) -> None:
    events: list[str] = []
    settings = (
        {"enable_prefix_caching": True} if engine == "vllm" else {"disable_radix_cache": False}
    )
    plan = {
        "concurrency": 2,
        "repeats": 2,
        "timeout_s": 5,
        "engine": engine,
        "settings": settings,
        "replay": "fixed",
    }
    data = {"warm": [{"id": "w"}], "queries": [{"id": c} for c in "abc"]}

    async def query(item: Record, _rid: str) -> Record:
        label = item["id"]
        events.append(label)
        if label == "a":
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            events.append("A")
        return item

    async def clear() -> bool:
        events.append("|")
        return True

    async def flush(*, timeout_s: int) -> SimpleNamespace:
        assert timeout_s == 5
        return SimpleNamespace(success=await clear())

    runtime = SimpleNamespace(
        reset_prefix_cache=clear, tokenizer_manager=SimpleNamespace(flush_cache=flush)
    )
    runs = asyncio.run(serving._replay(plan, data, query, runtime))
    assert "".join(events) == "www|abAcww|cbaA"
    assert [s["id"] for s in runs[0]["samples"]] == ["a", "b", "c"]


def test_cache_reset_failure_cannot_be_mistaken_for_clean_start() -> None:
    engine = Mock()
    engine.tokenizer_manager.flush_cache = AsyncMock(return_value=SimpleNamespace(success=False))
    engine.reset_prefix_cache = AsyncMock(return_value=None)
    for backend in ("sglang", "vllm"):
        with pytest.raises(RuntimeError, match="clean prefix"):
            asyncio.run(serving._clear(engine, backend, 3))
    engine.server_args.disable_radix_cache = True
    with pytest.raises(RuntimeError, match="policy"):
        serving._runtime({"engine": "sglang", "settings": {"disable_radix_cache": False}}, engine)


def test_partial_stream_has_no_token_percentile(monkeypatch: pytest.MonkeyPatch) -> None:
    stream = serving._Stream()
    clock = iter([1.0, 1.5])
    monkeypatch.setattr(serving, "perf_counter", lambda: next(clock))
    stream.mark(2)
    stream.mark(2)
    stream.mark(3)
    assert stream.result(_PROMPT, [4, 5, 7], 0.0, 2.0, 0)["gaps_ms"] is None
    with pytest.raises(ValueError, match="Missing streamed"):
        stream.result(_PROMPT, [5, 7], 0.0, 2.0, 0)


def test_workload_change_rejected_before_loading_model(tmp_path: Path) -> None:
    path = tmp_path / "changed.json"
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        serving._run({"workload": str(path), "workload_sha256": "0" * 64})


@pytest.mark.parametrize("launched", [0, 3])
def test_kernel_worker_reports_observed_shapes(
    launched: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = {"engine": "vllm", "settings": {"worker_cls": "hotkernel_dense.DenseWorker"}}
    stats = {"eligible_layers": 10, "launched_shapes": launched}
    runtime = Mock()
    runtime.collective_rpc = AsyncMock(return_value=[stats])
    monkeypatch.setattr(serving, "_replay", AsyncMock(return_value=[]))
    replay = serving._measure(plan, {}, AsyncMock(), runtime)
    if launched:
        _, metadata = asyncio.run(replay)
        assert metadata["projections"] == stats
    else:
        with pytest.raises(RuntimeError, match="No active projections"):
            asyncio.run(replay)
    runtime.collective_rpc.assert_awaited_once_with("projection_stats")
