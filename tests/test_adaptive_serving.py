"""Exercise architecture discovery, adaptive branching and independent verification."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest
from jsonschema import Draft202012Validator

from hotkernel.explain import explain_result
from hotkernel.mcp_catalog import CATALOG, output_schema
from hotkernel.report.serving import validate_serving
from hotkernel.serving.architecture import (
    adaptive_trials,
    check_device,
    check_projection,
    decode_trials,
    fallback_decode,
    nvfp4_trials,
    refine_budget,
    refine_packing,
    refine_suffix,
    tiered_queue,
)
from hotkernel.serving.plan import (
    DECODE_WORKER,
    DENSE_WORKER,
    HEAD_WORKER,
    HEAD_WORKERS,
    NVFP4_WORKER,
    PREFILL_WORKER,
    Search,
    read_workload,
)
from hotkernel.serving.runner import Runner, _failure
from hotkernel.serving.summary import describe_serving

if TYPE_CHECKING:
    from pathlib import Path

    from hotkernel.serving.plan import Trial

Record = dict[str, Any]
_WORK = read_workload(
    json.dumps(
        {"eos": 7, "queries": [{"id": "q", "prompt": list(range(100)), "limit": 4}]}
    ).encode(),
    4096,
    1,
    offline=True,
)
_SEARCH = Search(("vllm",), 1, 2, 4096, 0.5, 1.03, 120, experiment="adaptive", replay="invariant")
(_CONTROL,) = _SEARCH.trials(_WORK)
_DEVICE = {"cuda": True, "sm": 121, "sms": 48, "shared_bytes": 101376, "l2_bytes": 25165824}
_PACKING = {"additional_config": {"hotkernel_pack_bf16": True}}
_PACKED_COUNTS = {"packed_layers": 3, "packed_shapes": 2, "packed_bytes": 6400}


def _baseline() -> Record:
    return {
        "runtime": {"device": _DEVICE.copy(), "qk_rope_fusion": False},
        "metrics": {"first_share": 0.1, "intervals": 1},
        "quality": {"repeatable": 1},
    }


@pytest.mark.parametrize(
    ("device", "expected"),
    [
        ({"cuda": False}, []),
        ({"shared_bytes": 64000}, []),
        ({"sm": 75}, []),
        ({"sm": 80}, [DENSE_WORKER, DENSE_WORKER, PREFILL_WORKER]),
        ({"sm": 89}, [DENSE_WORKER, DENSE_WORKER, HEAD_WORKER, PREFILL_WORKER]),
    ],
)
def test_select_compatible_workers(device: Record, expected: list[str]) -> None:
    baseline = _baseline()
    baseline["runtime"]["device"].update(device)
    trials = adaptive_trials(_CONTROL, _WORK, baseline)
    assert [t.settings["worker_cls"] for t in trials if "worker_cls" in t.settings] == expected
    baseline["quality"]["repeatable"] = 0
    assert not adaptive_trials(_CONTROL, _WORK, baseline)


@pytest.mark.parametrize(
    ("default", "flags"), [(True, [False]), (False, [True]), (None, [False, True])]
)
def test_isolate_fusion_and_refine_prompt_budget(
    *, default: bool | None, flags: list[bool]
) -> None:
    baseline = _baseline()
    baseline["runtime"]["qk_rope_fusion"] = default
    baseline["metrics"]["first_share"] = 0.8
    trials = adaptive_trials(_CONTROL, _WORK, baseline)
    assert [t.settings["worker_cls"] for t in trials[-2:]] == [PREFILL_WORKER, HEAD_WORKER]
    assert [
        config["pass_config"]["enable_qk_norm_rope_fusion"]
        for t in trials
        if "pass_config" in (config := t.settings["compilation_config"])
    ] == flags
    original = trials[-2].settings
    row = dict(baseline, settings=original, status="confirmed", name="Grouped", speedup=1.2)
    probe = refine_budget([row])
    assert probe is not None
    assert probe.settings["max_num_batched_tokens"] == 2 * original["max_num_batched_tokens"]
    assert probe.settings["worker_cls"] == PREFILL_WORKER
    assert refine_budget([row, {"status": "failed", "settings": probe.settings}]) is None
    baseline["metrics"]["intervals"] = 0
    assert all(
        t.settings.get("worker_cls") != HEAD_WORKER
        for t in adaptive_trials(_CONTROL, _WORK, baseline)
    )


def test_budget_probe_breaks_queue_ties_only_with_consistent_ttft_evidence() -> None:
    _, native, priority, *_ = decode_trials(_CONTROL, _WORK, _baseline())

    def row(trial: Trial, rps: float, ttft: float) -> Record:
        measures = {"first_share": 0.1, "requests_per_second": rps, "ttft_p95_ms": ttft}
        return {
            "engine": trial.engine,
            "name": trial.name,
            "settings": trial.settings,
            "status": "confirmed",
            "speedup": rps / 10,
            "metrics": measures,
            "rounds": [measures.copy(), measures.copy()],
        }

    leader = row(native, 20, 60)
    peer = row(priority, 19.9, 40)
    original = refine_budget([leader, peer])
    assert original is not None
    assert "scheduling_policy" not in original.settings
    probe = refine_budget([leader, peer], ttft_margin=1.03)
    assert probe is not None
    assert probe.settings["scheduling_policy"] == "priority"
    assert refine_budget([leader, peer], ttft_margin=1.001) == original
    for changes in (
        {"status": "rejected"},
        {"settings": priority.settings | {"worker_cls": HEAD_WORKER}},
        {"rounds": []},
        {"rounds": peer["rounds"][:1]},
        {"metrics": peer["metrics"] | {"ttft_p95_ms": 60}},
        {"rounds": [peer["metrics"], peer["metrics"] | {"ttft_p95_ms": 61}]},
        {"rounds": [peer["metrics"], peer["metrics"] | {"requests_per_second": 19.7}]},
    ):
        assert refine_budget([leader, peer | changes], ttft_margin=1.5) == original
    leader["rounds"][0]["goodput_rps"] = 16
    peer["rounds"][0]["goodput_rps"] = 15
    assert refine_budget([leader, peer], ttft_margin=1.03) == original


def test_drafts_are_request_local_and_only_used_for_generation() -> None:
    base = _baseline()
    trials = decode_trials(_CONTROL, _WORK, base)
    drafts = {
        spec["method"]: spec for t in trials if (spec := t.settings.get("speculative_config"))
    }
    assert set(drafts) == {"ngram_gpu", "suffix"}
    assert drafts["suffix"]["suffix_decoding_max_cached_requests"] == 0
    assert drafts["suffix"]["suffix_decoding_corpus_tokens"] == 0
    assert not any(t.settings["enable_prefix_caching"] for t in trials)
    for trial in trials:
        settings = trial.settings
        assert settings["max_num_batched_tokens"] == 512
        assert max(settings["compilation_config"]["prefill_cudagraph_capture_token_sizes"]) == 512
        if settings.get("scheduling_policy") or settings.get("speculative_config"):
            with pytest.raises(ValueError, match="Engine changed"):
                check_device(settings, base["runtime"], _DEVICE)
    assert [t.settings["worker_cls"] for t in trials if "worker_cls" in t.settings] == [
        DECODE_WORKER,
        DECODE_WORKER,
        HEAD_WORKER,
    ]
    base["runtime"]["device"]["sm"] = 80
    base["metrics"]["intervals"] = 0
    assert len(decode_trials(_CONTROL, _WORK, base)) == 1
    base["quality"]["repeatable"] = 0
    assert not decode_trials(_CONTROL, _WORK, base)


@pytest.mark.parametrize(
    ("device", "expected"),
    [
        ({"sm": 80}, [DENSE_WORKER]),
        ({"sm": 86}, [DENSE_WORKER]),
        ({"sm": 75}, []),
        ({"sm": 86, "shared_bytes": 64000}, []),
        ({"cuda": False}, []),
    ],
)
def test_decode_bf16_only_when_projections_are_supported(
    device: Record, expected: list[str]
) -> None:
    base = _baseline()
    base["runtime"]["device"].update(device)
    trials = decode_trials(_CONTROL, _WORK, base)
    projections = [t.settings for t in trials if "worker_cls" in t.settings]
    assert [s["worker_cls"] for s in projections] == expected
    if expected:
        assert projections == [trials[0].settings | {"worker_cls": DENSE_WORKER}]


def test_exact_but_slow_head_prevents_an_extra_decode_trial() -> None:
    attempts: list[Record] = [
        {"settings": t.settings, "status": "failed"}
        for t in decode_trials(_CONTROL, _WORK, _baseline())
        if t.settings.get("worker_cls") in HEAD_WORKERS
    ]
    candidate = fallback_decode(attempts)
    assert candidate is not None
    assert candidate.settings == attempts[-1]["settings"] | {"worker_cls": DENSE_WORKER}
    assert fallback_decode([*attempts, {"settings": candidate.settings}]) is None
    attempts[0].update(status="rejected", quality={"matches": 2, "total": 2})
    assert fallback_decode(attempts) is None


def test_nvfp4_comparison_is_hardware_qualified() -> None:
    base = _baseline()
    left, right = nvfp4_trials(_CONTROL, _WORK, base)
    assert left.settings["worker_cls"] == DECODE_WORKER
    assert right.settings == left.settings | {"worker_cls": NVFP4_WORKER}
    runtime = base["runtime"]
    runtime["scheduling_policy"] = "priority"
    for sm in (89, 90, 100):
        runtime["device"]["sm"] = sm
        assert not nvfp4_trials(_CONTROL, _WORK, base)
        with pytest.raises(ValueError, match="incompatible"):
            check_device(right.settings, runtime, None)
    runtime["device"]["sm"] = 120
    assert len(nvfp4_trials(_CONTROL, _WORK, base)) == 2
    stats = {"eligible_layers": 2, "launched_shapes": 1, "head_shapes": 1, "shortlist": 32}
    runtime["projections"] = stats
    for value in (None, 0, True, 2):
        stats["nvfp4_shapes"] = value
        with pytest.raises(ValueError, match="NVFP4"):
            check_projection(right.settings, runtime)
    stats["nvfp4_shapes"] = 1
    check_projection(right.settings, runtime)
    with pytest.raises(ValueError, match="projection counts"):
        check_projection(left.settings, runtime)


def test_refuse_missing_shortlist() -> None:
    stats = {"eligible_layers": 2, "launched_shapes": 1, "head_shapes": 0, "shortlist": 32}
    with pytest.raises(ValueError, match="No active FP8"):
        check_projection({"worker_cls": HEAD_WORKER}, {"projections": stats})
    with pytest.raises(ValueError, match="invalid CUDA"):
        check_projection({"worker_cls": DENSE_WORKER}, {"projections": stats})
    with pytest.raises(ValueError, match="Unrecognized"):
        check_projection({}, {"projections": stats})


@pytest.mark.parametrize(
    "worker", [DENSE_WORKER, PREFILL_WORKER, HEAD_WORKER, NVFP4_WORKER, DECODE_WORKER]
)
def test_packing_preserves_the_best_confirmed_worker_and_scheduler(worker: str) -> None:
    settings = _CONTROL.settings | {"worker_cls": worker, "scheduling_policy": "priority"}
    best = dict(_baseline(), status="confirmed", name="Winner", speedup=1.2, settings=settings)
    rejected = dict(best, status="rejected", speedup=2.0)
    assert refine_packing([rejected]) is None
    trial = refine_packing([rejected, best])
    assert trial is not None
    assert trial.settings == settings | _PACKING
    assert "additional_config" not in settings
    for blocked in (
        _CONTROL.settings,
        settings | {"worker_cls": "external"},
        settings | {"additional_config": {}},
        settings | {"additional_config": {"custom": True}},
    ):
        faster = dict(best, settings=blocked, speedup=1.3)
        assert refine_packing([faster]) is None
        assert refine_packing([best, faster]) == trial
    assert refine_packing([best, dict(best, settings=trial.settings)]) is None
    for intervals in (0, -1):
        assert refine_packing([dict(best, metrics={"intervals": intervals})]) is None


def test_packing_ranks_compatible_workers_by_on_time_throughput() -> None:
    dense = _CONTROL.settings | {"worker_cls": DENSE_WORKER}
    head = _CONTROL.settings | {"worker_cls": HEAD_WORKER}
    trials = [
        {
            "name": name,
            "status": "confirmed",
            "settings": settings,
            "speedup": speedup,
            "metrics": {"intervals": 10, "goodput_rps": on_time},
        }
        for name, settings, speedup, on_time in (
            ("Scheduler", _CONTROL.settings, 1.5, 15),
            ("Head", head, 1.4, 10),
            ("Dense", dense, 1.3, 12),
        )
    ]
    trial = refine_packing(trials)
    assert trial is not None
    assert trial.settings == dense | _PACKING


def _suffix_inputs(clients: int, worker: str = NVFP4_WORKER) -> list[Record]:
    control = replace(_CONTROL, settings=_CONTROL.settings | {"max_num_seqs": clients})
    suffix = decode_trials(control, _WORK, _baseline())[-1]
    settings = dict(suffix.settings)
    spec = settings.pop("speculative_config")
    runtime = {"cache_enabled": False}
    probe = {
        "settings": suffix.settings,
        "runtime": runtime | {"speculative_config": spec},
        "status": "rejected",
        "quality": {"matches": 2, "total": 2, "repeatable": 1, "prompts": 1},
    }
    best = {
        "settings": settings | {"worker_cls": worker} | _PACKING,
        "runtime": runtime | {"projections": _PACKED_COUNTS},
        "status": "confirmed",
        "name": "Packed",
        "speedup": 1.4,
        "metrics": {"output_p50": 4},
    }
    return [probe, best]


@pytest.mark.parametrize("worker", [DENSE_WORKER, DECODE_WORKER, NVFP4_WORKER])
@pytest.mark.parametrize(
    ("clients", "budget", "median", "depths"),
    [
        (16, 512, 4, [1, 2]),
        (16, 47, 4, [1]),
        (16, 31, 4, []),
        (16, 512, 2, [1]),
        (16, 512, 1, []),
        (21, 512, 4, [1, 2]),
        (22, 512, 4, [1]),
        (32, 512, 4, [1]),
        (33, 512, 4, []),
    ],
)
def test_suffix_drafts_fit_the_actual_batch_and_generation_length(
    worker: str, clients: int, budget: int, median: int, depths: list[int]
) -> None:
    probe, best = _suffix_inputs(clients, worker)
    best["settings"]["max_num_batched_tokens"] = budget
    best["metrics"]["output_p50"] = median
    expected = best["settings"].copy()
    standalone = probe["settings"]["speculative_config"].copy()
    trials = refine_suffix([probe, best], clients)
    assert [t.settings for t in trials] == [
        expected | {"speculative_config": standalone | {"num_speculative_tokens": depth}}
        for depth in depths
    ]
    assert best["settings"] == expected
    assert probe["settings"]["speculative_config"] == standalone


def test_packed_drafts_require_both_exact_suffix_and_a_packed_leader() -> None:
    probe, best = _suffix_inputs(16)
    assert not refine_suffix([best], 16)
    assert not refine_suffix([probe, best], 15)
    assert not refine_suffix([probe, dict(best, status="rejected")], 16)
    assert not refine_suffix([probe, best, dict(best, speedup=2, settings=_CONTROL.settings)], 16)
    for worker in (PREFILL_WORKER, HEAD_WORKER):
        assert not refine_suffix(_suffix_inputs(16, worker), 16)
    for override in (
        {"additional_config": {}},
        {"speculative_config": probe["settings"]["speculative_config"]},
        {"enable_prefix_caching": True},
    ):
        assert not refine_suffix([probe, dict(best, settings=best["settings"] | override)], 16)
    for invalid in (
        {"status": "failed", "settings": probe["settings"]},
        dict(probe, quality=probe["quality"] | {"matches": 1}),
        dict(probe, quality=probe["quality"] | {"repeatable": 0}),
        dict(probe, runtime=probe["runtime"] | {"cache_enabled": True}),
        dict(probe, runtime=probe["runtime"] | {"speculative_config": {}}),
    ):
        assert not refine_suffix([invalid, best], 16)
    probe["settings"]["speculative_config"]["suffix_decoding_corpus_tokens"] = 1
    assert not refine_suffix([probe, best], 16)


def test_require_consistent_packing_counters_only_when_enabled() -> None:
    settings = {"worker_cls": DENSE_WORKER}
    plain = {"eligible_layers": 4, "launched_shapes": 2}
    packed = plain | _PACKED_COUNTS
    check_projection(settings | _PACKING, {"projections": packed})
    check_projection(settings, {"projections": plain})
    with pytest.raises(ValueError, match="packed BF16"):
        check_projection(_PACKING, {})
    for key, value in _PACKED_COUNTS.items():
        with pytest.raises(ValueError, match="packed BF16"):
            check_projection(settings, {"projections": plain | {key: value}})
        incomplete = {k: v for k, v in packed.items() if k != key}
        with pytest.raises(ValueError, match="packed BF16"):
            check_projection(settings | _PACKING, {"projections": incomplete})
    for invalid in (
        {"packed_layers": 0},
        {"packed_layers": 3.0},
        {"packed_layers": 5, "packed_bytes": 8000},
        {"packed_layers": 1},
        {"packed_shapes": 0},
        {"packed_shapes": True},
        {"packed_shapes": 3},
        {"packed_bytes": 4700},
        {"packed_bytes": 4800},
        {"packed_bytes": 6500},
        {"packed_bytes": 6400.0},
    ):
        with pytest.raises(ValueError, match="packed BF16"):
            check_projection(settings | _PACKING, {"projections": packed | invalid})


def test_shared_bf16_tables_account_for_allocated_bytes() -> None:
    settings = {"worker_cls": DENSE_WORKER} | _PACKING
    counts = {
        "eligible_layers": 4,
        "launched_shapes": 2,
        "packed_layers": 3,
        "packed_shapes": 2,
        "packed_pair_tiles": 1,
        "packed_quad_tiles": 2,
        "packed_bytes": 64 * (98 + 2 * 97) + 1600,
    }
    check_projection(settings, {"projections": counts})
    for changes in (
        {"packed_bytes": counts["packed_bytes"] - 1},
        {"packed_pair_tiles": True},
        {"packed_quad_tiles": -1},
        {"packed_pair_tiles": 2},
        {"packed_quad_tiles": 0},
    ):
        with pytest.raises(ValueError, match="packed BF16"):
            check_projection(settings, {"projections": counts | changes})


def test_refuse_inconsistent_device_and_fusion() -> None:
    runtime = _baseline()["runtime"]
    assert check_device(_CONTROL.settings, runtime, None) == _DEVICE
    with pytest.raises(ValueError, match="changed"):
        check_device(_CONTROL.settings, runtime, _DEVICE | {"sm": 90})
    with pytest.raises(ValueError, match="Missing"):
        check_device(_CONTROL.settings, {"device": _DEVICE | {"sms": True}}, None)
    trial = adaptive_trials(_CONTROL, _WORK, _baseline())[2]
    with pytest.raises(ValueError, match="fusion"):
        check_device(trial.settings, runtime, _DEVICE)


def _capture(trial: Trial, *, corrupt: bool) -> Record:
    worker = trial.settings.get("worker_cls")
    flags = trial.settings["compilation_config"].get("pass_config", {})
    runtime = {"device": _DEVICE, "qk_rope_fusion": flags.get("enable_qk_norm_rope_fusion", False)}
    if worker:
        counts = {"eligible_layers": 4, "launched_shapes": 2}
        if worker == PREFILL_WORKER:
            counts.update(prefill_shapes=1)
        if worker in HEAD_WORKERS:
            counts.update(head_shapes=1, shortlist=32)
        if worker == NVFP4_WORKER:
            counts.update(nvfp4_shapes=1)
        if trial.settings.get("additional_config", {}).get("hotkernel_pack_bf16"):
            counts.update(_PACKED_COUNTS)
        runtime["projections"] = counts
    wall = {HEAD_WORKER: 0.2, PREFILL_WORKER: 0.4, DECODE_WORKER: 0.3, DENSE_WORKER: 0.5}.get(
        worker, 0.6
    )
    sample = {"id": "q", "first": 20, "elapsed": 100, "ids": [8 if corrupt else 9, 7]}
    run = {"peak": 1, "wall": wall, "samples": [sample]}
    return {
        "runs": [run, run],
        "runtime": runtime,
        "version": "test",
        "torch": "test",
        "gpu": "Test GPU",
    }


@pytest.mark.parametrize("sm", [80, 89, 90, 100, 120, 121])
def test_full_vocab_verifies_packed_drafts_without_a_shortlist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sm: int
) -> None:
    search = replace(_SEARCH, experiment="full_vocab", require_faster_ttft=True)
    runner = Runner(tmp_path, _WORK, search, tmp_path)

    def capture(trial: Trial, index: int) -> Record:
        assert index >= 0
        settings = trial.settings
        assert settings.get("worker_cls") in (None, DENSE_WORKER)
        data = _capture(trial, corrupt=False)
        data["runtime"]["device"] = _DEVICE | {"sm": sm}
        data["runtime"]["cache_enabled"] = False
        for key in ("scheduling_policy", "speculative_config"):
            if key in settings:
                data["runtime"][key] = settings[key]
        run = data["runs"][0]
        sample = run["samples"][0]
        sample["ids"] = [9, 10, 11, 7]
        if settings.get("worker_cls"):
            sample["first"] = 10 if "scheduling_policy" in settings else 15
            if "additional_config" in settings:
                depth = settings.get("speculative_config", {}).get("num_speculative_tokens", 0)
                run["wall"] = (0.4, 0.35, 0.3)[depth]
        return data

    monkeypatch.setattr(runner, "capture", capture)
    data = describe_serving(runner.run())
    validate_serving(data)
    Draft202012Validator(output_schema(CATALOG["optimize_serving"])).validate(data)
    assert all(path["head"] == "bf16" for path in data["architecture"]["trials"])
    assert "Full vocabulary" in data["summary"]
    winner = next(t for t in data["trials"] if t["name"] == data["selected"])
    assert winner["settings"]["speculative_config"]["num_speculative_tokens"] == 2
    assert winner["verification"]["quality"]["matches"] == 2
    winner["settings"]["worker_cls"] = DECODE_WORKER
    with pytest.raises(ValueError, match="inconsistent"):
        validate_serving(data)


def test_decode_search_checks_priority_and_time_to_first_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    search = replace(_SEARCH, experiment="decode", require_faster_ttft=True)
    runner = Runner(tmp_path, _WORK, search, tmp_path)

    def capture(trial: Trial, index: int) -> Record:
        assert index >= 0
        row = _capture(trial, corrupt="speculative_config" in trial.settings)
        for key in ("scheduling_policy", "speculative_config"):
            if key in trial.settings:
                row["runtime"][key] = trial.settings[key]
        if (
            trial.settings.get("worker_cls") == DECODE_WORKER
            and "scheduling_policy" in trial.settings
        ):
            row["runs"][0]["samples"][0]["first"] = 10
        return row

    monkeypatch.setattr(runner, "capture", capture)
    data = runner.run()
    validate_serving(data)
    assert data["selected"] == "Priority + native prefill"
    assert not any(t["settings"].get("worker_cls") == DENSE_WORKER for t in data["trials"])
    assert any(row["settings"].get("worker_cls") == NVFP4_WORKER for row in data["trials"])
    schema = Draft202012Validator(output_schema(CATALOG["optimize_serving"]))
    schema.validate(describe_serving(data))
    winner = next(t for t in data["trials"] if t["name"] == data["selected"])
    assert winner["verification"]["metrics"]["ttft_p95_ms"] == 10
    assert all(
        t["status"] == "rejected" for t in data["trials"] if "speculative_config" in t["settings"]
    )
    winner["runtime"]["scheduling_policy"] = "fcfs"
    with pytest.raises(ValueError, match="inconsistent"):
        validate_serving(data)


@pytest.mark.parametrize(("sm", "head"), [(80, "absent"), (89, "incompatible"), (121, "drift")])
def test_decode_packs_a_passing_bf16_projection_behind_a_faster_scheduler(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sm: int, head: str
) -> None:
    runner = Runner(tmp_path, _WORK, replace(_SEARCH, experiment="decode"), tmp_path)

    def capture(trial: Trial, index: int) -> Record:
        assert index >= 0
        settings = trial.settings
        worker = settings.get("worker_cls")
        if worker in HEAD_WORKERS and head == "incompatible":
            msg = "Model lacks a compatible BF16 output head"
            raise ValueError(msg)
        row = _capture(trial, corrupt=worker in HEAD_WORKERS and head == "drift")
        row["runtime"]["device"] = _DEVICE | {"sm": sm}
        for key in ("scheduling_policy", "speculative_config"):
            if key in settings:
                row["runtime"][key] = settings[key]
        if "additional_config" in settings:
            row["runs"][0]["wall"] = 0.25
        elif (
            not worker and "scheduling_policy" in settings and "speculative_config" not in settings
        ):
            row["runs"][0]["wall"] = 0.3
        return row

    monkeypatch.setattr(runner, "capture", capture)
    data = runner.run()
    validate_serving(data)
    trials = data["trials"]
    scheduler = trials[1]
    projections = [t for t in trials if t["settings"].get("worker_cls") == DENSE_WORKER]
    plain, packed = projections
    assert plain["status"] == scheduler["status"] == packed["status"] == "confirmed"
    assert plain["speedup"] < scheduler["speedup"] < packed["speedup"]
    assert packed["settings"] == plain["settings"] | _PACKING
    assert packed["name"] == data["selected"]
    assert packed["verification"]["quality"]["matches"] == 2
    assert data["architecture"]["trials"][-1]["head"] == "bf16"
    assert "shortlist" not in packed["runtime"]["projections"]
    heads = [t["status"] for t in trials if t["settings"].get("worker_cls") in HEAD_WORKERS]
    assert heads == {"absent": [], "incompatible": ["failed"] * 3, "drift": ["rejected"] * 3}[head]


@pytest.mark.parametrize("drift", [False, True])
def test_nvfp4_rejects_a_changed_token_even_on_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, drift: bool
) -> None:
    search = replace(_SEARCH, experiment="nvfp4", require_faster_ttft=True)
    runner = Runner(tmp_path, _WORK, search, tmp_path)

    def capture(trial: Trial, index: int) -> Record:
        worker = trial.settings.get("worker_cls")
        corrupt = drift and worker == NVFP4_WORKER and index > 2
        row = _capture(trial, corrupt=corrupt)
        if worker:
            row["runtime"]["scheduling_policy"] = "priority"
            row["runs"][0]["samples"][0]["first"] = 10
        if worker == NVFP4_WORKER:
            row["runs"][0]["wall"] = 0.2
        return row

    monkeypatch.setattr(runner, "capture", capture)
    data = runner.run()
    validate_serving(data)
    described = describe_serving(data)
    Draft202012Validator(output_schema(CATALOG["optimize_serving"])).validate(described)
    assert data["selected"] == ("FP8 ranking" if drift else "NVFP4 ranking")
    assert data["architecture"]["trials"][2]["head"] == "nvfp4_shortlist_bf16_rescore"
    assert data["trials"][2]["verification"]["quality"]["matches"] == (0 if drift else 2)
    assert "NVFP4" in described["summary"]


@pytest.mark.parametrize(
    ("experiment", "worker"), [("adaptive", HEAD_WORKER), ("decode", NVFP4_WORKER)]
)
@pytest.mark.parametrize("drift", [False, True])
def test_packing_finalist_requires_every_token_after_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, experiment: str, worker: str, *, drift: bool
) -> None:
    runner = Runner(tmp_path, _WORK, replace(_SEARCH, experiment=experiment), tmp_path)
    launches = 0

    def capture(trial: Trial, index: int) -> Record:
        nonlocal launches
        row = _capture(trial, corrupt=False)
        settings = trial.settings
        for key in ("scheduling_policy", "speculative_config"):
            if key in settings:
                row["runtime"][key] = settings[key]
        run = row["runs"][0]
        if settings.get("worker_cls") == DECODE_WORKER:
            run["wall"] = 0.18
        if settings.get("worker_cls") == NVFP4_WORKER:
            run["wall"] = 0.16
        # Only the packed trial beats the faster baseline recheck.
        if index and settings == _CONTROL.settings:
            run["wall"] = 0.15
        if "additional_config" in settings:
            launches += 1
            run["wall"] = 0.125
            if drift and launches == 2:
                row["runs"][1] = run | {"samples": [run["samples"][0] | {"ids": [8, 7]}]}
        return row

    monkeypatch.setattr(runner, "capture", capture)
    data = describe_serving(runner.run())
    validate_serving(data)
    packed = data["trials"][-1]
    assert launches == 2
    assert packed["settings"]["worker_cls"] == worker
    assert packed["quality"]["matches"] == 2
    assert packed["verification"]["quality"]["matches"] == (1 if drift else 2)
    assert packed["status"] == ("rejected" if drift else "confirmed")
    assert data["selected"] == (None if drift else packed["name"])
    assert data["status"] == ("keep_baseline" if drift else "confirmed")
    if drift:
        assert "Fresh engine" in packed["reason"]
    trials = data["architecture"]["trials"]
    assert all("packing" not in t for t in trials[:-1])
    assert trials[-1]["packing"] == {"layers": 3, "shapes": 2, "extra_bytes": 6400}
    assert packed["verification"]["packing"] == trials[-1]["packing"]
    schema = Draft202012Validator(output_schema(CATALOG["optimize_serving"]))
    schema.validate(data)
    path = tmp_path / "packed.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    assert explain_result(str(path)) == data
    _reject_packing_edits(path)
    del trials[-1]["packing"]["extra_bytes"]
    assert not schema.is_valid(data)


def _reject_packing_edits(path: Path) -> None:
    inconsistent = json.loads(path.read_bytes())
    inconsistent["trials"][-1]["runtime"]["projections"]["packed_bytes"] += 1600
    path.write_text(json.dumps(inconsistent), encoding="utf-8")
    assert "error" in explain_result(str(path))
    inconsistent["architecture"]["trials"][-1]["packing"]["extra_bytes"] += 1600
    path.write_text(json.dumps(inconsistent), encoding="utf-8")
    assert "error" in explain_result(str(path))


@pytest.mark.parametrize("failure", ["none", "tokens", "p95", "first", "restart"])
def test_packed_suffix_rechecks_against_the_original_control(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    search = replace(_SEARCH, experiment="decode", require_faster_ttft=True)
    runner = Runner(tmp_path, _WORK, search, tmp_path)
    attempts = 0

    def capture(trial: Trial, index: int) -> Record:
        nonlocal attempts
        assert index >= 0
        row = _capture(trial, corrupt=False)
        settings = trial.settings
        row["runtime"]["cache_enabled"] = False
        for key in ("scheduling_policy", "speculative_config"):
            if key in settings:
                row["runtime"][key] = settings[key]
        run = row["runs"][0]
        sample = run["samples"][0]
        sample["ids"] = [9, 10, 11, 7]
        if worker := settings.get("worker_cls"):
            sample["first"] = 10
            run["wall"] = {DECODE_WORKER: 0.18, NVFP4_WORKER: 0.16}.get(worker, 0.2)
        if "additional_config" in settings:
            depth = settings.get("speculative_config", {}).get("num_speculative_tokens", 0)
            run["wall"] = (0.15, 0.14, 0.125)[depth]
            if depth == 2:
                attempts += 1
                if failure == "tokens" or (failure == "restart" and attempts > 1):
                    row["runs"][1] = run | {"samples": [sample | {"ids": [9, 10, 12, 7]}]}
                elif failure == "p95":
                    sample["elapsed"] = 110
                elif failure == "first":
                    sample["first"] = 20
        return row

    monkeypatch.setattr(runner, "capture", capture)
    data = describe_serving(runner.run())
    validate_serving(data)
    one, two = data["trials"][-2:]
    winner = two if failure == "none" else one
    assert data["selected"] == winner["name"]
    assert winner["verification"]["quality"]["matches"] == 2
    assert two["status"] == ("confirmed" if failure == "none" else "rejected")
    assert attempts == (2 if failure in ("none", "restart") else 1)
    assert "Suffix draft" in data["summary"]
    assert "Queue · " in data["summary"]
    assert "lower first-token p95 in 4/4" in data["summary"]
    assert data["summary"].count("CUDA projections") == 1
    assert "NVFP4 selects 32 tokens" in data["summary"]
    _verify_packed_suffix_metadata(data)


def _verify_packed_suffix_metadata(data: Record) -> None:
    packed, _, two = data["trials"][-3:]
    assert "speculative_config" not in packed["settings"]
    paths = data["architecture"]["trials"]
    for depth, path in enumerate(paths[-2:], 1):
        assert path["draft"] == {"method": "suffix", "max_tokens": depth, "request_local": True}
        assert path["packing"] == paths[-3]["packing"]
        assert path["head"] == "nvfp4_shortlist_bf16_rescore"
    schema = Draft202012Validator(output_schema(CATALOG["optimize_serving"]))
    schema.validate(data)
    paths[-1]["draft"]["max_tokens"] = 3
    assert not schema.is_valid(data)
    paths[-1]["draft"]["max_tokens"] = 2
    two["runtime"]["speculative_config"]["suffix_decoding_max_cached_requests"] = 1
    two["settings"]["speculative_config"]["suffix_decoding_max_cached_requests"] = 1
    with pytest.raises(ValueError, match="inconsistent"):
        validate_serving(data)


@pytest.mark.parametrize("experiment", ["decode", "full_vocab"])
@pytest.mark.parametrize("failure", ["none", "unused", "drift", "restart"])
def test_lookahead_must_run_and_preserve_all_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, experiment: str, failure: str
) -> None:
    runner = Runner(tmp_path, _WORK, replace(_SEARCH, experiment=experiment), tmp_path)
    attempts = 0

    def capture(trial: Trial, index: int) -> Record:
        nonlocal attempts
        assert index >= 0
        settings = trial.settings
        config = settings.get("additional_config", {})
        lookahead = config.get("hotkernel_lookahead", False)
        row = _capture(trial, corrupt=False)
        runtime = row["runtime"]
        runtime["cache_enabled"] = False
        for key in ("scheduling_policy", "speculative_config"):
            if key in settings:
                runtime[key] = settings[key]
        run = row["runs"][0]
        sample = run["samples"][0]
        sample["ids"] = [9, 10, 11, 7]
        if settings.get("worker_cls") == DECODE_WORKER:
            run["wall"] = 0.18
        if config:
            depth = settings.get("speculative_config", {}).get("num_speculative_tokens", 0)
            run["wall"] = (0.15, 0.14, 0.13)[depth]
            if depth:
                runtime["projections"]["lookahead_supported"] = 1
        if lookahead:
            attempts += 1
            run["wall"] = 0.11
            runtime["projections"]["lookahead_proposals"] = 0 if failure == "unused" else attempts
            runtime["draft_counts"] = {
                "steps": 6,
                "sampled_rows": 6,
                "verified_slots": 8,
                "accepted": 4,
                "accepted_pairs": 2,
            }
            if failure == "drift" or (failure == "restart" and attempts > 1):
                sample["ids"] = [9, 12, 11, 7]
        check_device(settings, runtime, _DEVICE)
        return row

    monkeypatch.setattr(runner, "capture", capture)
    data = describe_serving(runner.run())
    validate_serving(data)
    Draft202012Validator(output_schema(CATALOG["optimize_serving"])).validate(data)
    original, probe = data["trials"][-2:]
    assert probe["settings"]["additional_config"]["hotkernel_lookahead"] is True
    assert original["settings"]["additional_config"] == {"hotkernel_pack_bf16": True}
    if failure != "none":
        assert data["selected"] == original["name"]
        assert probe["status"] == ("failed" if failure == "unused" else "rejected")
        return
    assert data["selected"] == probe["name"]
    assert data["architecture"]["trials"][-1]["draft"]["lookahead_proposals"] == 1
    assert "Lookahead" in data["summary"]
    assert probe["verification"]["lookahead_proposals"] == 2
    _check_lookahead_restart(data, probe)


def _check_lookahead_restart(data: Record, probe: Record) -> None:
    draft = data["architecture"]["trials"][-1]["draft"]
    assert draft["acceptance"] == draft["restart_acceptance"]
    assert draft["acceptance"]["accepted_per_step"] == 4 / 6
    assert draft["acceptance"]["accepted_first"] == 2
    assert "Target accepted 8 draft tokens over 12 steps" in data["summary"]
    # Matching copies of the counters cannot override the observed output lengths.
    for key, phase in (("acceptance", "runtime"), ("restart_acceptance", "verification")):
        original = probe[phase]["draft_counts"], draft[key]
        short = {
            "steps": 2,
            "sampled_rows": 2,
            "verified_slots": 2,
            "accepted": 2,
            "accepted_pairs": 1,
        }
        probe[phase]["draft_counts"] = short
        draft[key] = short | {"accepted_first": 1, "accepted_per_step": 1}
        with pytest.raises(ValueError, match="inconsistent"):
            validate_serving(data)
        probe[phase]["draft_counts"], draft[key] = original
    counts = probe["verification"].pop("draft_counts")
    with pytest.raises(ValueError, match="inconsistent"):
        validate_serving(data)
    # Reports saved before the counters were introduced still describe both launches.
    initial = probe["runtime"].pop("draft_counts")
    first, restart = draft.pop("acceptance"), draft.pop("restart_acceptance")
    validate_serving(data)
    draft.update(acceptance=first, restart_acceptance=restart)
    probe["runtime"]["draft_counts"] = initial
    probe["verification"]["draft_counts"] = counts
    del probe["verification"]["lookahead_proposals"]
    with pytest.raises(ValueError, match="inconsistent"):
        validate_serving(data)


def test_restart_must_use_the_same_packed_buffer_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = Runner(tmp_path, _WORK, _SEARCH, tmp_path)
    trial = replace(_CONTROL, settings=_CONTROL.settings | _PACKING | {"worker_cls": DENSE_WORKER})
    raw = _capture(trial, corrupt=False)
    monkeypatch.setattr(runner, "capture", lambda *_: raw)
    initial = {"layers": 3, "shapes": 2, "extra_bytes": 6400}
    raw["runtime"]["projections"]["packed_bytes"] += 1600
    assert "coverage changed" in runner._repeat(trial, 1, packing=initial)["error"]


def test_paired_summary_compares_the_restart_to_the_repeated_control(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = Runner(tmp_path, _WORK, _SEARCH, tmp_path)
    seen = set()

    def capture(trial: Trial, index: int) -> Record:
        assert index >= 0
        data = _capture(trial, corrupt=False)
        base = "worker_cls" not in trial.settings
        restart = trial.name in seen
        seen.add(trial.name)
        first = 30 if restart and base else 20
        run = data["runs"][0]
        sample = run["samples"][0]
        if restart:
            run["wall"] = 0.8 if base else 0.4
        data["runs"] = [
            run | {"samples": [sample | {"first": ttft}]} for ttft in (first, first if base else 25)
        ]
        return data

    monkeypatch.setattr(runner, "capture", capture)
    result = describe_serving(runner.run())
    validate_serving(result)
    paired = result["diagnosis"]["comparison"]["paired"]
    assert paired["passes"] == 4
    assert paired["faster_ttft_passes"] == 2
    assert paired["minimum_speedup"] == pytest.approx(2)
    assert paired["speedup"] == pytest.approx(1.4 / 0.6)
    assert "long_prompts" not in paired


def test_long_prompt_delay_includes_ties_and_pairs_restarts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    queries = [
        {"id": str(i), "prompt": [1] * length, "limit": 4}
        for i, length in enumerate((10, 20, 30, 100, 100))
    ]
    work = read_workload(json.dumps({"eos": 7, "queries": queries}).encode(), 4096, 1, offline=True)
    runner = Runner(tmp_path, work, _SEARCH, tmp_path)
    seen = set()

    def capture(trial: Trial, index: int) -> Record:
        assert index >= 0
        data = _capture(trial, corrupt=False)
        restart = trial.name in seen
        seen.add(trial.name)
        base = "worker_cls" not in trial.settings
        first = 50 if restart and base else 20
        run = data["runs"][0]
        sample = run["samples"][0]
        runs = []
        for latency in (first, first if base else 40):
            samples = [
                sample | {"id": key, "first": latency if size == 100 else 5}
                for key, size in work.lengths.items()
            ]
            runs.append(run | {"samples": samples if not runs else samples[::-1]})
        data["runs"] = runs
        return data

    monkeypatch.setattr(runner, "capture", capture)
    result = describe_serving(runner.run())
    validate_serving(result)
    paired = result["diagnosis"]["comparison"]["paired"]
    assert paired["long_prompts"] == {
        "prompts": 2,
        "input_min": 100,
        "faster_ttft_passes": 2,
        "worst_delta_ms": 20,
    }
    row = next(t for t in result["trials"] if t["name"] == result["selected"])
    tail = row["verification"].pop("long_prompts")
    with pytest.raises(ValueError, match="inconsistent"):
        validate_serving(result)
    for change in (
        {"input_min": 20},
        {"prompts": 1},
        {"ttft_p95_by_pass_ms": [1, -1]},
        {"ttft_p95_by_pass_ms": [1, 1000]},
        {"ttft_p95_by_pass_ms": [1]},
    ):
        row["verification"]["long_prompts"] = tail | change
        with pytest.raises(ValueError, match="inconsistent"):
            validate_serving(result)


@pytest.mark.parametrize("drift", [False, True])
def test_verify_top_choice_or_retry_next(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, drift: bool
) -> None:
    runner = Runner(tmp_path, _WORK, _SEARCH, tmp_path)
    seen = set()

    def capture(trial: Trial, index: int) -> Record:
        assert index >= 0
        corrupt = drift and trial.name in seen and trial.settings.get("worker_cls") == HEAD_WORKER
        seen.add(trial.name)
        return _capture(trial, corrupt=corrupt)

    monkeypatch.setattr(runner, "capture", capture)
    result = runner.run()
    validate_serving(result)
    schema = Draft202012Validator(output_schema(CATALOG["optimize_serving"]))
    described = describe_serving(result)
    schema.validate(described)
    comparison = described["diagnosis"]["comparison"]
    assert comparison["ttft_p95_delta_ms"] == 0
    assert comparison["combined"]["matches"] == 4
    assert comparison["restart"]["matches"] == 2
    assert "Both launches" in described["summary"]
    assert result["architecture"]["priority"] == "decode"
    winner = next(t for t in result["trials"] if t["name"] == result["selected"])
    assert winner["settings"]["worker_cls"] == (PREFILL_WORKER if drift else HEAD_WORKER)
    assert winner["verification"]["quality"]["matches"] == 2
    heads = [t for t in result["trials"] if t["settings"].get("worker_cls") == HEAD_WORKER]
    assert len(heads) == 3
    assert heads[2]["settings"] == heads[0]["settings"] | _PACKING
    assert (
        heads[1]["settings"]["max_num_batched_tokens"]
        == heads[0]["settings"]["max_num_batched_tokens"] // 2
    )
    if drift:
        assert all(t["status"] == "rejected" and "Fresh engine" in t["reason"] for t in heads)
    winner.pop("verification")
    with pytest.raises(ValueError, match="inconsistent"):
        validate_serving(result)


def test_tiered_queue_uses_only_a_repeatable_control_or_leader() -> None:
    with pytest.raises(ValueError, match="queue_policy"):
        replace(_SEARCH, experiment="adaptive", queue_policy="tiered")
    with pytest.raises(ValueError, match="queue_policy"):
        replace(_SEARCH, experiment="decode", queue_policy="unknown")
    base = {
        "status": "baseline",
        "settings": _CONTROL.settings,
        "quality": {"repeatable": 0, "prompts": 1},
    }
    assert tiered_queue([base]) is None
    base["quality"] = {"repeatable": 1, "prompts": 1}
    probe = tiered_queue([base])
    assert probe is not None
    assert probe.settings == _CONTROL.settings | {
        "scheduling_policy": "priority",
        "additional_config": {"hotkernel_queue_policy": "tiered"},
    }


@pytest.mark.parametrize("experiment", ["decode", "full_vocab"])
@pytest.mark.parametrize("drift", [False, True])
def test_tiered_candidate_keeps_the_decoder_and_requires_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, experiment: str, *, drift: bool
) -> None:
    search = replace(_SEARCH, experiment=experiment, queue_policy="tiered")
    runner = Runner(tmp_path, _WORK, search, tmp_path)
    attempts = 0

    def capture(trial: Trial, index: int) -> Record:
        nonlocal attempts
        assert index >= 0
        settings = trial.settings
        extra = settings.get("additional_config", {})
        tiered = extra.get("hotkernel_queue_policy") == "tiered"
        if tiered:
            attempts += 1
        raw = _capture(trial, corrupt=tiered and drift and attempts == 2)
        runtime = raw["runtime"]
        runtime["cache_enabled"] = False
        for key in ("scheduling_policy", "speculative_config"):
            if key in settings:
                runtime[key] = settings[key]
        if extra.get("hotkernel_pack_bf16"):
            raw["runs"][0]["wall"] = 0.16
        if tiered:
            runtime["queue_policy"] = "tiered"
            raw["runs"][0]["wall"] = 0.12
        check_device(settings, runtime, _DEVICE)
        return raw

    monkeypatch.setattr(runner, "capture", capture)
    data = describe_serving(runner.run())
    validate_serving(data)
    Draft202012Validator(output_schema(CATALOG["optimize_serving"])).validate(data)
    assert attempts == 2
    anchor, probe = data["trials"][-2:]
    assert probe["name"] == "Tiered queue"
    assert anchor["settings"]["additional_config"] == {"hotkernel_pack_bf16": True}
    assert probe["settings"] == anchor["settings"] | {
        "scheduling_policy": "priority",
        "additional_config": {"hotkernel_pack_bf16": True, "hotkernel_queue_policy": "tiered"},
    }
    assert data["architecture"]["trials"][-1]["queue_policy"] == "tiered"
    assert probe["verification"]["queue_policy"] == "tiered"
    if drift:
        assert probe["status"] == "rejected"
        assert data["selected"] == anchor["name"]
    else:
        assert data["selected"] == probe["name"]
        assert "Queue · tiered by prompt cost and submission order" in data["summary"]
        del probe["verification"]["queue_policy"]
        with pytest.raises(ValueError, match="inconsistent"):
            validate_serving(data)
    del probe["runtime"]["queue_policy"]
    with pytest.raises(ValueError, match="queue policy"):
        check_device(probe["settings"], probe["runtime"], _DEVICE)


@pytest.mark.parametrize(("sm", "fallback"), [(80, False), (89, False), (121, False), (121, True)])
def test_draft_compares_fusion_with_the_same_verified_predictor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sm: int, *, fallback: bool
) -> None:
    head = tmp_path / "weights.safetensors"
    head.write_bytes(b"a locally pinned file")
    search = replace(_SEARCH, experiment="draft", queue_policy="tiered", draft_head=str(head))
    runner = Runner(tmp_path, _WORK, search, tmp_path)
    device = _DEVICE | {"sm": sm}
    digest = search.draft_settings()["hotkernel_draft_sha256"]

    def capture(trial: Trial, index: int) -> Record:
        assert index >= 0
        row = _capture(trial, corrupt=False)
        runtime = row["runtime"]
        runtime.update(device=device, cache_enabled=False)
        run = row["runs"][0]
        run["samples"][0]["ids"] = [9, 10, 11, 7]
        config = trial.settings.get("additional_config")
        if config:
            assert config["hotkernel_draft_sha256"] == digest
            if fallback and index == 1:
                assert trial.settings["worker_cls"] == NVFP4_WORKER
                head.write_bytes(b"a replacement should not be silently repinned")
                error = "NVFP4 requires SM 120 or 121, 128-aligned BF16 weights and FP4 operators."
                failure = {"stdout": "", "stderr": error, "returncode": 1}
                raise ValueError(_failure("vllm", failure, tmp_path / "01-vllm.log"))
            expected = NVFP4_WORKER if sm == 121 and not fallback else DECODE_WORKER
            assert trial.settings["worker_cls"] == expected
            runtime.update(
                queue_policy="tiered",
                scheduling_policy="priority",
                speculative_config=trial.settings["speculative_config"],
            )
            projections = runtime["projections"]
            projections.update(draft_sha256=digest, lookahead_supported=1, lookahead_proposals=2)
            runtime["draft_counts"] = {
                "steps": 6,
                "sampled_rows": 6,
                "verified_slots": 8,
                "accepted": 4,
                "accepted_pairs": 2,
            }
            run["wall"] = 0.21
            if config.get("hotkernel_fuse_swiglu"):
                projections.update(fused_swiglu_layers=2, fused_swiglu_shapes=1)
                run["wall"] = 0.17
        check_device(trial.settings, runtime, device)
        check_projection(trial.settings, runtime)
        return row

    monkeypatch.setattr(runner, "capture", capture)
    data = describe_serving(runner.run())
    validate_serving(data)
    Draft202012Validator(output_schema(CATALOG["optimize_serving"])).validate(data)
    if sm == 80:
        assert len(data["trials"]) == 1
        assert data["selected"] is None
        return
    _, *failures, pure, fused = data["trials"]
    assert len(failures) == int(fallback)
    if fallback:
        (failed,) = failures
        assert failed["status"] == "failed"
        assert "01-vllm.log" in failed["reason"]
        assert failed["settings"] | {"worker_cls": DECODE_WORKER} == pure["settings"]
        assert all("FP8 ranking" in row["name"] for row in (pure, fused))
    _check_fused_draft(data, pure, fused, digest)


@pytest.mark.parametrize("ran", [True, False])
def test_packed_drafts_add_only_the_levers_their_worker_supports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, ran: bool
) -> None:
    runner = Runner(tmp_path, _WORK, replace(_SEARCH, experiment="full_vocab"), tmp_path)
    counters = {
        "hotkernel_group_attention": {
            "grouped_attention_layers": 2,
            "grouped_attention_launches": 9 if ran else 0,
        },
        "hotkernel_prefetch": {"prefetch_passes": 5},
    }

    def capture(trial: Trial, index: int) -> Record:
        assert index >= 0
        row = _capture(trial, corrupt=False)
        settings, runtime, run = trial.settings, row["runtime"], row["runs"][0]
        runtime["cache_enabled"] = False
        run["samples"][0]["ids"] = [9, 10, 11, 7]
        for key in ("scheduling_policy", "speculative_config"):
            if key in settings:
                runtime[key] = settings[key]
        if config := settings.get("additional_config"):
            depth = settings.get("speculative_config", {}).get("num_speculative_tokens", 0)
            run["wall"] = (0.4, 0.35, 0.3)[depth]
            runtime["projections"]["prefetch_supported"] = 1
            if depth:
                runtime["projections"]["groupable_attention_layers"] = 2
            for flag, counts in counters.items():
                if config.get(flag):
                    runtime["projections"].update(counts)
                    run["wall"] -= 0.02
        check_projection(settings, runtime)
        return row

    monkeypatch.setattr(runner, "capture", capture)
    data = describe_serving(runner.run())
    validate_serving(data)
    Draft202012Validator(output_schema(CATALOG["optimize_serving"])).validate(data)
    base, attention, both = data["trials"][-3:]
    config = base["settings"]["additional_config"]
    assert attention["settings"]["additional_config"] == config | {
        "hotkernel_group_attention": True
    }
    # A lever that never ran must not stay in the settings of the next trial.
    source = attention if ran else base
    assert attention["status"] == ("confirmed" if ran else "failed")
    assert both["settings"]["additional_config"] == source["settings"]["additional_config"] | {
        "hotkernel_prefetch": True
    }
    assert data["selected"] == both["name"]
    assert "Weight prefetch" in data["summary"]
    assert ("Grouped attention" in data["summary"]) == ran


def _check_fused_draft(data: Record, pure: Record, fused: Record, digest: str) -> None:
    assert data["selected"] == fused["name"]
    assert "Fused SwiGLU" in data["summary"]
    assert digest[:12] in data["summary"]
    assert (
        pure["settings"]["additional_config"] | {"hotkernel_fuse_swiglu": True}
        == fused["settings"]["additional_config"]
    )
    assert data["architecture"]["trials"][-1]["packing"] == fused["verification"]["packing"]
    for change in (
        {"draft_sha256": "1" * 64},
        {"fused_swiglu_layers": 0},
        {"fused_swiglu_shapes": True},
    ):
        with pytest.raises(ValueError, match="evidence"):
            check_projection(
                fused["settings"], {"projections": fused["runtime"]["projections"] | change}
            )
    fused["verification"]["packing"]["fused_swiglu_layers"] = 1
    with pytest.raises(ValueError, match=r"inconsistent|changed"):
        validate_serving(data)


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        ("No eligible SwiGLU block passed the fused BF16 projection checks.", "SwiGLU"),
        ("CUDA out of memory", "Insufficient memory"),
        ("NVFP4 requires additional debugging", "vllm exited"),
    ],
)
def test_draft_does_not_retry_unrelated_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: str, reason: str
) -> None:
    runner = Runner(tmp_path, _WORK, replace(_SEARCH, experiment="draft"), tmp_path)

    def capture(trial: Trial, index: int) -> Record:
        if not index:
            return _capture(trial, corrupt=False)
        assert trial.settings["worker_cls"] == NVFP4_WORKER
        failure = {"stdout": "", "stderr": error, "returncode": 1}
        raise ValueError(_failure("vllm", failure, tmp_path / f"{index:02d}-vllm.log"))

    monkeypatch.setattr(runner, "capture", capture)
    data = runner.run()
    _, pure, fused = data["trials"]
    assert all(row["status"] == "failed" and reason in row["reason"] for row in (pure, fused))
    assert data["selected"] is None


def test_draft_files_are_explicit_and_local(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="draft_head"):
        replace(_SEARCH, draft_head=str(tmp_path))
    with pytest.raises(ValueError, match="safetensors"):
        replace(_SEARCH, experiment="draft", draft_head=str(tmp_path))
    path = tmp_path / "empty.safetensors"
    path.touch()
    with pytest.raises(ValueError, match="nonempty"):
        replace(_SEARCH, experiment="draft", draft_head=str(path))
    assert replace(_SEARCH, experiment="draft").draft_settings() == {}
