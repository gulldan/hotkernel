"""Exercise architecture discovery, adaptive branching and independent verification."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest
from jsonschema import Draft202012Validator

from hotkernel.mcp_catalog import CATALOG, output_schema
from hotkernel.report.serving import validate_serving
from hotkernel.serving.architecture import (
    adaptive_trials,
    check_device,
    check_projection,
    decode_trials,
    nvfp4_trials,
    refine_budget,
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
from hotkernel.serving.runner import Runner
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
    base["runtime"]["device"]["sm"] = 80
    assert not any(t.settings.get("worker_cls") for t in decode_trials(_CONTROL, _WORK, base))
    base["metrics"]["intervals"] = 0
    assert len(decode_trials(_CONTROL, _WORK, base)) == 1
    base["quality"]["repeatable"] = 0
    assert not decode_trials(_CONTROL, _WORK, base)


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
    assert len(heads) == 2
    assert (
        heads[1]["settings"]["max_num_batched_tokens"]
        == heads[0]["settings"]["max_num_batched_tokens"] // 2
    )
    if drift:
        assert all(t["status"] == "rejected" and "Fresh engine" in t["reason"] for t in heads)
    winner.pop("verification")
    with pytest.raises(ValueError, match="inconsistent"):
        validate_serving(result)
