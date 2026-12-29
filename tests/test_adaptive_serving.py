"""Exercise architecture discovery, adaptive branching and independent verification."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest
from jsonschema import Draft202012Validator

from hotkernel.mcp_catalog import CATALOG, output_schema
from hotkernel.report.serving import validate_serving
from hotkernel.serving.architecture import (
    adaptive_trials,
    check_device,
    check_projection,
    refine_budget,
)
from hotkernel.serving.plan import DENSE_WORKER, HEAD_WORKER, PREFILL_WORKER, Search, read_workload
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
        if worker == HEAD_WORKER:
            counts.update(head_shapes=1, shortlist=32)
        runtime["projections"] = counts
    wall = {HEAD_WORKER: 0.2, PREFILL_WORKER: 0.4, DENSE_WORKER: 0.5}.get(worker, 0.6)
    sample = {"id": "q", "first": 20, "elapsed": 100, "ids": [8 if corrupt else 9, 7]}
    run = {"peak": 1, "wall": wall, "samples": [sample]}
    return {
        "runs": [run, run],
        "runtime": runtime,
        "version": "test",
        "torch": "test",
        "gpu": "Test GPU",
    }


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
