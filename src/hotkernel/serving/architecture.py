"""Build a bounded, hardware-qualified replay plan from a measured vLLM control."""

from __future__ import annotations

from typing import Any

from hotkernel.serving.measurement import best_confirmed, phase_metrics, valid_projections
from hotkernel.serving.plan import (
    DENSE_WORKER,
    HEAD_WORKER,
    PREFILL_WORKER,
    PROJECTION_WORKERS,
    Trial,
    Workload,
    projection_trials,
)

Record = dict[str, Any]
_SHORTLIST = 32
_MIN_SM = 80
_FP8_SM = 89
_SHARED = 96 * 1024
_SHORT_ROWS = 16
_DECODE_SHARE = 0.5


def _device(runtime: Record) -> Record:
    device = runtime.get("device")
    if (
        not isinstance(device, dict)
        or type(device.get("cuda")) is not bool
        or not all(
            type(device.get(key)) is int and device[key] > 0
            for key in ("sm", "sms", "l2_bytes", "shared_bytes")
        )
    ):
        msg = "Missing device capabilities from the serving worker."
        raise ValueError(msg)
    return device


def _dense(device: Record) -> bool:
    return bool(device["cuda"] and device["sm"] >= _MIN_SM and device["shared_bytes"] >= _SHARED)


def _priority(metrics: Record) -> str:
    return "decode" if 1 - metrics["first_share"] >= _DECODE_SHARE else "prefill"


def check_projection(settings: Record, runtime: Record) -> None:
    """Require execution evidence, not just a requested worker class."""
    worker = settings.get("worker_cls")
    if worker is None and "projections" not in runtime:
        return
    if worker not in PROJECTION_WORKERS:
        msg = "Unrecognized CUDA projection worker."
        raise ValueError(msg)
    stats = runtime.get("projections", {})
    if (
        not valid_projections(stats, prefill=worker == PREFILL_WORKER)
        or (worker != PREFILL_WORKER and "prefill_shapes" in stats)
        or (worker != HEAD_WORKER and ("head_shapes" in stats or "shortlist" in stats))
    ):
        msg = "Missing or invalid CUDA projection counts."
        raise ValueError(msg)
    if worker == HEAD_WORKER and (
        type(stats.get("head_shapes")) is not int
        or stats["head_shapes"] != 1
        or type(stats.get("shortlist")) is not int
        or stats["shortlist"] != _SHORTLIST
    ):
        msg = "No active FP8 shortlist for the output head."
        raise ValueError(msg)


def adaptive_trials(control: Trial, workload: Workload, baseline: Record) -> list[Trial]:
    """Isolate the scheduler, matrix kernels, compiler pass and output approximation."""
    runtime = baseline["runtime"]
    device = _device(runtime)
    if baseline["quality"]["repeatable"] != len(workload.limits):
        return []
    _, schedule, combined = projection_trials(control, workload)
    dense = _dense(device)
    anchor = combined if dense else schedule
    variants = [schedule]
    if dense:
        variants.append(combined)
    config = anchor.settings["compilation_config"]
    # When the engine does not expose its default, measure both explicit states.
    default = runtime.get("qk_rope_fusion")
    for enabled in (False, True):
        if default is enabled:
            continue
        flags = {"enable_qk_norm_rope_fusion": enabled}
        setting = anchor.settings | {"compilation_config": config | {"pass_config": flags}}
        state = "on" if enabled else "off"
        variants.append(Trial("vllm", f"vLLM QK + RoPE {state}", setting))
    if not dense:
        return variants
    probes = []
    if workload.longest > _SHORT_ROWS:
        probes.append(
            Trial("vllm", "Grouped prefill", anchor.settings | {"worker_cls": PREFILL_WORKER})
        )
    if device["sm"] >= _FP8_SM and baseline["metrics"]["intervals"]:
        probes.append(
            Trial("vllm", "FP8 head + BF16 rescore", anchor.settings | {"worker_cls": HEAD_WORKER})
        )
    if _priority(baseline["metrics"]) == "decode":
        probes.reverse()
    return [*variants, *probes]


def refine_budget(trials: list[Record]) -> Trial | None:
    """Retest the fastest eligible path with one change to prompt admission."""
    best = best_confirmed(trials)
    if best is None:
        return None
    settings = best["settings"]
    current = settings["max_num_batched_tokens"]
    phase = _priority(best["metrics"])
    # Shorter chunks leave more opportunities to schedule a decode step.
    budget = current // 2 if phase == "decode" else current * 2
    config = settings["compilation_config"]
    sizes = [s for s in config["prefill_cudagraph_capture_token_sizes"] if s <= budget]
    if budget > current:
        sizes.append(budget)
    candidate = settings | {
        "max_num_batched_tokens": budget,
        "compilation_config": config | {"prefill_cudagraph_capture_token_sizes": sizes},
    }
    if any(t["settings"] == candidate for t in trials):
        return None
    return Trial("vllm", f"{best['name']} · budget {budget}", candidate)


def check_device(settings: Record, runtime: Record, expected: Record | None) -> Record:
    """Verify the GPU and compiler policy on every launch, including rechecks."""
    device = _device(runtime)
    if expected is not None and device != expected:
        msg = "Serving device capabilities changed between trials."
        raise ValueError(msg)
    worker = settings.get("worker_cls")
    if worker in PROJECTION_WORKERS and (
        not _dense(device) or (worker == HEAD_WORKER and device["sm"] < _FP8_SM)
    ):
        msg = "Projection worker is incompatible with the reported device."
        raise ValueError(msg)
    flags = settings["compilation_config"].get("pass_config", {})
    effective = runtime["qk_rope_fusion"]
    if (effective is not None and type(effective) is not bool) or (
        flags.get("enable_qk_norm_rope_fusion", effective) is not effective
    ):
        msg = "QK norm and RoPE fusion setting did not match the trial."
        raise ValueError(msg)
    return device


def _describe(row: Record, device: Record) -> Record:
    settings = row["settings"]
    worker = settings.get("worker_cls")
    item: Record = {
        "name": row["name"],
        "prefill_budget": settings["max_num_batched_tokens"],
        "projection": {
            DENSE_WORKER: "dense",
            HEAD_WORKER: "dense",
            PREFILL_WORKER: "grouped",
        }.get(worker, "engine"),
        "head": "fp8_shortlist_bf16_rescore" if worker == HEAD_WORKER else "bf16",
        "status": row["status"],
    }
    if row["status"] == "failed":
        return item
    runtime = row["runtime"]
    check_device(settings, runtime, device)
    check_projection(settings, runtime)
    item.update(qk_rope_fusion=runtime["qk_rope_fusion"], phases=phase_metrics(row["metrics"]))
    return item


def architecture_report(trials: list[Record]) -> Record:
    """Report client-observed phases separately from measured kernel duration."""
    baseline = trials[0]
    device = _device(baseline["runtime"])
    return {
        "device": device,
        "priority": _priority(baseline["metrics"]),
        "dense_supported": _dense(device),
        "fp8_supported": _dense(device) and device["sm"] >= _FP8_SM,
        "trials": [_describe(row, device) for row in trials],
    }


def validate_architecture(data: Record) -> None:
    """Recreate hardware and phase facts when inspecting saved measurements."""
    winner = next((t for t in data["trials"] if t["name"] == data["selected"]), None)
    if (
        (winner is not None and "verification" not in winner)
        or data["replay"] != "invariant"
        or data["precision"] != "BF16"
        or any(row["engine"] != "vllm" for row in data["trials"])
        or data["architecture"] != architecture_report(data["trials"])
    ):
        msg = "Inconsistent adaptive serving metadata."
        raise ValueError(msg)
