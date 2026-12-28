"""Select a model precision on development batches and verify it once on unseen inputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from hotkernel.device import info
from hotkernel.device.arch import MODEL_PRECISIONS
from hotkernel.models.architecture import model_architecture, precision_label
from hotkernel.models.diagnosis import diagnose_model, movement_line
from hotkernel.profiling.torch_profiler import shorten_profile_names
from hotkernel.runtime import interpreter, process

Result = dict[str, Any]


def _trial_text(trial: Result) -> str:
    label = precision_label(trial["precision"])
    if not trial.get("timing"):
        return f"{label}  {trial['status']}  {trial.get('reason', '')}"
    timing = trial["timing"]
    before, after = (timing[side]["mean_ms"] for side in ("baseline", "candidate"))
    metrics = ", ".join(
        f"{name} {row['baseline']:.2%} → {row['candidate']:.2%}"
        for name, row in trial["quality"]["metrics"].items()
    )
    for name, score in trial["quality"].get("agreement", {}).items():
        metrics += f", {name} {score:.2%}"
    reason = f"  {trial['reason']}" if trial.get("reason") else ""
    return f"{label}  {trial['status']}  {before:.3f} → {after:.3f} ms  {metrics}{reason}"


def _architecture_lines(result: Result, diagnosis: Result) -> list[str]:
    plan = result["architecture"] = model_architecture(result, diagnosis)
    lines: list[str] = []
    if advice := plan.get("advice"):
        lines.extend([advice["evidence"], advice["change"], advice["verify"]])
    lines.extend(f"Skipped {s['precision'].upper()}  {s['reason']}" for s in plan["skipped"])
    return lines


def _profile_lines(headline: str, trace: Result) -> list[str]:
    movement = movement_line(trace)
    return [headline, movement] if movement else [headline]


def _outcome(result: Result) -> tuple[str, str]:
    winner = result["selected"]
    held = result["holdout"]
    headline = "Keep the FP32 baseline"
    scope = "No development candidate passed both checks"
    if held and held.get("timing"):
        timing = held["timing"]
        count = held["quality"]["samples"]
        scope = f"{timing['pairs']} paired batches · {count:,} held-out samples"
        for side in ("baseline", "candidate"):
            rate = count * 1000 / (timing["pairs"] * timing[side]["mean_ms"])
            timing[side]["samples_per_second"] = rate
        if winner:
            ratio = f"{timing['speedup']:.2f}\N{MULTIPLICATION SIGN}"
            if result.get("serial_baseline"):
                headline = (
                    f"Batching with {precision_label(winner)} increased throughput by {ratio}"
                )
            else:
                headline = f"{precision_label(winner)} sped up held-out inference by {ratio}"
    elif held:
        scope = "The held-out run failed"
    return headline, scope


def _summarize(result: Result) -> None:
    diagnosis = diagnose_model(result)
    winner, held = result["selected"], result["holdout"]
    headline, scope = _outcome(result)
    evidence = [diagnosis["headline"], *diagnosis["evidence"]]
    result["diagnosis"] = {
        "headline": headline,
        "scope": scope,
        "evidence": evidence,
        "hotspot": diagnosis["hotspot"],
        "limitations": diagnosis["limitations"],
        "pipeline": diagnosis.get("pipeline", []),
    }
    lines = [headline, scope, *_profile_lines(evidence[0], result["profile"])]
    if result.get("workload"):
        lines.insert(1, result["workload"])
    if result.get("reason"):
        lines.append(result["reason"])
    if result.get("serial_baseline"):
        lines.insert(1, "Serial FP32 vs one batch of ready inputs. Queue wait is excluded.")
    if held:
        lines.append("Holdout  " + _trial_text(held))
        if winner:
            timing = held["timing"]
            lines.append(
                f"Throughput  {timing['baseline']['samples_per_second']:,.1f} → "
                f"{timing['candidate']['samples_per_second']:,.1f} samples/s"
            )
            low, high = held["timing"]["speedup_ci95"]
            lines.append(f"95% paired interval  {low:.2f} to {high:.2f}\N{MULTIPLICATION SIGN}")
            lines.append("Backend  " + held["backend"])
    current = {} if winner else diagnosis
    if held and held.get("profile"):
        shorten_profile_names(held["profile"])
        remaining = diagnose_model({**result, "profile": held["profile"]})
        result["diagnosis"]["finalist"] = remaining
        current = remaining if winner else diagnosis
        lines.extend(_profile_lines(f"Finalist profile  {remaining['headline']}", held["profile"]))
    if held and "profile_error" in held:
        lines.append(f"Finalist profile unavailable  {held['profile_error']}")
    lines.extend(_architecture_lines(result, current))
    lines.extend(["Development", *map(_trial_text, result["trials"])])
    lines.extend(diagnosis["limitations"])
    result["summary"] = "\n".join(lines)


def _check_save(output: Path) -> str | None:
    try:
        if output.suffix.lower() != ".json" or output.exists() or output.is_symlink():
            return "Choose an unused .json output path."
        output.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return f"Cannot prepare {output}: {exc}"
    return None


def optimize_model(  # noqa: PLR0913 -- public MCP fields
    script: str,
    *,
    precisions: list[str] | None = None,
    max_loss: float = 0.0,
    min_agreement: float = 0.0,
    save: str | None = None,
    args: list[str] | None = None,
    cwd: str | None = None,
    timeout: int = process.DEFAULT_TIMEOUT,
) -> Result:
    """Profile, measure and quality-check a trusted local prepare_optimization() workload.

    The workload supplies a fixed FP32 reference, named implementations, disjoint development
    and held-out batches and per-sample metrics in [0, 1] (higher is better). See
    examples/e5_search.py. Omit precisions for FP32 plus native fp16, fp8 and int8 on the
    workload GPU. Adapters with compensated_fp16=True also test fp16x3 on native FP16 GPUs.
    With a compatible adapter, explicitly request onnx-fp32 or onnx-fp16 for ONNX
    Runtime CUDA, or trt-fp32 or trt-fp16 for TensorRT. An explicit list replaces
    the GPU defaults. max_loss is the allowed
    absolute drop per metric (0.001 = 0.1 percentage points). Prefer zero. Only one finalist
    sees the holdout. min_agreement sets an additional floor for every agreement metric, e.g.
    0.95 for ranked-list stability. Use save with an unused .json path for report_results.
    Only status=confirmed supports a speedup claim. This tool never deploys a candidate.
    """
    if precisions is not None and (
        not precisions
        or any(p not in MODEL_PRECISIONS for p in precisions)
        or len(precisions) != len(set(precisions))
    ):
        return {"error": f"Use distinct precisions from {', '.join(MODEL_PRECISIONS)}."}
    if not 0 <= max_loss <= 1 or not 0 <= min_agreement <= 1 or timeout <= 0:
        return {"error": "Use max_loss and min_agreement in [0, 1] and a positive timeout."}
    output = Path(save) if save is not None else None
    if output is not None and (error := _check_save(output)) is not None:
        return {"error": error}
    settings = {"precisions": precisions, "max_loss": max_loss, "min_agreement": min_agreement}
    with process.gpu_lock():
        before = info.gpu_readings()
        report = interpreter.run_torch_worker(
            "optimize",
            script,
            8,
            args=[json.dumps(settings), *(args or [])],
            cwd=cwd,
            timeout=timeout,
        )
        if "error" in report:
            return report
        after = info.gpu_readings()
    uuid = report["device"].get("uuid")
    state = info.gpu_state(before, after, {"gpu_uuid": uuid}) if uuid else None
    if state is not None:
        state["other_process_count"] = len(state.pop("other_processes"))
    report.update(
        kind="optimization",
        gpu_state=state,
        precisions=[t["precision"] for t in report["trials"]],
        precision_source="automatic" if precisions is None else "explicit",
        max_loss=max_loss,
        min_agreement=min_agreement,
    )
    shorten_profile_names(report["profile"])
    _summarize(report)
    if output is not None:
        try:
            payload = json.dumps(report, indent=2, allow_nan=False)
            with output.open("x", encoding="utf-8") as file:
                file.write(payload + "\n")
        except (OSError, TypeError, ValueError) as exc:
            return {**report, "error": f"Cannot save {output}: {exc}"}
    return report
