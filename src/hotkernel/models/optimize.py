"""Select a model implementation on development batches and verify it once on unseen inputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from hotkernel.device import info
from hotkernel.device.arch import MODEL_PRECISIONS, valid_model_variants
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
    headline = f"Keep the {result.get('reference_label', 'FP32')} baseline"
    tokens = result.get("generated_tokens_per_sample")
    scope = "No development candidate passed both checks"
    if held and held.get("timing"):
        timing = held["timing"]
        count = held["quality"]["samples"]
        scope = f"{timing['pairs']} paired batches · {count:,} held-out samples"
        if tokens:
            length = "first token" if tokens == 1 else f"{tokens:,} tokens each"
            scope = f"{count:,} held-out prompts · {length}"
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


def _timing_line(result: Result, timing: Result) -> str:
    before, after = timing["baseline"], timing["candidate"]
    if result.get("generated_tokens_per_sample") == 1:
        return (
            f"Time to first token  p50 {before['p50_ms']:.3f} → {after['p50_ms']:.3f} ms"
            f" · p95 {before['p95_ms']:.3f} → {after['p95_ms']:.3f} ms"
        )
    if result.get("generated_tokens_per_sample"):
        return (
            f"Throughput  {before['tokens_per_second']:,.1f} → "
            f"{after['tokens_per_second']:,.1f} tokens/s including prefill"
        )
    return (
        f"Throughput  {before['samples_per_second']:,.1f} → "
        f"{after['samples_per_second']:,.1f} samples/s"
    )


def _holdout_lines(result: Result, held: Result) -> list[str]:
    lines: list[str] = ["Holdout  " + _trial_text(held)]
    if timing := held.get("timing"):
        if result["selected"] or result.get("generated_tokens_per_sample"):
            lines.append(_timing_line(result, timing))
        if result["selected"]:
            low, high = timing["speedup_ci95"]
            lines.append(f"95% paired interval  {low:.2f} to {high:.2f}\N{MULTIPLICATION SIGN}")
            lines.append("Backend  " + held["backend"])
    return lines


def _development_lines(result: Result) -> list[str]:
    lines = ["Development"]
    for trial in result["trials"]:
        lines.append(_trial_text(trial))
        if result.get("generated_tokens_per_sample") and trial.get("timing"):
            lines.append(_timing_line(result, trial["timing"]))
    return lines


def _generation_rates(result: Result, tokens: int) -> None:
    for trial in [*result["trials"], result["holdout"]]:
        if trial and (timing := trial.get("timing")):
            for side in ("baseline", "candidate"):
                stats = timing[side]
                stats["tokens_per_second"] = tokens * 1000 / stats["mean_ms"]


def _summarize(result: Result) -> None:
    diagnosis = diagnose_model(result)
    winner, held = result["selected"], result["holdout"]
    if tokens := result.get("generated_tokens_per_sample"):
        _generation_rates(result, tokens)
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
    lines = [headline]
    if result.get("workload"):
        lines.append(result["workload"])
    reference = result.get("reference_label", "FP32")
    if tokens:
        lines.append(f"Reference  {reference} · model only · one prompt on GPU per call")
    elif result.get("serial_baseline"):
        lines.append(f"Serial {reference} vs one batch of ready inputs. Queue wait is excluded.")
    elif result.get("reference_label"):
        lines.append(f"Reference  {reference}")
    lines.append(scope)
    if result.get("reason"):
        lines.append(result["reason"])
    if held:
        lines.extend(_holdout_lines(result, held))
    lines.extend(_profile_lines(evidence[0], result["profile"]))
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
    lines.extend(_development_lines(result))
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

    The workload supplies a fixed reference, named implementations, disjoint development
    and held-out batches and per-sample metrics in [0, 1] (higher is better). See
    examples/e5_search.py. Omit precisions for adapter defaults or, if absent, FP32 plus
    native fp16, fp8 and int8. Adapters with compensated_fp16=True also test fp16x3
    on native FP16 GPUs. Generation adapters can compare cuda-graph and cuda-graph-fused.
    With one token per prompt, read time to first token. With longer fixed outputs,
    tokens/s includes prefill. Adapters requiring exact agreement enforce min_agreement=1.
    With a compatible adapter, explicitly request onnx-fp32 or onnx-fp16 for ONNX
    Runtime CUDA, or trt-fp32 or trt-fp16 for TensorRT. An explicit list replaces
    the defaults. max_loss is the allowed
    absolute drop per metric (0.001 = 0.1 percentage points). Prefer zero. Only one finalist
    sees the holdout. min_agreement sets an additional floor for every agreement metric, e.g.
    0.95 for ranked-list stability. Use save with an unused .json path for report_results.
    Only status=confirmed supports a speedup claim. This tool never deploys a candidate.
    """
    if precisions is not None and not valid_model_variants(precisions):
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
    report.setdefault("precision_source", "automatic" if precisions is None else "explicit")
    report.setdefault("min_agreement", min_agreement)
    report.update(
        kind="optimization",
        gpu_state=state,
        precisions=[t["precision"] for t in report["trials"]],
        max_loss=max_loss,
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
