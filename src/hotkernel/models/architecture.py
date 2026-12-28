"""Choose precision experiments from the recorded GPU, workload and quality checks."""

from __future__ import annotations

from typing import Any

from hotkernel.device import arch, specs
from hotkernel.profiling.patterns import kernel_category

Row = dict[str, Any]
_VERIFY = "Time full calls with conversions. Recheck scores and agreement on unseen inputs."
_AGREEMENT_LABELS = {"ranked_top5": "Ordered Top-5", "same_top1": "Top-1"}
_GRAPH_LABELS = {"cuda-graph": "CUDA Graph", "cuda-graph-fused": "Fused CUDA Graph"}


def precision_label(name: str) -> str:
    """Spell out the execution engine in human-readable optimization results."""
    if name in _GRAPH_LABELS:
        return _GRAPH_LABELS[name]
    engine, _, dtype = name.partition("-")
    if engine in {"onnx", "trt"} and dtype:
        runtime = "TensorRT" if engine == "trt" else "ONNX"
        return f"{runtime} {dtype.upper()}"
    return name.upper()


def _target(device: Row) -> str | None:
    """Only combine consistent device identifiers. A kernel name can target an older SM."""
    raw = device.get("sm")
    target = arch.cuda_arch(raw) if isinstance(raw, str) else None
    if raw is not None and target is None:
        return None
    if (cc := device.get("capability")) is not None:
        match cc:
            case [int(major), int(minor)]:
                sm = arch.cuda_arch(f"{major}.{minor}")
            case _:
                return None
        if target is not None and target.rstrip("af") != sm:
            return None
        target = target or sm
    name = device.get("name")
    spec = specs.lookup(name) if isinstance(name, str) else None
    if spec is not None and target is not None and target.rstrip("af") != spec.sm:
        return None
    return target


def _matrix(diagnosis: Row) -> bool:
    row = diagnosis.get("hotspot") or {}
    name = str(row.get("name") or row.get("short_name") or "")
    if diagnosis.get("kind") != "cuda_kernel":
        return False
    return kernel_category(name) == "matmul" and "gemv" not in name.lower()


def _experiment(plan: Row) -> tuple[str, str]:
    native = plan["native"]
    if "fp8" not in native:
        return (
            "Compare FP16 and calibrated INT8",
            "Start with FP16 matrix products. Include activation scaling in the INT8 timing.",
        )
    if plan["family"] == "Blackwell":
        return (
            "Compare FP16 and FP8 scaling",
            "Time FP8 against FP16. If the backend exposes MXFP8, test block scaling separately.",
        )
    if plan["family"] == "Hopper":
        return (
            "Check the FP8 matrix kernel",
            (
                "Compare FP16 with a Hopper FP8 implementation. Check for warp-group matrix "
                "instructions and time the scale updates."
            ),
        )
    return (
        "Measure the cost of FP8 conversion",
        "Compare FP16 with FP8 using prepacked weights. Include activation quantization in timing.",
    )


def _rejection(report: Row, trial: Row) -> str:
    quality = trial.get("quality") or {}
    floor = report.get("min_agreement", 0)
    checks = [
        f"{_AGREEMENT_LABELS.get(name, name.replace('_', ' '))} agreement {value:.2%} "
        f"(minimum {floor:.2%})"
        for name, value in quality.get("agreement", {}).items()
        if value < floor
    ]
    checks.extend(
        f"{name} fell by {score['loss'] * 100:.2f} percentage points"
        for name, score in quality.get("metrics", {}).items()
        if score["loss"] > report["max_loss"]
    )
    return ", ".join(checks) or "incomplete quality checks"


def _outcomes(report: Row) -> str:
    notes = []
    for trial in report["trials"]:
        name = precision_label(trial["precision"])
        match trial["status"]:
            case "rejected":
                notes.append(f"{name} · {_rejection(report, trial)}.")
            case "unsupported":
                notes.append(f"{name} is unavailable for this workload.")
            case "error":
                notes.append(f"{name} failed to run.")
            case _:
                continue
    held = report.get("holdout")
    if held and report.get("status") != "confirmed":
        notes.append(f"{precision_label(held['precision'])} failed confirmation.")
    return "\n".join(notes)


def _follow_up(report: Row, plan: Row) -> tuple[str, str]:
    selected = report.get("selected") if report["status"] == "confirmed" else None
    title = (
        f"Keep the {precision_label(selected)} implementation"
        if selected
        else f"Keep the {report.get('reference_label', 'FP32')} reference"
    )
    rejected = [t for t in report["trials"] if t["status"] == "rejected"]
    if (held := report.get("holdout")) and held["status"] == "rejected":
        rejected.append(held)
    if report.get("min_agreement") and any(
        not (t.get("quality") or {}).get("agreement") for t in rejected
    ):
        return title, "Restore the required agreement metrics for every batch before retesting."
    if not selected:
        return (
            title,
            "Inspect the failed checks before changing precision. Keep the quality limits.",
        )
    if selected == "fp16x3":
        return title, (
            "Keep FP32 accumulation and the correction terms. Check score differences on "
            "near ties before changing the matrix kernels."
        )
    if selected in {"fp16", "fp32"} and any(
        t["precision"] in ("fp8", "int8") and t["precision"] in plan["native"] for t in rejected
    ):
        return (
            title,
            (
                "Quantize one matrix layer at a time on development data. Keep sensitive layers "
                f"in {selected.upper()}."
            ),
        )
    tried = {t["precision"] for t in report["trials"]}
    if untested := [p.upper() for p in plan["native"] if p not in tried]:
        return title, f"Compare {' and '.join(untested)} on the same inputs, including conversions."
    return title, (
        "Inspect the largest matrix kernel in Nsight Compute. Check Tensor Core activity "
        "and memory throughput before changing its tile size."
    )


def _adapter_plan(report: Row, diagnosis: Row, plan: Row) -> Row:
    plan.update(suggested=report.get("precisions", []), skipped=[])
    hot = diagnosis.get("hotspot") or {}
    name = str(hot.get("short_name") or hot.get("name") or "")
    if (
        report.get("generated_tokens_per_sample", 1) > 1
        and diagnosis.get("kind") == "cuda_kernel"
        and "gemv" in name.lower()
    ):
        plan["advice"] = {
            "kind": "generation",
            "title": "Check whether batching changes the answers",
            "evidence": "A matrix-vector kernel leads the trace for one prompt at a time.",
            "change": (
                "If requests are already queued, try two or four together so they share weight "
                "reads. Compare every output token with an individual run."
            ),
            "verify": (
                "Reject batches that break the agreement limit. Measure queue delay, time to "
                "first token and total tokens per second separately."
            ),
        }
    return plan


def model_architecture(report: Row, diagnosis: Row) -> Row:
    """Separate hardware support, possible experiments and measured outcomes."""
    plan = arch.precision_plan(
        _target(report.get("device") or {}),
        compensated="fp16x3" in (report.get("precisions") or []),
    )
    search = report.get("kind") == "optimization"
    if search:
        plan["mode"] = report.get("precision_source", "unspecified")
        if plan["mode"] != "automatic":
            plan["skipped"] = []
        if plan["mode"] == "adapter" or report.get("generated_tokens_per_sample"):
            return _adapter_plan(report, diagnosis, plan)
    if not plan["family"] or not _matrix(diagnosis):
        return plan
    formats = ", ".join(p.upper() for p in plan["native"])
    evidence = f"{plan['family']} ({plan['sm']}) has native Tensor Core support for {formats}."
    if search:
        title, change = _follow_up(report, plan)
        if notes := _outcomes(report):
            evidence += "\n" + notes
    else:
        title, change = _experiment(plan)
    plan["advice"] = {
        "kind": "architecture",
        "title": title,
        "evidence": evidence,
        "change": change,
        "verify": _VERIFY,
    }
    return plan
