"""Experiments along the input, compute and output paths of a Systems trace."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from hotkernel.profiling.experiment import Experiment
from hotkernel.profiling.labels import nsight_label, pointwise_op
from hotkernel.profiling.patterns import kernel_category
from hotkernel.profiling.transfer_advice import SMALL_COPY_BYTES, transfer_experiments

Result = dict[str, Any]
_Plan = tuple[str, str]
_OFFSETS = ("Subtract", "Add", "Offset")
_SCALES = ("Multiply", "Divide", "Scale")
_AFFINE_PAIRS = {(offset, scale) for offset in _OFFSETS for scale in _SCALES}
_MS = 1000
_MIN_AFTER_UPLOAD = 2


def _epilogue(producer: str, ops: tuple[str, ...]) -> _Plan:
    steps = " and ".join(
        op.lower() if op in ("Bias", "Add", "Sigmoid", "Tanh") else op for op in ops
    )
    if kernel_category(producer) == "convolution":
        return (
            f"Test {steps} after convolution",
            (
                f"Try a cuDNN graph for convolution followed by {steps}. Check that a fused plan "
                "exists for the exact shapes, layout and precision."
            ),
        )
    if ops[-1] in ("Add", "Bias"):
        return (
            "Combine the matmul and add",
            (
                "For 2D matrices, test torch.addmm if the addend broadcasts to the output. "
                "Keep the original scaling and distinguish a bias vector from a full residual."
            ),
        )
    if ops[-1] in ("GELU", "ReLU"):
        bias = " Verify the bias axis and broadcast." if len(ops) > 1 else ""
        return (
            f"Test {steps} in the matmul epilogue",
            (
                f"Check for a matching fused {steps} plan for this shape, dtype and layout."
                f"{bias} Compare it with the current GEMM."
            ),
        )
    return (
        f"Test {steps} in the matmul epilogue",
        (
            f"Try a Triton matmul that applies {steps} after the final reduction, before storing "
            "the result. Preserve the original rounding before activation."
        ),
    )


def _pointwise(ops: tuple[str, ...]) -> _Plan:
    affine = ops[1:] if ops[0] in ("Cast", "Copy or cast") else ops
    if affine in _AFFINE_PAIRS:
        convert = len(ops) > len(affine)
        return (
            "Combine conversion, offset and scale" if convert else "Combine offset and scale",
            (
                "If the first pass converts the input, read it once and "
                if convert
                else "In one kernel, "
            )
            + "apply the offset before scaling. Keep the same intermediate precision and "
            "broadcast axes.",
        )
    if ops in (("SiLU", "Multiply"), ("Sigmoid", "Multiply")):
        return (
            f"Fuse {ops[0]} and multiply",
            (
                "If the activation gates the second input, test torch.compile on the gate and "
                "product together. Avoid writing the gate to a temporary tensor."
            ),
        )
    return (
        f"Test one kernel for {len(ops)} pointwise operations",
        (
            "If no other operation reads the intermediates, test torch.compile on this block. "
            "Preserve broadcast dimensions and any in-place updates."
        ),
    )


def fusion_experiment(seq: Result, *, truncated: bool) -> Experiment:
    """Describe a measured same-stream chain without assuming tensor dependencies."""
    kernels = seq["kernels"]
    names = (
        ("RMSNorm",) * (len(kernels) - 1) + ("RoPE",)
        if seq["kind"] == "norm_rope"
        else tuple(nsight_label(name) for name in kernels)
    )
    ops = tuple(pointwise_op(name) or label for name, label in zip(kernels, names, strict=True))
    lane = seq.get("lane", seq["stream"])
    count = f"{'at least ' if truncated else ''}{seq['repeats']:,}"
    evidence = f"{' → '.join(names)} ran {count} times on stream {lane}."
    measurements = {k: v for k, v in seq.items() if k != "kernels"} | {"lower_bound": truncated}
    tail = seq.get("epilogue_us")
    if seq["kind"] == "epilogue" and tail is not None and 0 < tail < seq["total_us"]:
        share = 100 * tail / seq["total_us"]
        measurements["epilogue_share_pct"] = round(share, 3)
        elapsed = f"{tail / _MS:,.2f} ms" if tail >= _MS else f"{tail:,.2f} µs"
        evidence += (
            f" {' and '.join(ops[1:])} took {elapsed} ({share:.1f}% of matched kernel time)."
        )
    if seq["kind"] == "norm_rope":
        title = "Test Q/K normalization with RoPE"
        change = (
            "If these kernels normalize the query and key before rotary embedding, "
            "test fused RMSNorm and RoPE. Match epsilon, head layout and rotation order."
        )
    elif seq["kind"] == "epilogue":
        title, change = _epilogue(kernels[0], ops[1:])
    else:
        title, change = _pointwise(ops)
    checks = "Confirm data flow and a single consumer for each intermediate. "
    if "GELU" in ops:
        checks += "Match the exact or approximate GELU variant. "
    checks += "Compare outputs, kernel count and full step time after warmup."
    return Experiment(
        "fusion",
        title,
        evidence,
        change,
        "pipeline",
        checks,
        operations=names,
        measurements=measurements,
    )


def _upload_plan(upload: Experiment, chains: list[Result]) -> Experiment:
    """Avoid proposing input conversion twice when it already follows uploads on the GPU."""
    metrics = upload.measurements or {}
    if not metrics.get("exposed_us") or metrics.get("avg_bytes", 0) < SMALL_COPY_BYTES:
        return upload
    for seq in chains:
        n = seq.get("after_upload", 0)
        if n < _MIN_AFTER_UPLOAD or n * 2 <= metrics["events"]:
            continue
        ops = tuple(pointwise_op(name) for name in seq["kernels"])
        if ops[0] not in ("Cast", "Copy or cast") or ops[1:] not in _AFFINE_PAIRS:
            continue
        pageable = metrics.get("pageable_events") == metrics["events"]
        return replace(
            upload,
            title="Test pinned input buffers" if pageable else "Overlap the next upload",
            evidence=(
                f"{upload.evidence}. A GPU conversion or copy, offset and scale followed "
                f"{n} uploads on the same stream."
            ),
            change=(
                "Stage inputs in a reusable pinned buffer. Include the CPU copy when timing a "
                "non-blocking upload."
                if pageable
                else "If batches are independent, stage the next batch on a separate stream."
            ),
            verify=(
                "Confirm the chain reads this input. Wait for the transfer before reusing the "
                "buffer or reading it on another stream. Check outputs and throughput."
            ),
            measurements={**metrics, "affine_after_upload": n},
        )
    return upload


def pipeline_experiments(data: Result) -> list[Experiment]:
    """Only make conditional suggestions for repeated, observed work."""
    patterns = data.get("timeline", {}).get("patterns")
    if not patterns:
        return []
    copies = {tip.kind: tip for tip in transfer_experiments(data)}
    truncated = bool(patterns.get("sequence_limit_reached"))
    chains = patterns.get("fusion_candidates", [])
    if "preprocess" in copies:
        copies["preprocess"] = _upload_plan(copies["preprocess"], chains)
    fusions = [fusion_experiment(seq, truncated=truncated) for seq in chains]
    return [tip for tip in (copies.get("preprocess"), *fusions, copies.get("postprocess")) if tip]
