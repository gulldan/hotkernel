"""Experiments along the input, compute and output paths of a Systems trace."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from hotkernel.profiling.labels import nsight_label

Result = dict[str, Any]
_MIN_COPY_BYTES = 64 * 1024
_MIN_COPIES = 2
_MIB = 1024 * 1024
_DEFAULT_CHECK = "Check identical outputs and compare paired step times without profiling."


@dataclass(frozen=True)
class Experiment:
    """A measured observation, a proposed change and a way to test it."""

    kind: str
    title: str
    evidence: str
    change: str
    view: str
    verify: str = _DEFAULT_CHECK
    target_us: float | None = None
    target: str | None = None
    operations: tuple[str, ...] = ()
    measurements: Result | None = None

    def public(self) -> Result:
        """Retain the original experiment schema when no pipeline evidence is present."""
        row = asdict(self)
        if self.operations:
            row["operations"] = list(self.operations)
        else:
            del row["operations"]
        if self.measurements is None:
            del row["measurements"]
        return row


def _fusion(seq: Result, *, truncated: bool) -> Experiment:
    names = tuple(nsight_label(name) for name in seq["kernels"])
    lane = seq.get("lane", seq["stream"])
    count = f"{'at least ' if truncated else ''}{seq['repeats']:,}"
    evidence = f"{' → '.join(names)} ran {count} times on stream {lane}."
    if seq["kind"] == "epilogue":
        title = "Fuse the output operation"
        change = (
            "If the next operation consumes this output directly, test a supported fused "
            "epilogue that applies it before writing the result to GPU memory."
        )
    else:
        title = "Test operator fusion"
        change = (
            "If each output feeds only the next operation, compile this block with torch.compile "
            "or combine the element-wise work in one kernel."
        )
    return Experiment(
        "fusion",
        title,
        evidence,
        change,
        "pipeline",
        "Confirm data flow and compatible shapes. Check outputs, kernel count, memory traffic "
        "and full step time after warmup.",
        operations=names,
        measurements={k: v for k, v in seq.items() if k != "kernels"} | {"lower_bound": truncated},
    )


def _transfer(row: Result) -> Experiment | None:
    direction, n, size = row.get("direction"), row.get("events"), row.get("bytes")
    if (
        direction not in ("Host-to-Device", "Device-to-Host", "HtoD", "DtoH")
        or type(n) is not int
        or n < _MIN_COPIES
        or type(size) is not int
        or size < n * _MIN_COPY_BYTES
    ):
        return None
    upload = direction in ("Host-to-Device", "HtoD")
    route = "CPU → GPU" if upload else "GPU → CPU"
    amount = f"{size / _MIB:,.2f} MiB" if size >= _MIB else f"{size / 1024:,.1f} KiB"
    return Experiment(
        "preprocess" if upload else "postprocess",
        "Check for input expansion on the CPU" if upload else "Check for unused outputs",
        f"{n:,} {route} transfers moved {amount} in total.",
        (
            "If the CPU expands inputs, upload the compact batch first. Combine conversion "
            "and normalization in one GPU pass."
            if upload
            else "If the CPU discards most outputs, run argmax, top-k or filtering on the GPU. "
            "Download only the selected results."
        ),
        "pipeline",
        "Confirm the CPU stage in a model profile. Compare output values, transferred bytes "
        "and end-to-end latency including copies.",
        operations=("CPU", "GPU") if upload else ("GPU", "CPU"),
        measurements={"direction": direction, "events": n, "bytes": size},
    )


def pipeline_experiments(data: Result) -> list[Experiment]:
    """Only make conditional suggestions for repeated, observed work."""
    patterns = data.get("timeline", {}).get("patterns")
    if not patterns or not data["kernels"]:
        return []
    transfers = data.get("memory_transfers", {}).get("copies", [])
    copies = {tip.kind: tip for row in transfers if (tip := _transfer(row))}
    truncated = bool(patterns.get("sequence_limit_reached"))
    fusions = [_fusion(seq, truncated=truncated) for seq in patterns.get("fusion_candidates", [])]
    return [tip for tip in (copies.get("preprocess"), *fusions, copies.get("postprocess")) if tip]
