"""Roofline arithmetic: ridge point, floors, bound and attainable time, per number type."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from hotkernel.device import arch, calibration, driver

if TYPE_CHECKING:
    from hotkernel.device.specs import GpuSpec


def _positive_rate(value: float | str) -> float:
    """Parse a rate and reject zero, negative and non-finite values."""
    rate = float(value)
    if not math.isfinite(rate) or rate <= 0:
        msg = "expected a positive finite rate"
        raise ValueError(msg)
    return rate


def _floors(
    peak: float | None, mem: float | None, flops: float | None, bytes_: float | None
) -> dict[str, Any]:
    """Ridge, floors and bound for one pair of rates; whatever needs a missing one is left out."""
    out: dict[str, Any] = {}
    if driver.nonzero(peak) and driver.nonzero(mem):
        out["ridge_arithmetic_intensity_flop_per_byte"] = round(peak * 1e3 / mem, 2)
    if flops is not None and driver.nonzero(peak):
        out["compute_floor_ms"] = round(flops / (peak * 1e9), 5)
    if bytes_ is not None and driver.nonzero(mem):
        out["memory_floor_ms"] = round(bytes_ / (mem * 1e6), 5)
    if flops is not None and bytes_ is not None and driver.nonzero(peak) and driver.nonzero(mem):
        ai = flops / bytes_
        out["bound"] = "memory" if ai * mem < peak * 1e3 else "compute"
        out["attainable_tflops"] = round(min(peak, ai * mem / 1e3), 2)
        # The time this work and traffic take at these rates: the paper bound with spec or
        # device-attribute rates, a reference a kernel can beat with calibrate()'s measured
        # rates. Within 10% of the measured one is the loop's stop condition.
        out["attainable_ms"] = max(out["compute_floor_ms"], out["memory_floor_ms"])
    return out


def _check(  # noqa: PLR0913 -- estimate() hands over the work and its traffic split
    spec: GpuSpec | None,
    sm: str | None,
    dtype: str,
    flops: float | None,
    bytes_: float | None,
    *,
    split: tuple[float | None, float | None],
) -> None:
    if dtype not in arch.BITS:
        msg = f"unknown roofline dtype: {dtype}; use one of {', '.join(arch.BITS)}"
        raise ValueError(msg)
    if spec and sm is not None and sm.rstrip("af") != spec.sm:
        msg = f"{spec.name} uses {spec.sm}, incompatible with {sm}"
        raise ValueError(msg)
    if flops is not None and (not math.isfinite(flops) or flops < 0):
        msg = "flops must be finite and nonnegative"
        raise ValueError(msg)
    if bytes_ is not None and (not math.isfinite(bytes_) or bytes_ <= 0):
        msg = "bytes must be finite and positive"
        raise ValueError(msg)
    if split == (None, None):
        return
    read, write = split
    if (
        read is None
        or write is None
        or not all(math.isfinite(b) and b >= 0 for b in (read, write))
        or read + write <= 0
    ):
        msg = "pass both read_bytes and write_bytes: finite, nonnegative, not both zero"
        raise ValueError(msg)
    if bytes_ is not None and not math.isclose(read + write, bytes_):
        msg = f"read_bytes + write_bytes = {read + write:g}, but bytes = {bytes_:g}"
        raise ValueError(msg)


def _precisions(  # noqa: PLR0913 -- estimate() hands over its resolved rates and the work
    spec: GpuSpec | None,
    dtype: str,
    *,
    flops: float | None,
    bytes_: float | None,
    peaks: dict[str, tuple[float | None, str | None]],
    mem: tuple[float | None, str | None],
) -> dict[str, Any]:
    """Peak and floors of every type the device runs, for the same work in each type."""
    rows = {}
    for name, (peak, source) in peaks.items():
        row: dict[str, Any] = {"bits": arch.BITS[name], "peak_tflops": peak, "source": source}
        if spec and name in spec.tensor_tflops:
            # Kept beside a measured peak too: GeForce doubles fp16 and fp8 with fp16 accumulate.
            row["spec_by_accumulate"] = spec.tensor_tflops[name]
        traffic = None if bytes_ is None else bytes_ * arch.BITS[name] / arch.BITS[dtype]
        floors = _floors(peak, mem[0], flops, traffic)
        row.update(
            {
                k: floors[k]
                for k in ("compute_floor_ms", "memory_floor_ms", "attainable_ms")
                if k in floors
            }
        )
        rows[name] = row
    return {
        "assumption": (
            f"the same work in each type, with all traffic scaled by its bits relative to {dtype} "
            f"({arch.BITS[dtype]:g}); block scales count: nvfp4 = 4 bits + one e4m3 per 16 = 4.5, "
            "mx* = one e8m0 per 32 on top; peak: manual for the dtype, else measured, else spec"
        ),
        "mem_gbs": mem[0],
        "mem_source": mem[1],
        "types": rows,
    }


def estimate(  # noqa: PLR0913 -- every rate has its own source; callers name each one
    spec: GpuSpec | None,
    flops: float | None = None,
    bytes_: float | None = None,
    dtype: str = "bf16",
    measured_mem_gbs: float | None = None,
    *,
    gpu: str | None = None,
    sm: str | None = None,
    peak_tflops: float | None = None,
    mem_gbs: float | None = None,
    derived: dict[str, Any] | None = None,
    measured: dict[str, Any] | None = None,
    read_bytes: float | None = None,
    write_bytes: float | None = None,
) -> dict[str, Any]:
    """Return the ridge point and, if flops/bytes are given, where a kernel sits.

    arithmetic intensity (AI) = flops / bytes. Below the ridge the kernel is memory bound,
    above it compute bound. attainable = min(peak_compute, AI * bandwidth). Each rate comes
    from the first source that has it, and `sources` names it: peak_tflops / mem_gbs passed
    by hand (manual), the spec sheet when the card is in SPECS (spec), then derived_peaks()
    (derived: bandwidth and FP32 only). measured is a calibrate() result, what read-only,
    write-only and copy kernels on the SMs and a large library (cuBLAS) GEMM reach on this
    device under the repo's timer. With read_bytes and write_bytes (they sum to bytes, which
    may then be left out) the measured traffic time is the shorter of read_bytes / read_gbs +
    write_bytes / write_gbs and bytes / copy_gbs (a pure read or write takes its own rate),
    else bytes / copy_gbs; sources["mem_gbs_measured"] names the rate used, and
    measured_mem_gbs (manual) overrides it. GDDR parts
    stream at 80-90% of the spec sheet, so the *_measured times are the realistic reference to
    get within 10% of. They are measured references, not hard floors: a tuned kernel can beat
    the library GEMM, and with bytes alone a read-heavy kernel can stream faster than a copy.

    When the SM is in TENSOR_TYPES, `precisions` repeats the floors for fp32 and every type
    its tensor cores take, as if the same work ran in that type: what a lower precision could
    win, before anyone checks whether the result still passes.
    """
    _check(spec, sm, dtype, flops, bytes_, split=(read_bytes, write_bytes))
    if bytes_ is None and read_bytes is not None and write_bytes is not None:
        bytes_ = read_bytes + write_bytes
    derived, measured = derived or {}, measured or {}
    reference_rate, reference_kind = calibration.reference_gbs(
        measured, read_bytes, write_bytes
    ) or (None, "")
    options = {
        "peak_tflops": (
            ("manual", peak_tflops),
            ("spec", spec.peak(dtype) if spec else None),
            ("derived", derived.get("fp32_tflops") if dtype == "fp32" else None),
        ),
        "mem_gbs": (
            ("manual", mem_gbs),
            ("spec", spec.mem_gbs if spec else None),
            ("derived", derived.get("mem_gbs")),
        ),
        "peak_tflops_measured": (("measured", measured.get(f"{dtype}_tflops")),),
        "mem_gbs_measured": (
            ("manual", measured_mem_gbs),
            (f"measured {reference_kind}", reference_rate),
        ),
    }
    rates: dict[str, float | None] = {}
    sources: dict[str, str | None] = {}
    for key, choices in options.items():
        source, value = next(((s, v) for s, v in choices if v is not None), (None, None))
        rates[key] = _positive_rate(value) if source == "manual" and value is not None else value
        sources[key] = source
    peak, mem = rates["peak_tflops"], rates["mem_gbs"]
    sm = sm or (spec.sm if spec else None)
    types = arch.tensor_types(sm)
    if peak is None and types is not None and dtype != "fp32" and dtype not in types:
        msg = f"{sm} has no {dtype} tensor cores; it runs {', '.join(types)}"
        raise ValueError(msg)
    out: dict[str, Any] = {
        "gpu": spec.name if spec else gpu,
        "sm": sm,
        "dtype": dtype,
        "peak_tflops": peak,
        "mem_gbs": mem,
    }
    if spec and "spec" in (sources["peak_tflops"], sources["mem_gbs"]):
        out["source"] = spec.source
    missing = [key for key in ("peak_tflops", "mem_gbs") if out[key] is None]
    if missing:
        out["missing_peaks"] = missing
    if flops is not None and bytes_ is not None:
        out["kernel_arithmetic_intensity"] = round(flops / bytes_, 3)
    out.update(_floors(peak, mem, flops, bytes_))
    peak_m, mem_m = rates["peak_tflops_measured"], rates["mem_gbs_measured"]
    if driver.nonzero(peak_m) or driver.nonzero(mem_m):
        sources["peak_tflops_measured"] = sources["peak_tflops_measured"] or sources["peak_tflops"]
        sources["mem_gbs_measured"] = sources["mem_gbs_measured"] or sources["mem_gbs"]
        shown = mem_m or mem
        out.update(
            {
                "peak_tflops_measured": peak_m or peak,
                "mem_gbs_measured": None if shown is None else round(shown, 1),
            }
        )
        out.update(
            {
                f"{k}_measured": v
                for k, v in _floors(peak_m or peak, mem_m or mem, flops, bytes_).items()
            }
        )
        out["measured_note"] = (
            "*_measured: the time at the rates calibrate() measured under the repo's timer: "
            "with read_bytes and write_bytes, the shorter of read_bytes at the read rate plus "
            "write_bytes at the write rate and all bytes at the copy rate (a pure read or write "
            "at its own rate), else all bytes at the copy rate; sources names the one used. "
            "Compute at a large library GEMM. A measured reference to get within 10% of, not a "
            "hard floor: a tuned kernel can beat the library GEMM, and with bytes alone a "
            "read-heavy kernel can stream faster than a copy"
        )
    else:
        del sources["peak_tflops_measured"], sources["mem_gbs_measured"]
    gaps = [
        (what, m)
        for what, t, m in ((f"{dtype} peak", peak, peak_m), ("memory bandwidth", mem, mem_m))
        if not driver.nonzero(t)
    ]
    if gaps:
        out["note"] = (
            f"no {' and no '.join(what for what, _ in gaps)} for this device from the arguments, "
            "the spec table or its device attributes (tensor-core rates differ between cards "
            "with the same SM; integrated GPUs report their memory clock differently), so the "
            "floors that need it are left out. "
            + (
                "The *_measured fields fill the gap from calibrate()."
                if all(m for _, m in gaps)
                else "Run calibrate() on the device, or pass the rate by hand."
            )
        )
    if types is not None:
        manual = peak if sources["peak_tflops"] == "manual" else None
        peaks: dict[str, tuple[float | None, str | None]] = {
            name: next(
                (
                    (rate, source)
                    for source, rate in (
                        ("manual", manual if name == dtype else None),
                        ("measured", measured.get(f"{name}_tflops")),
                        ("spec", spec.peak(name) if spec else None),
                        ("derived", derived.get("fp32_tflops") if name == "fp32" else None),
                    )
                    if rate is not None
                ),
                (None, None),
            )
            for name in arch.BITS
            if name == "fp32" or name in types
        }
        bandwidth = (
            (mem_m, sources.get("mem_gbs_measured"))
            if driver.nonzero(mem_m)
            else (mem, sources["mem_gbs"])
        )
        out["precisions"] = _precisions(
            spec, dtype, flops=flops, bytes_=bytes_, peaks=peaks, mem=bandwidth
        )
    out["sources"] = sources
    return out
