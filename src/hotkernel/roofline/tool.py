"""The roofline tool: the active device's or a named card's rates, its calibration, the floors."""

from __future__ import annotations

from typing import Any

from hotkernel.device import calibration, info, specs
from hotkernel.device.arch import cuda_arch
from hotkernel.roofline import floors


def roofline(  # noqa: PLR0913 -- each parameter is an MCP tool argument
    gpu: str = "",
    flops: float | None = None,
    bytes: float | None = None,  # noqa: A002 -- the MCP argument name
    *,
    dtype: str = "bf16",
    measured_mem_gbs: float | None = None,
    arch: str = "",
    peak_tflops: float | None = None,
    mem_gbs: float | None = None,
    read_bytes: float | None = None,
    write_bytes: float | None = None,
) -> dict[str, Any]:
    """Estimate time from work and traffic on the active CUDA device.

    Pass the kernel's flops and bytes moved (bench()/verify() return them as roofline_inputs:
    min_bytes is bytes, and read_bytes + write_bytes split it when the target states them) to
    get the bound, the attainable TFLOPS and attainable_ms. Rates come from peak_tflops (for
    dtype) and mem_gbs when passed, else the spec sheet for known cards, else the device
    attributes (bandwidth and FP32). After calibrate() has run on the active device, its
    bandwidths and library GEMM TFLOPS give attainable_ms_measured, the measured reference a
    kernel can realistically get within 10% of: traffic takes the shorter of read_bytes /
    read_gbs + write_bytes / write_gbs and bytes / copy_gbs (a pure read or write its own rate;
    sources names the rate used), or bytes / copy_gbs without the split. It is not a hard floor (a
    tuned kernel can beat the library GEMM, and without the split a read-heavy kernel can stream
    faster than a copy); measured_mem_gbs overrides the measured bandwidth. `sources` says where
    each number came from. For offline estimates pass a GPU name or arch such as 'sm_89' or
    '12.1'; an SM identifies an instruction set, not a model's peaks. dtype: fp64 | fp32 | tf32
    | fp16 | bf16 | fp8 | mxfp8 | fp6 | mxfp6 | nvfp4 | mxfp4 | int8 | int4. `precisions` gives
    every type the device runs, with its peak, its source and, for the given flops and bytes,
    the floors and attainable_ms the same work would have in it (traffic scaled by element
    width, block scales included): what lowering the precision could win.
    """
    gpu_arch = cuda_arch(gpu)
    sm = cuda_arch(arch) if arch else gpu_arch
    if arch and sm is None:
        return {"error": f"Invalid CUDA architecture {arch!r}. Use 'sm_89' or '8.9'."}
    if gpu_arch is not None:
        if sm != gpu_arch:
            return {"error": f"Conflicting CUDA architectures: {sm} and {gpu_arch}"}
        gpu = ""
    device = None
    if not gpu and sm is None:
        device = info.workload_device()
        if "error" in device:
            return device
        gpu, sm = str(device["name"]), device.get("sm")
    measured, cache_file = calibration.cached_calibration(device)
    try:
        out = floors.estimate(
            specs.lookup(gpu),
            flops,
            bytes,
            dtype,
            measured_mem_gbs,
            gpu=gpu or None,
            sm=sm,
            peak_tflops=peak_tflops,
            mem_gbs=mem_gbs,
            derived=device and device.get("derived_peaks"),
            measured=measured,
            read_bytes=read_bytes,
            write_bytes=write_bytes,
        )
    except ValueError as e:
        return {"error": str(e)}
    if measured is not None:
        out["calibration_file"] = str(cache_file)
    return out
