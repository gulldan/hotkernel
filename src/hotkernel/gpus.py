"""Roofline peaks for NVIDIA GPUs: spec sheets, device attributes and measurements.

SPECS holds spec-sheet numbers for a few cards; every one must be traceable to a vendor
document. For any other card, device_facts() reads the driver and derived_peaks() turns the
attributes into theoretical bandwidth and FP32 peaks; tensor-core peaks come from calibrate().
TENSOR_TYPES lists the tensor-core input types of each CUDA architecture. Where a sheet lists
FP16 and FP32 accumulate, roofline() uses the FP32-accumulate peak: GeForce halves tensor
throughput when accumulating in FP32 (NVIDIA RTX Blackwell whitepaper, Appendix A), which is
what training and most inference kernels actually use.

Fields:
  tensor_tflops dense tensor-core peak per type and accumulate type, TFLOPS (TOPS for int8/int4)
  fp32_tflops   CUDA-core FP32 TFLOPS
  mem_gbs       memory bandwidth, GB/s
  mem_gb        memory size, GB
  smem_kb_block max shared memory per block, KB
  tdp_w         board power, W
  source        URL of the document the numbers come from
"""

from __future__ import annotations

import ctypes
import math
import re
import sys
from dataclasses import asdict, dataclass
from typing import Any, TypeGuard


@dataclass(frozen=True)
class GpuSpec:
    """Spec-sheet peaks of one card, with the document they come from."""

    name: str
    arch: str
    sm: str
    tensor_tflops: dict[str, dict[str, float]]
    fp32_tflops: float
    mem_gbs: float
    mem_gb: float
    smem_kb_block: int
    tdp_w: int
    source: str

    def as_dict(self) -> dict[str, Any]:
        """Return the spec as a JSON-ready dict."""
        return asdict(self)

    def peak(self, dtype: str) -> float | None:
        """Dense peak for dtype; the slower accumulate where the sheet lists two."""
        if dtype == "fp32":
            return self.fp32_tflops
        by_accumulate = self.tensor_tflops.get(dtype)
        return None if by_accumulate is None else min(by_accumulate.values())


_BLACKWELL_WP = (
    "https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/"
    "nvidia-rtx-blackwell-gpu-architecture.pdf"
)
_ADA_WP = "https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf"
_AMPERE_WP = "https://images.nvidia.com/aem-dam/en-zz/Solutions/geforce/ampere/pdf/NVIDIA-ampere-GA102-GPU-Architecture-Whitepaper-V1.pdf"
_H100_DS = "https://www.nvidia.com/en-us/data-center/h100/"  # spec table; datasheet PDF is gated

# Verified 2026-10-14 against the cited documents and re-read 2026-11-28 for every tensor row
# (page numbers are of the PDF as published; the second number of each pair is with sparsity
# and is not used):
#   rtx5090  Blackwell whitepaper, Appendix A, Table 3 (pp. 46-47): FP32 104.8; FP4 Tensor with
#            FP32 accumulate 1676/3352; FP8 Tensor FP16-acc 838/1676, FP32-acc 419/838; FP16
#            Tensor FP16-acc 419/838, FP32-acc 209.5/419; BF16 Tensor FP32-acc 209.5/419; TF32
#            Tensor 104.8/209.5; INT8 Tensor 838/1676 TOPS; 1792 GB/s; 32 GB GDDR7; TGP 575 W.
#            "FP4" is the block-scaled e2m1 MMA (mma .kind::mxf4 and .kind::mxf4nvf4, which CUTLASS
#            lists at the same rate), so it is the peak of both nvfp4 and mxfp4. The table has no
#            FP6, MXFP8, INT4 or FP64 Tensor row: those stay unset.
#            https://docs.nvidia.com/cutlass/latest/media/docs/cpp/blackwell_functionality.html
#   rtx4090  Ada whitepaper, Appendix A, Table 2 (pp. 29-30): FP32 82.6; FP8 Tensor FP16-acc
#            660.6/1321.2, FP32-acc 330.3/660.6; FP16 Tensor FP16-acc 330.3/660.6, FP32-acc
#            165.2/330.4; BF16 Tensor FP32-acc 165.2/330.4; TF32 Tensor 82.6/165.2; INT8 Tensor
#            660.6/1321.2 TOPS; INT4 Tensor 1321.2/2642.4 TOPS; 1008 GB/s; 24 GB; TGP 450 W.
#   rtx3090  Ampere GA102 whitepaper, Appendix A, Table 9 (pp. 44-45): FP32 35.6; FP16 Tensor
#            FP16-acc 142/284, FP32-acc 71/142; BF16 Tensor FP32-acc 71/142; TF32 Tensor 35.6/71;
#            INT8 Tensor 284/568 TOPS; INT4 Tensor 568/1136 TOPS; no FP8; 936 GB/s; 24 GB;
#            TGP 350 W.
#   h100sxm  nvidia.com/en-us/data-center/h100 spec table, H100 SXM column: FP64 Tensor Core 67
#            (no sparsity mark); "with sparsity" rows halved: TF32 989 -> 494.5, BF16 and FP16
#            1979 -> 989.5, FP8 3958 -> 1979, INT8 3958 -> 1979 TOPS; FP32 67; 3.35 TB/s; 80 GB;
#            TDP up to 700 W. The page does not say which accumulate FP16 and FP8 use; TF32,
#            BF16, FP64 and INT8 have one accumulate type in the PTX ISA (fp32, fp32, fp64, s32).
#   smem_kb_block is the opt-in maximum dynamic shared memory per block from the CUDA C
#            Programming Guide table "Technical Specifications per Compute Capability" (99 KB
#            for cc 8.6/8.9/12.0, 227 KB for cc 9.0). The 12.0 value was also measured on an
#            RTX 5090: torch.cuda.get_device_properties(0).shared_memory_per_block_optin = 101376 B.
SPECS: dict[str, GpuSpec] = {
    "rtx5090": GpuSpec(
        name="NVIDIA GeForce RTX 5090",
        arch="Blackwell (GB202)",
        sm="sm_120",
        tensor_tflops={
            "tf32": {"fp32": 104.8},
            "fp16": {"fp32": 209.5, "fp16": 419.0},
            "bf16": {"fp32": 209.5},
            "fp8": {"fp32": 419.0, "fp16": 838.0},
            "nvfp4": {"fp32": 1676.0},
            "mxfp4": {"fp32": 1676.0},
            "int8": {"s32": 838.0},
        },
        fp32_tflops=104.8,
        mem_gbs=1792.0,
        mem_gb=32.0,
        smem_kb_block=99,
        tdp_w=575,
        source=_BLACKWELL_WP,
    ),
    "rtx4090": GpuSpec(
        name="NVIDIA GeForce RTX 4090",
        arch="Ada (AD102)",
        sm="sm_89",
        tensor_tflops={
            "tf32": {"fp32": 82.6},
            "fp16": {"fp32": 165.2, "fp16": 330.3},
            "bf16": {"fp32": 165.2},
            "fp8": {"fp32": 330.3, "fp16": 660.6},
            "int8": {"s32": 660.6},
            "int4": {"s32": 1321.2},
        },
        fp32_tflops=82.6,
        mem_gbs=1008.0,
        mem_gb=24.0,
        smem_kb_block=99,
        tdp_w=450,
        source=_ADA_WP,
    ),
    "rtx3090": GpuSpec(
        name="NVIDIA GeForce RTX 3090",
        arch="Ampere (GA102)",
        sm="sm_86",
        tensor_tflops={
            "tf32": {"fp32": 35.6},
            "fp16": {"fp32": 71.0, "fp16": 142.0},
            "bf16": {"fp32": 71.0},
            "int8": {"s32": 284.0},
            "int4": {"s32": 568.0},
        },
        fp32_tflops=35.6,
        mem_gbs=936.0,
        mem_gb=24.0,
        smem_kb_block=99,
        tdp_w=350,
        source=_AMPERE_WP,
    ),
    "h100sxm": GpuSpec(
        name="NVIDIA H100 SXM",
        arch="Hopper (GH100)",
        sm="sm_90",
        tensor_tflops={
            "fp64": {"fp64": 67.0},
            "tf32": {"fp32": 494.5},
            "fp16": {"unstated": 989.5},
            "bf16": {"fp32": 989.5},
            "fp8": {"unstated": 1979.0},
            "int8": {"s32": 1979.0},
        },
        fp32_tflops=67.0,
        mem_gbs=3350.0,
        mem_gb=80.0,
        smem_kb_block=227,
        tdp_w=700,
        source=_H100_DS,
    ),
}

_ALIASES = {
    "nvidia geforce rtx 5090": "rtx5090",
    "geforce rtx 5090": "rtx5090",
    "rtx 5090": "rtx5090",
    "5090": "rtx5090",
    "nvidia geforce rtx 4090": "rtx4090",
    "rtx 4090": "rtx4090",
    "4090": "rtx4090",
    "nvidia geforce rtx 3090": "rtx3090",
    "rtx 3090": "rtx3090",
    "3090": "rtx3090",
    "nvidia h100 80gb hbm3": "h100sxm",
    "h100": "h100sxm",
}


def lookup(name_or_key: str) -> GpuSpec | None:
    """Return the spec for a card name, alias or SPECS key, or None if the card is unknown."""
    key = name_or_key.strip().lower()
    key = _ALIASES.get(key, key.replace(" ", ""))
    return SPECS.get(key)


# Bits one element moves through memory, block scales included: nvfp4 is e2m1 plus one e4m3
# scale per 16 elements, the MX formats one e8m0 scale per 32; tf32 lives in 32-bit words.
BITS = {
    "fp64": 64,
    "fp32": 32,
    "tf32": 32,
    "fp16": 16,
    "bf16": 16,
    "fp8": 8,
    "mxfp8": 8 + 8 / 32,
    "fp6": 6,
    "mxfp6": 6 + 8 / 32,
    "nvfp4": 4 + 8 / 16,
    "mxfp4": 4 + 8 / 32,
    "int8": 8,
    "int4": 4,
}

# Tensor-core input types of each architecture and the accumulate types its MMA instructions
# take. Read 2026-11-28 from the PTX ISA 9.5 Target ISA Notes of mma, wgmma.mma_async and
# tcgen05.mma, then checked with ptxas 13.4 per target: where an instruction still assembles
# but ptxas emits other SASS, the type is left out.
#   https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma
#   https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-operation-wgmma-mma-async
#   https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-mma-instructions-mma
# and the architecture families (sm_120f covers sm_121) in the .target directive:
#   https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#ptx-module-directives-target
# sm_75      mma f16, s8/u8, s4/u4: "INT8, INT4 and binary 1-bit precisions added in the Turing
#            Tensor Core" (Ampere GA102 whitepaper, p. 26).
# sm_80      adds tf32, bf16 and f64 (DMMA).
# sm_86/87   sm_80's instructions, but "GA10x GPUs do not include Tensor Core acceleration for
#            double-precision (FP64)" (same page). Orin (sm_87) is assumed to match; no source read.
# sm_89      adds e4m3/e5m2 (QMMA). AD102 runs FP64 Tensor Core code on two FP64 cores per SM
#            (Ada whitepaper, p. 7), so no fp64.
# sm_90      wgmma takes f16, bf16, tf32, e4m3/e5m2 and s8/u8; f64 through mma. "The FP8, FP16,
#            BF16, TF32, FP64, and INT8 MMA data types are supported"
#            (https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/). FP8 wgmma
#            with an f32 accumulator adds "at higher than half precision but lower than single
#            precision" (PTX ISA). Hopper dropped INT4: mma .s4 still assembles, but ptxas
#            unpacks it into two IMMA.16832.S8 on sm_90a and on every later target below.
# sm_100     tcgen05 kinds f16, tf32, f8f6f4 (e4m3, e5m2, e3m2, e2m3), mxf8f6f4, mxf4, mxf4nvf4
#            and i8; f64 through mma (DMMA).
# sm_103     tcgen05 without .kind::i8 (only sm_100a and sm_101a/sm_110a have it; ptxas rejects
#            it for sm_103a). HGX B300 lists INT8 3 POPS and FP64 10 TFLOPS against 72 POPS and
#            296 TFLOPS for HGX B200 (https://www.nvidia.com/en-us/data-center/hgx/), so int8
#            and fp64 are left out.
# sm_120/121 mma .kind::f8f6f4, ::mxf8f6f4, ::mxf4 and ::mxf4nvf4 (sm_120a/sm_121a, sm_120f
#            family), e4m3/e5m2 and s8. RTX Blackwell has only "a very minimal number of FP64
#            Tensor Cores ... for program correctness" (Blackwell whitepaper, p. 8), so no fp64;
#            GB10 (sm_121) is assumed to match.
# nvfp4 is e2m1 with e4m3 scales per 16 (mxf4nvf4 .scale_vec::4X), mxfp4 e2m1 with e8m0 per 32
# (mxf4 or mxf4nvf4 .scale_vec::2X), mxfp8/mxfp6 e4m3/e5m2 or e3m2/e2m3 with e8m0 per 32
# (mxf8f6f4); every block-scaled kind accumulates in fp32. Unscaled e2m1 (f8f6f4) is not listed.
_MMA = {"fp16": ("fp16", "fp32"), "bf16": ("fp32",), "tf32": ("fp32",)}
_FP8 = {"fp8": ("fp16", "fp32")}
_BLOCK = {
    "mxfp8": ("fp32",),
    "fp6": ("fp16", "fp32"),
    "mxfp6": ("fp32",),
    "nvfp4": ("fp32",),
    "mxfp4": ("fp32",),
}
_INT8, _INT4, _FP64 = {"int8": ("s32",)}, {"int4": ("s32",)}, {"fp64": ("fp64",)}
TENSOR_TYPES: dict[str, dict[str, tuple[str, ...]]] = {
    "sm_75": {"fp16": ("fp16", "fp32"), **_INT8, **_INT4},
    "sm_80": {**_FP64, **_MMA, **_INT8, **_INT4},
    "sm_86": {**_MMA, **_INT8, **_INT4},
    "sm_87": {**_MMA, **_INT8, **_INT4},
    "sm_89": {**_MMA, **_FP8, **_INT8, **_INT4},
    "sm_90": {**_FP64, **_MMA, **_FP8, **_INT8},
    "sm_100": {**_FP64, **_MMA, **_FP8, **_BLOCK, **_INT8},
    "sm_103": {**_MMA, **_FP8, **_BLOCK},
    "sm_120": {**_MMA, **_FP8, **_BLOCK, **_INT8},
    "sm_121": {**_MMA, **_FP8, **_BLOCK, **_INT8},
}


def tensor_types(sm: str | None) -> dict[str, tuple[str, ...]] | None:
    """Tensor-core input types of an SM target and their accumulate types, widest first."""
    types = TENSOR_TYPES.get((sm or "").rstrip("af"))
    return None if types is None else {t: types[t] for t in BITS if t in types}


def cuda_arch(value: str) -> str | None:
    """Canonical CUDA target from a driver compute capability or an explicit SM target."""
    value = value.strip().lower()
    if re.fullmatch(r"[1-9]\d*\.\d", value):
        return "sm_" + value.replace(".", "")
    if re.fullmatch(r"sm_[1-9]\d+[af]?", value):
        return value
    return None


def positive_rate(value: float | str) -> float:
    """Parse a rate and reject zero, negative and non-finite values."""
    rate = float(value)
    if not math.isfinite(rate) or rate <= 0:
        msg = "expected a positive finite rate"
        raise ValueError(msg)
    return rate


# CUdevice_attribute values from cuda.h.
_ATTRIBUTES = {
    "clock_khz": 13,
    "sms": 16,
    "integrated": 18,
    "memory_clock_khz": 36,
    "bus_width_bits": 37,
    "l2_bytes": 38,
}

# FP32 add/multiply/multiply-add results per clock per SM, the "32-bit floating-point add,
# multiply, multiply-add" row of "Throughput of Native Arithmetic Instructions", read
# 2026-11-28 from the CUDA C++ Best Practices Guide 13.5, where CUDA 13 moved the table: 64
# for 7.5 and 8.0, 128 for 8.6 to 12.1.
#   https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#throughput-of-native-arithmetic-instructions
# And from the CUDA C++ Programming Guide 12.9: 128 for 5.x, 64 for 6.0, 128 for 6.1 and 6.2,
# 64 for 7.x and 8.0, 128 for 8.6 to 12.0.
#   https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html#arithmetic-instructions
_FP32_PER_CLOCK = {
    "sm_50": 128,
    "sm_52": 128,
    "sm_53": 128,
    "sm_60": 64,
    "sm_61": 128,
    "sm_62": 128,
    "sm_70": 64,
    "sm_72": 64,
    "sm_75": 64,
    "sm_80": 64,
    "sm_86": 128,
    "sm_89": 128,
    "sm_90": 128,
    "sm_100": 128,
    "sm_103": 128,
    "sm_120": 128,
    "sm_121": 128,
}


def _nonzero(value: float | None) -> TypeGuard[float]:
    """Tell whether a rate or a driver attribute is known: None and 0 both mean unknown."""
    return value is not None and value != 0


def device_facts() -> list[dict[str, Any]]:
    """Read each CUDA device's rates from the driver API; gpu_info() joins them by UUID.

    Returns [] without a driver. An attribute the driver reports as 0 comes back as None.
    """
    try:
        cuda = ctypes.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")
    except OSError:
        return []
    count = ctypes.c_int()
    if cuda.cuInit(0) or cuda.cuDeviceGetCount(ctypes.byref(count)):
        return []
    facts = []
    for ordinal in range(count.value):
        device, uuid = ctypes.c_int(), ctypes.create_string_buffer(16)
        if cuda.cuDeviceGet(ctypes.byref(device), ordinal) or cuda.cuDeviceGetUuid(uuid, device):
            continue
        attr = {}
        for key, code in _ATTRIBUTES.items():
            value = ctypes.c_int()
            failed = cuda.cuDeviceGetAttribute(ctypes.byref(value), code, device)
            attr[key] = None if failed else value.value
        h = uuid.raw.hex()
        facts.append(
            {
                "uuid": f"GPU-{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:]}",
                "sms": attr["sms"] or None,
                "clock_mhz": attr["clock_khz"] / 1000 if _nonzero(attr["clock_khz"]) else None,
                "memory_clock_mhz": (
                    attr["memory_clock_khz"] / 1000 if _nonzero(attr["memory_clock_khz"]) else None
                ),
                "bus_width_bits": attr["bus_width_bits"] or None,
                "l2_bytes": attr["l2_bytes"] or None,
                "integrated": bool(attr["integrated"]),
            }
        )
    return facts


def derived_peaks(facts: dict[str, Any]) -> dict[str, Any]:
    """Return the theoretical peaks that follow from device_facts() and the device's sm.

    DRAM bandwidth is two transfers per memory clock over the bus; CUDA-core FP32 is one FMA
    (two flops) per result per clock. No bandwidth for an integrated GPU: the GB10 driver
    reports its LPDDR5X-8533 transfer rate (8533 MHz, 256 bit) as the memory clock, so the
    formula gives 546 GB/s for a 273 GB/s part. calibrate() measures it instead.
    """
    sms, clock, mem, bus = (
        facts.get(k) for k in ("sms", "clock_mhz", "memory_clock_mhz", "bus_width_bits")
    )
    if facts.get("integrated"):
        mem = None
    per_clock = _FP32_PER_CLOCK.get(facts.get("sm", ""))
    fp32 = (
        sms * per_clock * 2 * clock / 1e6
        if _nonzero(sms) and _nonzero(per_clock) and _nonzero(clock)
        else None
    )
    return {
        "mem_gbs": round(2 * mem * bus / 8 / 1e3, 1) if mem and bus else None,
        "fp32_tflops": round(fp32, 1) if _nonzero(fp32) else None,
    }


def _floors(
    peak: float | None, mem: float | None, flops: float | None, bytes_: float | None
) -> dict[str, Any]:
    """Ridge, floors and bound for one pair of rates; whatever needs a missing one is left out."""
    out: dict[str, Any] = {}
    if _nonzero(peak) and _nonzero(mem):
        out["ridge_arithmetic_intensity_flop_per_byte"] = round(peak * 1e3 / mem, 2)
    if flops is not None and _nonzero(peak):
        out["compute_floor_ms"] = round(flops / (peak * 1e9), 5)
    if bytes_ is not None and _nonzero(mem):
        out["memory_floor_ms"] = round(bytes_ / (mem * 1e6), 5)
    if flops is not None and bytes_ is not None and _nonzero(peak) and _nonzero(mem):
        ai = flops / bytes_
        out["bound"] = "memory" if ai * mem < peak * 1e3 else "compute"
        out["attainable_tflops"] = round(min(peak, ai * mem / 1e3), 2)
        # What the loop compares against: the best possible time for this traffic and work
        # on this device. Within 10% of it is the stop condition.
        out["attainable_ms"] = max(out["compute_floor_ms"], out["memory_floor_ms"])
    return out


def _check(
    spec: GpuSpec | None, sm: str | None, dtype: str, flops: float | None, bytes_: float | None
) -> None:
    if dtype not in BITS:
        msg = f"unknown roofline dtype: {dtype}; use one of {', '.join(BITS)}"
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


def _precisions(  # noqa: PLR0913 -- roofline() hands over its resolved rates and the work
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
        row: dict[str, Any] = {"bits": BITS[name], "peak_tflops": peak, "source": source}
        if spec and name in spec.tensor_tflops:
            # Kept beside a measured peak too: GeForce doubles fp16 and fp8 with fp16 accumulate.
            row["spec_by_accumulate"] = spec.tensor_tflops[name]
        traffic = None if bytes_ is None else bytes_ * BITS[name] / BITS[dtype]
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
            f"({BITS[dtype]:g}); block scales count: nvfp4 = 4 bits + one e4m3 per 16 = 4.5, "
            "mx* = one e8m0 per 32 on top; peak: manual for the dtype, else measured, else spec"
        ),
        "mem_gbs": mem[0],
        "mem_source": mem[1],
        "types": rows,
    }


def roofline(  # noqa: PLR0913 -- every rate has its own source; callers name each one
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
) -> dict[str, Any]:
    """Return the ridge point and, if flops/bytes are given, where a kernel sits.

    arithmetic intensity (AI) = flops / bytes. Below the ridge the kernel is memory bound,
    above it compute bound. attainable = min(peak_compute, AI * bandwidth). Each rate comes
    from the first source that has it, and `sources` names it: peak_tflops / mem_gbs passed
    by hand (manual), the spec sheet when the card is in SPECS (spec), then derived_peaks()
    (derived: bandwidth and FP32 only). measured is a calibrate() result, what a streaming
    copy and a large GEMM reach on this device under the repo's timer; measured_mem_gbs
    (manual) overrides its bandwidth. GDDR parts stream at 80-90% of the spec sheet, so the
    *_measured floors are the ones a kernel can get within 10% of.

    When the SM is in TENSOR_TYPES, `precisions` repeats the floors for fp32 and every type
    its tensor cores take, as if the same work ran in that type: what a lower precision could
    win, before anyone checks whether the result still passes.
    """
    _check(spec, sm, dtype, flops, bytes_)
    derived, measured = derived or {}, measured or {}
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
        "mem_gbs_measured": (("manual", measured_mem_gbs), ("measured", measured.get("mem_gbs"))),
    }
    rates: dict[str, float | None] = {}
    sources: dict[str, str | None] = {}
    for key, choices in options.items():
        source, value = next(((s, v) for s, v in choices if v is not None), (None, None))
        rates[key] = positive_rate(value) if source == "manual" and value is not None else value
        sources[key] = source
    peak, mem = rates["peak_tflops"], rates["mem_gbs"]
    sm = sm or (spec.sm if spec else None)
    types = tensor_types(sm)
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
    if _nonzero(peak_m) or _nonzero(mem_m):
        sources["peak_tflops_measured"] = sources["peak_tflops_measured"] or sources["peak_tflops"]
        sources["mem_gbs_measured"] = sources["mem_gbs_measured"] or sources["mem_gbs"]
        out.update({"peak_tflops_measured": peak_m or peak, "mem_gbs_measured": mem_m or mem})
        out.update(
            {
                f"{k}_measured": v
                for k, v in _floors(peak_m or peak, mem_m or mem, flops, bytes_).items()
            }
        )
        out["measured_note"] = (
            "floors from what a streaming copy and a large GEMM reach under "
            "the repo's timer; this is the number to be within 10% of"
        )
    else:
        del sources["peak_tflops_measured"], sources["mem_gbs_measured"]
    gaps = [
        (what, m)
        for what, t, m in ((f"{dtype} peak", peak, peak_m), ("memory bandwidth", mem, mem_m))
        if not _nonzero(t)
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
            for name in BITS
            if name == "fp32" or name in types
        }
        bandwidth = (
            (mem_m, sources.get("mem_gbs_measured"))
            if _nonzero(mem_m)
            else (mem, sources["mem_gbs"])
        )
        out["precisions"] = _precisions(
            spec, dtype, flops=flops, bytes_=bytes_, peaks=peaks, mem=bandwidth
        )
    out["sources"] = sources
    return out
