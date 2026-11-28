"""Roofline peaks for NVIDIA GPUs: spec sheets, device attributes and measurements.

SPECS holds spec-sheet numbers for a few cards; every one must be traceable to a vendor
document. For any other card, device_facts() reads the driver and derived_peaks() turns the
attributes into theoretical bandwidth and FP32 peaks; tensor-core peaks come from calibrate().
Dense throughput with FP32 accumulate is used for BF16/FP16 on GeForce parts because GeForce
halves tensor throughput when accumulating in FP32 (NVIDIA RTX Blackwell whitepaper,
Appendix A), which is what training and most inference kernels actually use.

Fields:
  bf16_tflops   dense BF16 tensor-core TFLOPS, FP32 accumulate
  fp8_tflops    dense FP8 tensor-core TFLOPS, FP32 accumulate (None if unsupported)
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
    bf16_tflops: float
    fp8_tflops: float | None
    fp32_tflops: float
    mem_gbs: float
    mem_gb: float
    smem_kb_block: int
    tdp_w: int
    source: str

    def as_dict(self) -> dict[str, Any]:
        """Return the spec as a JSON-ready dict."""
        return asdict(self)


_BLACKWELL_WP = (
    "https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/"
    "nvidia-rtx-blackwell-gpu-architecture.pdf"
)
_ADA_WP = "https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf"
_AMPERE_WP = "https://images.nvidia.com/aem-dam/en-zz/Solutions/geforce/ampere/pdf/NVIDIA-ampere-GA102-GPU-Architecture-Whitepaper-V1.pdf"
_H100_DS = "https://www.nvidia.com/en-us/data-center/h100/"  # spec table; datasheet PDF is gated

# Verified 2026-10-14 against the cited documents (page numbers are of the PDF as published):
#   rtx5090  Blackwell whitepaper, Appendix A, Table 3 (pp. 46-48): FP32 104.8; BF16 Tensor with
#            FP32 accumulate 209.5 (419 sparse); FP8 Tensor with FP32 accumulate 419 (838 sparse);
#            1792 GB/s; 32 GB GDDR7; TGP 575 W.
#   rtx4090  Ada whitepaper, Appendix A, Table 2 (pp. 29-31): FP32 82.6; BF16 Tensor FP32-acc 165.2
#            (330.4 sparse); FP8 Tensor FP32-acc 330.3 (660.6 sparse); 1008 GB/s; 24 GB; TGP 450 W.
#   rtx3090  Ampere GA102 whitepaper, Appendix A, Table 9 (pp. 44-45): FP32 35.6; BF16 Tensor
#            FP32-acc 71 (142 sparse); no FP8; 936 GB/s; 24 GB; TGP 350 W.
#   h100sxm  nvidia.com/en-us/data-center/h100 spec table (H100 SXM column, "with sparsity" rows
#            halved): FP32 67; BF16 1979 sparse -> 989 dense; FP8 3958 sparse -> 1979 dense;
#            3.35 TB/s; 80 GB; TDP up to 700 W.
#   smem_kb_block is the opt-in maximum dynamic shared memory per block from the CUDA C
#            Programming Guide table "Technical Specifications per Compute Capability" (99 KB
#            for cc 8.6/8.9/12.0, 227 KB for cc 9.0). The 12.0 value was also measured on an
#            RTX 5090: torch.cuda.get_device_properties(0).shared_memory_per_block_optin = 101376 B.
SPECS: dict[str, GpuSpec] = {
    "rtx5090": GpuSpec(
        name="NVIDIA GeForce RTX 5090",
        arch="Blackwell (GB202)",
        sm="sm_120",
        bf16_tflops=209.5,
        fp8_tflops=419.0,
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
        bf16_tflops=165.2,
        fp8_tflops=330.3,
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
        bf16_tflops=71.0,
        fp8_tflops=None,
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
        bf16_tflops=989.0,
        fp8_tflops=1979.0,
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
    if dtype not in ("bf16", "fp16", "fp8", "fp32"):
        msg = f"unknown roofline dtype: {dtype}"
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
    """
    _check(spec, sm, dtype, flops, bytes_)
    derived, measured = derived or {}, measured or {}
    sheet = {}
    if spec:
        sheet = {
            "peak_tflops": {
                "bf16": spec.bf16_tflops,
                "fp16": spec.bf16_tflops,
                "fp8": spec.fp8_tflops,
                "fp32": spec.fp32_tflops,
            }[dtype],
            "mem_gbs": spec.mem_gbs,
        }
    options = {
        "peak_tflops": (
            ("manual", peak_tflops),
            ("spec", sheet.get("peak_tflops")),
            ("derived", derived.get("fp32_tflops") if dtype == "fp32" else None),
        ),
        "mem_gbs": (
            ("manual", mem_gbs),
            ("spec", sheet.get("mem_gbs")),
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
    if spec and peak is None:
        msg = f"{spec.name} has no {dtype} tensor-core peak in the table"
        raise ValueError(msg)
    out: dict[str, Any] = {
        "gpu": spec.name if spec else gpu,
        "sm": sm or (spec.sm if spec else None),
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
    out["sources"] = sources
    return out
