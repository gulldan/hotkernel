"""CUDA architectures: SM targets, number types and the tensor-core types each SM takes."""

from __future__ import annotations

import re
from typing import Any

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

# Tensor-core input types each architecture runs natively, and the accumulate types its MMA
# instructions take. Read 2026-11-28 from the PTX ISA 9.5 Target ISA Notes of mma,
# wgmma.mma_async and tcgen05.mma, then checked with ptxas 13.4 per target: where an
# instruction still assembles but ptxas emulates it with other SASS, the type is left out.
# So int4 is listed only up to sm_89: PTX accepts .s4/.u4 from sm_75 on, but on sm_90 and
# later ptxas emulates it with IMMA.S8.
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
#            precision" (PTX ISA). Hopper dropped native INT4: mma .s4 still assembles, but ptxas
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


_FORMATS = ("fp32", "fp16", "fp8", "int8")
MODEL_PRECISIONS = (
    *_FORMATS,
    "fp16x3",
    "onnx-fp32",
    "onnx-fp16",
    "trt-fp32",
    "trt-fp16",
    "cuda-graph",
    "cuda-graph-fused",
)
_FAMILIES = {
    "sm_75": "Turing",
    "sm_80": "Ampere",
    "sm_86": "Ampere",
    "sm_87": "Ampere",
    "sm_89": "Ada",
    "sm_90": "Hopper",
    "sm_100": "Blackwell",
    "sm_103": "Blackwell",
    "sm_120": "Blackwell",
    "sm_121": "Blackwell",
}


def valid_model_variants(choices: object) -> bool:
    """Apply the same allowlist to requested variants and workload defaults."""
    return (
        isinstance(choices, list | tuple)
        and bool(choices)
        and all(isinstance(name, str) and name in MODEL_PRECISIONS for name in choices)
        and len(set(choices)) == len(choices)
    )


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


def precision_plan(sm: str | None, *, compensated: bool = False) -> dict[str, Any]:
    """Model search defaults for one target. FP32 is the control, independent of MMA support."""
    target = cuda_arch(sm or "")
    base = (target or "").rstrip("af")
    types = tensor_types(base)
    native = [p for p in _FORMATS if types is not None and p in types]
    suggested = ["fp32", *native]
    if compensated and "fp16" in native:
        suggested.append("fp16x3")
    reason = (
        f"No native Tensor Core path listed for {base}."
        if types is not None
        else "Tensor Core support is unknown. Request this format explicitly to test it."
    )
    return {
        "sm": target,
        "family": _FAMILIES.get(base),
        "native": native,
        "suggested": suggested,
        "skipped": [
            {"precision": p, "reason": reason} for p in _FORMATS if p != "fp32" and p not in native
        ],
    }
