"""Spec-sheet peaks for a few NVIDIA cards; every number must be traceable to a vendor document.

Where a sheet lists FP16 and FP32 accumulate, the roofline uses the FP32-accumulate peak: GeForce
halves tensor throughput when accumulating in FP32 (NVIDIA RTX Blackwell whitepaper, Appendix A),
which is what training and most inference kernels actually use.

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

from dataclasses import asdict, dataclass
from typing import Any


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
