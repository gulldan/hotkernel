"""Prepare a CUDA inference projection for the E5 precision comparison."""

# ruff: noqa: ANN001 -- Triton infers pointer types from the supplied device tensors.

from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

_ALIGN = 16
_MIN_ROWS = 32
_MATRIX_DIMENSIONS = 2


@dataclass(frozen=True, slots=True)
class _Linear:
    backend: str
    _apply: Callable[[torch.Tensor], torch.Tensor]

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self._apply(x)


@triton.jit  # ty: ignore[dynamic-function-decorator-return]
def _quantize_rows(  # noqa: ANN202, PLR0913, PLR0917
    x,
    codes,
    scales,
    rows,
    K: tl.constexpr,
    PAD_K: tl.constexpr,
    BLOCK: tl.constexpr,
    FP8: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    valid = (row < rows) & (col < K)
    values = tl.load(x + row * K + col, valid, 0.0).to(tl.float32)
    limit: tl.constexpr = 448.0 if FP8 else 127.0
    magnitude = tl.max(tl.abs(values), 0)
    scale = tl.where(magnitude > 0.0, magnitude / limit, 1.0)
    normalized = tl.maximum(-limit, tl.minimum(values / scale, limit))
    encoded = normalized.to(tl.float8e4nv) if FP8 else libdevice.rint(normalized).to(tl.int8)
    tl.store(codes + row * PAD_K + col, encoded, col < PAD_K)
    tl.store(scales + row, scale)


@triton.jit  # ty: ignore[dynamic-function-decorator-return]
def _rescale(  # noqa: ANN202, PLR0913, PLR0917
    accum,
    rowscale,
    colscale,
    bias,
    out,
    N: tl.constexpr,
    PAD_N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    valid = col < N
    sums = tl.load(accum + row * PAD_N + col, valid, 0).to(tl.float32)
    scale = tl.load(rowscale + row) * tl.load(colscale + col, valid, 0.0)
    values = sums * scale + tl.load(bias + col, valid, 0.0)
    tl.store(out + row * N + col, values.to(tl.float16), valid)


def _quantized(weight: torch.Tensor, bias: torch.Tensor, *, fp8: bool) -> _Linear:
    n, k = weight.shape
    pad_k = triton.cdiv(k, _ALIGN) * _ALIGN
    pad_n = triton.cdiv(n, _ALIGN) * _ALIGN
    dtype = torch.float8_e4m3fn if fp8 else torch.int8
    limit = 448.0 if fp8 else 127.0
    maxima = weight.abs().amax(dim=1)
    colscale = torch.where(maxima > 0, maxima / limit, 1.0)
    normalized = (weight / colscale[:, None]).clamp_(-limit, limit)
    if not fp8:
        normalized.round_()
    if (pad_k, pad_n) != (k, n):
        normalized = F.pad(normalized, (0, pad_k - k, 0, pad_n - n))
    packed = normalized.to(dtype).contiguous().T
    unit = weight.new_ones(())
    block = triton.next_power_of_2(pad_k)
    tile = min(1024, triton.next_power_of_2(pad_n))

    def apply(x: torch.Tensor) -> torch.Tensor:
        rows, width = x.shape
        if width != k or x.dtype != torch.float16 or x.device != packed.device:
            msg = f"Expected FP16 input [M, {k}] on {packed.device}"
            raise ValueError(msg)
        out = x.new_empty((rows, n))
        if not rows:
            return out
        padded = max(_MIN_ROWS, triton.cdiv(rows, _ALIGN) * _ALIGN)
        codes = x.new_empty((padded, pad_k), dtype=dtype)
        rowscale = x.new_empty((padded,), dtype=torch.float32)
        _quantize_rows[(padded,)](x.contiguous(), codes, rowscale, rows, k, pad_k, block, fp8)
        if fp8:
            # Ada supports scalar FP8 scales. Apply the two vectors in the FP32 epilogue.
            accum = torch._scaled_mm(  # noqa: SLF001
                codes, packed, scale_a=unit, scale_b=unit, out_dtype=torch.float32
            )
        else:
            accum = torch._int_mm(codes, packed)  # noqa: SLF001
        _rescale[(rows, triton.cdiv(n, tile))](accum, rowscale, colscale, bias, out, n, pad_n, tile)
        return out

    op = "torch._scaled_mm(E4M3,E4M3)->FP32" if fp8 else "torch._int_mm(INT8,INT8)->INT32"
    return _Linear(f"Triton row quantization + {op} + Triton row/channel scales and bias", apply)


def make_linear(weight: torch.Tensor, bias: torch.Tensor, precision: str) -> _Linear:
    """Pack [out, in] weights once and expose the selected operator as `backend`."""
    if (
        not weight.is_cuda
        or weight.device != bias.device
        or weight.dtype != torch.float32
        or bias.dtype != torch.float32
        or weight.ndim != _MATRIX_DIMENSIONS
        or weight.numel() == 0
        or bias.shape != (weight.shape[0],)
    ):
        msg = "Expected FP32 CUDA weights [out, in] and bias [out] on the same device"
        raise ValueError(msg)
    weight, bias = weight.detach().contiguous(), bias.detach().contiguous()
    if precision in {"fp8", "int8"}:
        return _quantized(weight, bias, fp8=precision == "fp8")
    if precision not in {"fp32", "fp16"}:
        msg = f"Unsupported precision {precision!r}"
        raise ValueError(msg)
    dtype = torch.float32 if precision == "fp32" else torch.float16
    packed, offset = weight.to(dtype).T, bias.to(dtype)
    return _Linear(f"torch.addmm({precision})", lambda x: torch.addmm(offset, x, packed))
