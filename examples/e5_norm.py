"""Residual addition, LayerNorm and activation conversion in one E5 kernel."""

# ruff: noqa: ANN001 -- Triton infers pointers from the supplied device tensors.

import torch
import triton
import triton.language as tl


@triton.jit  # ty: ignore[dynamic-function-decorator-return]
def _add_norm(  # noqa: ANN202, PLR0913, PLR0917
    branch,
    residual,
    weight,
    bias,
    output,
    saved,
    eps: tl.constexpr,
    width: tl.constexpr,
    block: tl.constexpr,
    keep: tl.constexpr,
):
    col = tl.arange(0, block)
    valid = col < width
    idx = tl.program_id(0) * width + col
    x = tl.load(branch + idx, valid, 0.0).to(tl.float32)
    x += tl.load(residual + idx, valid, 0.0).to(tl.float32)
    mean = tl.sum(x, 0) / width
    centered = tl.where(valid, x - mean, 0.0)
    variance = tl.sum(centered * centered, 0) / width
    normed = centered * tl.rsqrt(variance + eps)
    y = normed * tl.load(weight + col, valid, 0.0) + tl.load(bias + col, valid, 0.0)
    if keep:
        tl.store(saved + idx, y, valid)
    tl.store(output + idx, y, valid)


def add_norm(
    branch: torch.Tensor, residual: torch.Tensor, norm: torch.nn.LayerNorm, *, keep: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep the feed-forward skip connection in FP32 without a second normalization pass."""
    rows, width = branch.shape
    tensors = (branch, residual, norm.weight, norm.bias)
    if (
        not branch.is_cuda
        or branch.shape != residual.shape
        or any(t is None or t.device != branch.device or not t.is_contiguous() for t in tensors)
        or norm.weight.shape != (width,)
        or norm.bias.shape != (width,)
    ):
        msg = "Expected contiguous CUDA residuals and matching LayerNorm parameters"
        raise ValueError(msg)
    output = torch.empty_like(branch)
    save = keep and branch.dtype != torch.float32
    saved = torch.empty_like(branch, dtype=torch.float32) if save else output
    _add_norm[(rows,)](
        branch,
        residual,
        norm.weight,
        norm.bias,
        output,
        saved,
        norm.eps,
        width,
        triton.next_power_of_2(width),
        save,
        num_warps=4,
    )
    return output, saved
