"""Packed BF16 gate and values for the activation used in a SwiGLU layer."""

from collections.abc import Callable
from typing import Any

import torch
from _hotkernel_contract import Target
from torch.nn.functional import silu


def silu_and_mul_baseline(x: torch.Tensor) -> torch.Tensor:
    """Split x into gate and values and return silu(gate) * values in eager PyTorch."""
    gate, up = x.chunk(2, dim=-1)
    return silu(gate) * up


def reference(x: torch.Tensor) -> torch.Tensor:
    """Run the baseline in fp32 and cast back to the input dtype."""
    return silu_and_mul_baseline(x.float()).to(x.dtype)


TARGET = Target(
    name="silu_and_mul",
    dtype="bf16",
    shapes={"x": (4096, 8192)},
    rotate=("x",),
    reference=reference,
    reference_name="SiLU and multiplication in fp32",
)


def run(fn: Callable[..., torch.Tensor], impl: str, extra: dict[str, Any] | None = None) -> None:
    """Check fn against the reference, time it under protocol 3, print the JSON line, exit."""
    TARGET.run(fn, impl, extra)


if __name__ == "__main__":
    run(silu_and_mul_baseline, impl="eager PyTorch SiLU and multiply")
