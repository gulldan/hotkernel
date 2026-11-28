"""A small inference model with dense, RMSNorm, and SwiGLU operators."""

import torch
from torch import nn
from torch.nn import functional as F

ROOFLINE = {"dtype": "bf16"}


class SwiGLUBlock(nn.Module):
    def __init__(self, width: int, hidden: int):
        super().__init__()
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.gate_up = nn.Linear(width, hidden * 2, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.gate_up(self.norm(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(gate) * up)


def prepare_profile():
    torch.manual_seed(0)
    model = nn.Sequential(*(SwiGLUBlock(1024, 4096) for _ in range(4)))
    model = model.eval().to(device="cuda", dtype=torch.bfloat16)
    inputs = torch.randn(512, 1024, device="cuda", dtype=torch.bfloat16)
    return lambda: model(inputs)


def assert_output(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=0.016, atol=0.015625)
