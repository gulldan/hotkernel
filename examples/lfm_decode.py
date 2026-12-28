"""Single-token LFM2 decode kernels. The reference model still performs prefill and attention."""

# ruff: noqa: ANN001 -- Triton infers pointer types from the device tensors.

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from transformers import DynamicCache

_TAPS = 3
_BLOCK = 128


@triton.jit  # ty: ignore[dynamic-function-decorator-return]
def _short_conv(  # noqa: ANN202, PLR0913, PLR0917
    projected,
    state,
    weight,
    output,
    width: tl.constexpr,
    stride: tl.constexpr,
    column: tl.constexpr,
    block: tl.constexpr,
):
    i = tl.program_id(0) * block + tl.arange(0, block)
    gate = tl.load(projected + i)
    scale = tl.load(projected + i + width)
    value = (gate * tl.load(projected + i + 2 * width)).to(tl.bfloat16)
    previous = tl.load(state + i * stride + column)
    recent = tl.load(state + i * stride + 2 * column)
    acc = previous.to(tl.float32) * tl.load(weight + i * 3).to(tl.float32)
    acc += recent.to(tl.float32) * tl.load(weight + i * 3 + 1).to(tl.float32)
    acc += value.to(tl.float32) * tl.load(weight + i * 3 + 2).to(tl.float32)
    tl.store(state + i * stride, previous)
    tl.store(state + i * stride + column, recent)
    tl.store(state + i * stride + 2 * column, value)
    tl.store(output + i, acc.to(tl.bfloat16) * scale)


@triton.jit  # ty: ignore[dynamic-function-decorator-return]
def _scale(x, weight, output, mean_square, eps: tl.constexpr, width: tl.constexpr):  # noqa: ANN202, PLR0913, PLR0917
    i = tl.arange(0, width)
    v = tl.load(x + i).to(tl.float32)
    normalized = (v * tl.rsqrt(tl.load(mean_square) + eps)).to(tl.bfloat16)
    tl.store(output + i, normalized * tl.load(weight + i))


def _norm(layer: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    if (
        x.shape != (1, 1, layer.weight.numel())
        or not x.is_contiguous()
        or not layer.weight.is_contiguous()
    ):
        msg = "Expected a single contiguous hidden vector and matching RMSNorm weights"
        raise ValueError(msg)
    # Keep the reference reduction order and BF16 rounding before the learned scale.
    mean_square = x.float().square().mean(-1)
    out = torch.empty_like(x)
    _scale[(1,)](x, layer.weight, out, mean_square, layer.variance_epsilon, x.numel())
    return out


def _conv(layer: torch.nn.Module, x: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
    width = x.numel()
    if (
        width % _BLOCK
        or state is None
        or state.shape != (1, width, _TAPS)
        or state.dtype != x.dtype
        or layer.conv.weight.shape != (width, 1, _TAPS)
        or not layer.conv.weight.is_contiguous()
        or x.shape != (1, 1, width)
        or not x.is_contiguous()
    ):
        msg = "Expected a single aligned vector with three-tap weights and cache"
        raise ValueError(msg)
    out = torch.empty_like(x)
    _short_conv[(width // _BLOCK,)](
        layer.in_proj(x),
        state,
        layer.conv.weight,
        out,
        width,
        state.stride(1),
        state.stride(2),
        _BLOCK,
    )
    return layer.out_proj(out)


class FusedDecoder:
    """Pack the two feed-forward inputs and reuse rotary embeddings across requests."""

    def __init__(self, model: torch.nn.Module, capacity: int) -> None:
        """Check the supported checkpoint layout before running specialized kernels."""
        config = model.config
        width = config.hidden_size
        if (
            config.conv_L_cache != _TAPS
            or config.conv_bias
            or width % _BLOCK
            or triton.next_power_of_2(width) != width
            or model.dtype != torch.bfloat16
            or config.rope_parameters["rope_type"] != "default"
        ):
            msg = (
                "Fused decode requires BF16, power-of-two width ≥128, standard RoPE "
                "and unbiased 3-tap convolution"
            )
            raise NotImplementedError(msg)
        self.model = model
        self.gates = []
        for layer in model.model.layers:
            ffn = layer.feed_forward
            self.gates.append(torch.cat((ffn.w1.weight, ffn.w3.weight)))
        positions = torch.arange(capacity, device=model.device).unsqueeze(0)
        self.rope = model.model.rotary_emb(model.lm_head.weight, positions)

    def __call__(self, token: torch.Tensor, cache: DynamicCache, position: int) -> torch.Tensor:
        """Advance the same hybrid cache as Transformers and return next-token logits."""
        if token.shape != (1, 1):
            msg = "Fused decode only accepts one token at a time"
            raise ValueError(msg)
        model = self.model.model
        hidden = model.embed_tokens(token)
        cos, sin = self.rope
        rotation = cos[:, position : position + 1], sin[:, position : position + 1]
        for i, (layer, gate) in enumerate(zip(model.layers, self.gates, strict=True)):
            x = _norm(layer.operator_norm, hidden)
            if layer.is_attention_layer:
                branch = layer.self_attn(x, rotation, None, past_key_values=cache)[0]
            else:
                branch = _conv(layer.conv, x, cache.get_conv_state(i))
            hidden = hidden + branch
            x = _norm(layer.ffn_norm, hidden)
            up, value = F.linear(x, gate).chunk(2, -1)
            hidden = hidden + layer.feed_forward.w2(F.silu(up) * value)
        return self.model.lm_head(_norm(model.embedding_norm, hidden))
