"""Opt-in LFM2.5-350M projections for the isolated vLLM 0.36.0 worker on Ada."""

from collections import Counter
from importlib.metadata import version

import torch
import triton
import triton.language as tl
from vllm import envs
from vllm.model_executor.determinism.batch_invariant import linear_batch_invariant
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod
from vllm.v1.worker.gpu_worker import Worker

_PROJECTIONS = {
    (1024, 1024): 16,
    (9216, 1024): 16,
    (1024, 4608): 16,
    (3072, 1024): 10,
    (2048, 1024): 6,
}
_HIDDEN = 1024
_GATE_UP = 9216
_HEAD = (65536, _HIDDEN)
_MATRIX_DIMS = 2
_DECODE = 16
_SHORT = 1024
_K = 64


@triton.jit  # ty: ignore[dynamic-function-decorator-return] -- optional GPU dependency
def _lfm_linear(x, w, y, m, n, k, bm: tl.constexpr, bn: tl.constexpr, bk: tl.constexpr):  # noqa: ANN001, ANN202, PLR0913, PLR0917
    row = tl.program_id(1) * bm + tl.arange(0, bm)
    col = tl.program_id(0) * bn + tl.arange(0, bn)
    offsets = tl.arange(0, bk)
    # The supported weights tile exactly. Only the last row block can be partial.
    a = x + tl.where(row < m, row, 0)[:, None] * k + offsets[None, :]
    b = w + col[:, None] * k + offsets[None, :]
    acc = tl.zeros((bm, bn), tl.float32)
    for i in range(k // bk):
        inputs = tl.load(a + i * bk)
        weights = tl.load(b + i * bk)
        acc = tl.dot(inputs, tl.trans(weights), acc)
    tl.store(y + row[:, None] * n + col[None, :], acc, mask=row[:, None] < m)


def _tile(m: int, n: int, k: int) -> tuple[int, int, int, int]:
    """Select rows, columns, warps and stages without changing the reduction order."""
    if m <= _DECODE:
        if n == _HIDDEN:
            return 16, 16, 2, 5
        if n == _GATE_UP:
            return 16, 128, 8, 4
        return 16, 32, 4, 5
    if m <= _SHORT:
        return 64, 64, 4, 3
    if (n, k) == (1024, 4608):
        return 128, 128, 8, 3
    return 128, 64, 4, 3


def _project(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    m, k = x.shape
    n, width = weight.shape
    if (
        ((n, width) not in _PROJECTIONS and (n, width) != _HEAD)
        or width != k
        or x.dtype != torch.bfloat16
        or weight.dtype != x.dtype
        or x.device != weight.device
        or not x.is_contiguous()
        or not weight.is_contiguous()
        or not m
        or m * max(n, k) >= 2**31
    ):
        msg = "Unsupported LFM projection shape, dtype or storage."
        raise ValueError(msg)
    out = x.new_empty((m, n))
    bm, bn, warps, stages = _tile(m, n, k)
    _lfm_linear[(n // bn, triton.cdiv(m, bm))](
        x, weight, out, m, n, k, bm, bn, _K, num_warps=warps, num_stages=stages
    )
    return out


# Choose tiles at execution time, even when torch.compile traces a single dynamic batch.
_ops = torch.library.Library("hotkernel_lfm", "DEF")
_ops.define("project(Tensor x, Tensor weight) -> Tensor")
_ops.impl("project", _project, "CUDA")


@torch.library.register_fake("hotkernel_lfm::project")  # ty: ignore[dynamic-function-decorator-return]
def _fake(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return x.new_empty((x.shape[0], weight.shape[0]))


def _apply(
    layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None
) -> torch.Tensor:
    if (
        bias is not None
        or x.ndim != _MATRIX_DIMS
        or not x.is_contiguous()
        or x.dtype != torch.bfloat16
    ):
        return linear_batch_invariant(x, layer.weight, bias)
    return torch.ops.hotkernel_lfm.project(x, layer.weight)


class _Linear(UnquantizedLinearMethod):
    apply = staticmethod(_apply)


class _Head(UnquantizedEmbeddingMethod):
    apply = staticmethod(_apply)


class LfmWorker(Worker):
    """Replace only the loaded model's linear methods. Keep tied embeddings and weights."""

    def load_model(self, *, load_dummy_weights: bool = False) -> None:
        """Validate the complete projection layout before enabling the CUDA trial."""
        if (
            version("vllm") != "0.36.0"
            or not envs.VLLM_BATCH_INVARIANT
            or torch.cuda.get_device_capability() != (8, 9)
            or self.model_config.hf_config.model_type != "lfm2"
            or load_dummy_weights
        ):
            msg = "LFM CUDA trials require vLLM 0.36.0, invariant mode and an Ada GPU."
            raise RuntimeError(msg)
        super().load_model(load_dummy_weights=False)
        model = self.model_runner.get_model()
        layers = [
            layer
            for layer in model.modules()
            if type(getattr(layer, "quant_method", None)) is UnquantizedLinearMethod
            and layer.weight.ndim == _MATRIX_DIMS
        ]
        head = model.lm_head
        if (
            Counter(tuple(layer.weight.shape) for layer in layers) != _PROJECTIONS
            or type(head.quant_method) is not UnquantizedEmbeddingMethod
            or tuple(head.weight.shape) != _HEAD
            or any(
                layer.weight.dtype != torch.bfloat16 or not layer.weight.is_contiguous()
                for layer in [*layers, head]
            )
        ):
            msg = "Expected the dense BF16 LFM2.5-350M projection layout."
            raise RuntimeError(msg)
        for layer in layers:
            layer.quant_method = _Linear()
        head.quant_method = _Head()
