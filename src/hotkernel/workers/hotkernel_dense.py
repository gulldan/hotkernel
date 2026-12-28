"""Batch-independent BF16 projections for an isolated vLLM worker."""

import torch
import triton
import triton.language as tl
from vllm import envs
from vllm.model_executor.determinism.batch_invariant import linear_batch_invariant
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod
from vllm.v1.worker.gpu_worker import Worker

_MATRIX_DIMS = 2
_ROW_TILE = 16
_WIDE_TILE = 128
_K = 64  # Match vLLM's invariant BF16 reduction order across all batch sizes.
_INDEX_LIMIT = 2**31
_MAX_GRID_Y = 65535
_MIN_SHARED = 96 * 1024
_BF16_CAPABILITY = 8
_launched: set[tuple[int, int]] = set()


@triton.jit  # ty: ignore[dynamic-function-decorator-return] -- optional GPU dependency
def _linear(x, w, y, m, n, k, bm: tl.constexpr, bn: tl.constexpr, bk: tl.constexpr):  # noqa: ANN001, ANN202, PLR0913, PLR0917
    row = tl.program_id(1) * bm + tl.arange(0, bm)
    col = tl.program_id(0) * bn + tl.arange(0, bn)
    offsets = tl.arange(0, bk)
    a = x + tl.where(row < m, row, 0)[:, None] * k + offsets[None, :]
    b = w + col[:, None] * k + offsets[None, :]
    acc = tl.zeros((bm, bn), tl.float32)
    for i in range(k // bk):
        inputs = tl.load(a + i * bk)
        weights = tl.load(b + i * bk)
        acc = tl.dot(inputs, tl.trans(weights), acc)
    tl.store(y + row[:, None] * n + col[None, :], acc, mask=row[:, None] < m)


def _tile(m: int, n: int, sms: int) -> tuple[int, int, int, int]:
    """Choose exact column tiles and enough independent work for this GPU."""
    if m <= _ROW_TILE:
        columns = next((b for b in (_WIDE_TILE, 64, 32) if n % b == 0 and n // b * 2 >= sms), 16)
        return _ROW_TILE, columns, min(8, columns // 8), 4 if columns == _WIDE_TILE else 5
    rows = 128 if m >= 8 * 128 and (m // 128) * (n // 64) >= sms else 64
    columns = next((b for b in (64, 32) if n % b == 0), 16)
    return rows, columns, 4, 3


def _eligible(weight: torch.Tensor) -> bool:
    return bool(
        isinstance(weight, torch.Tensor)
        and weight.is_cuda
        and weight.dtype == torch.bfloat16
        and weight.ndim == _MATRIX_DIMS
        and weight.is_contiguous()
        and 0 < weight.numel() < _INDEX_LIMIT
        and weight.shape[0] % _ROW_TILE == 0
        and weight.shape[1] % _K == 0
    )


def _project(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    if not _eligible(weight) or x.ndim != _MATRIX_DIMS or x.device != weight.device:
        msg = "Invalid input or weight for a dense CUDA projection."
        raise ValueError(msg)
    m, k = x.shape
    n, width = weight.shape
    if k != width or x.dtype != weight.dtype:
        msg = "Incompatible projection width or dtype."
        raise ValueError(msg)
    if not m or not x.is_contiguous() or m * max(n, k) >= _INDEX_LIMIT:
        return linear_batch_invariant(x, weight)
    device = torch.cuda.get_device_properties(x.device)
    bm, bn, warps, stages = _tile(m, n, device.multi_processor_count)
    blocks = triton.cdiv(m, bm)
    if blocks > _MAX_GRID_Y:
        return linear_batch_invariant(x, weight)
    out = x.new_empty((m, n))
    _linear[(n // bn, blocks)](
        x, weight, out, m, n, k, bm, bn, _K, num_warps=warps, num_stages=stages
    )
    _launched.add((n, k))
    return out


# Keep dynamic batch sizes out of torch.compile's graph specialization.
_ops = torch.library.Library("hotkernel_dense", "DEF")
_ops.define("project(Tensor x, Tensor weight) -> Tensor")
_ops.impl("project", _project, "CUDA")


@torch.library.register_fake("hotkernel_dense::project")  # ty: ignore[dynamic-function-decorator-return]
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
        or x.device != layer.weight.device
    ):
        return linear_batch_invariant(x, layer.weight, bias)
    return torch.ops.hotkernel_dense.project(x, layer.weight)


class _Linear(UnquantizedLinearMethod):
    apply = staticmethod(_apply)


class _Embedding(UnquantizedEmbeddingMethod):
    apply = staticmethod(_apply)


def _install(model: torch.nn.Module) -> int:
    """Preserve weights, tied lookups and any custom or quantized methods."""
    methods = {UnquantizedLinearMethod: _Linear, UnquantizedEmbeddingMethod: _Embedding}
    count = 0
    for layer in model.modules():
        replacement = methods.get(type(getattr(layer, "quant_method", None)))
        if replacement is not None and _eligible(getattr(layer, "weight", None)):
            layer.quant_method = replacement()
            count += 1
    return count


class DenseWorker(Worker):
    """Test compatible projections without consulting checkpoint metadata."""

    def load_model(self, *, load_dummy_weights: bool = False) -> None:
        """Install only after the engine has loaded and prepared the actual weights."""
        device = torch.cuda.get_device_properties(self.device)
        if (
            not envs.VLLM_BATCH_INVARIANT
            or not torch.version.cuda
            or device.major < _BF16_CAPABILITY
            or device.shared_memory_per_block_optin < _MIN_SHARED
            or load_dummy_weights
        ):
            msg = "Dense projections require invariant replay and CUDA BF16 support."
            raise RuntimeError(msg)
        super().load_model(load_dummy_weights=False)
        _launched.clear()
        self._eligible_layers = _install(self.model_runner.get_model())
        if not self._eligible_layers:
            msg = "No eligible projections for the dense CUDA kernel."
            raise RuntimeError(msg)

    def projection_stats(self) -> dict[str, int]:
        """Report weight layouts actually dispatched, including graph capture."""
        return {"eligible_layers": self._eligible_layers, "launched_shapes": len(_launched)}
