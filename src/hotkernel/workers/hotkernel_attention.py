"""Group FlashAttention-2 query heads by KV head for short, causal BF16 verification."""

import ctypes
import math
from collections.abc import Callable
from importlib.util import find_spec
from pathlib import Path
from types import ModuleType

import torch
from torch import Tensor
from typing_extensions import override
from vllm.v1.attention.backends.flash_attn import (
    AttentionType,
    FlashAttentionImpl,
    FlashAttentionMetadata,
)

_FA2 = 2
_HEADS = (64, 128)
_GROUPS = (2, 3, 4)
_GROUPED_ROWS = 8  # Query rows of one KV head that share a block's first BF16 tile.
_MIN_QUERIES = 2
_QUERY_DIMS = 3
_CACHE_DIMS = 4
_PAGE_UNIT = 16
_VECTOR = 8  # The kernel moves eight BF16 values with each 16-byte access.
_ALIGNMENT = 16


class _Args(ctypes.Structure):
    _fields_ = (
        *((k, ctypes.c_void_p) for k in ("q", "k", "v", "out", "lse", "pages", "lengths")),
        ("starts", ctypes.c_void_p),
        *((k, ctypes.c_int) for k in ("batch", "heads", "groups", "head", "maximum", "page")),
        *((k, ctypes.c_int) for k in ("slots", "stride")),
        *((k, ctypes.c_int64) for k in ("qstride", "ostride", "kbatch", "krow", "khead")),
        ("scale", ctypes.c_float),
    )


def eligible(impl: FlashAttentionImpl) -> bool:
    """Accept only the FA2 configuration whose reduction order the grouped kernel keeps."""
    return bool(
        type(impl) is FlashAttentionImpl
        and impl.vllm_flash_attn_version == _FA2
        and impl.batch_invariant_enabled
        and impl.attn_type == AttentionType.DECODER
        and impl.head_size in _HEADS
        and impl.num_queries_per_kv in _GROUPS
        and impl.num_heads == impl.num_kv_heads * impl.num_queries_per_kv
        and impl.dcp_world_size == 1
        and impl.sliding_window == (-1, -1)
        and not impl.logits_soft_cap
        and impl.alibi_slopes is None
        and impl.sinks is None
        and impl.kv_sharing_target_layer_name is None
        and impl.kv_cache_dtype in ("auto", "bfloat16")
        and math.isfinite(impl.scale)
        and impl.scale > 0
    )


def _fits(tensor: Tensor) -> bool:
    heads, size = tensor.shape[1:]
    return bool(
        tensor.stride()[-2:] == (size, 1)
        and tensor.stride(0) >= heads * size
        and tensor.stride(0) % _VECTOR == 0
    )


class Grouped(FlashAttentionImpl):
    """Read each KV page once for all query heads that share it, or call the stock kernel."""

    def __init__(self, source: FlashAttentionImpl, launch: Callable[..., int]) -> None:
        """Keep the stock implementation for prompts and unsupported batches."""
        super().__init__(
            num_heads=source.num_heads,
            head_size=source.head_size,
            scale=source.scale,
            num_kv_heads=source.num_kv_heads,
            alibi_slopes=None,
            sliding_window=None,
            kv_cache_dtype=source.kv_cache_dtype,
        )
        self.source = source
        self.launch = launch
        self.launches = 0

    def _supports_batch(self, m: FlashAttentionMetadata | None) -> bool:
        return bool(
            m is not None
            and m.causal is True
            and m.max_num_splits == 1
            and m.scheduler_metadata is None
            and m.mm_prefix_query_range_tensor is None
            and m.rswa_prefix_lens is None
            and m.max_query_len >= _MIN_QUERIES
            and m.max_query_len * self.num_queries_per_kv <= _GROUPED_ROWS
        )

    def _supports_tensors(self, q: Tensor, out: Tensor, kv: Tensor, tokens: int) -> bool:
        return bool(
            q.is_cuda
            and q.ndim == _QUERY_DIMS
            and q.shape[1:] == (self.num_heads, self.head_size)
            and q.shape[0] >= tokens > 0
            and out.shape == q.shape
            and all(
                t.dtype == torch.bfloat16
                and t.device == q.device
                and t.data_ptr() % _ALIGNMENT == 0
                for t in (q, out, kv)
            )
            and all(_fits(t) for t in (q, out))
            and kv.ndim == _CACHE_DIMS
            and kv.shape[1] == self.num_kv_heads
            and kv.shape[2] % _PAGE_UNIT == 0
            and kv.shape[3] == 2 * self.head_size
            and kv.stride(-1) == 1
            and all(s > 0 and s % _VECTOR == 0 for s in kv.stride()[:-1])
        )

    @staticmethod
    def _supports_index(m: FlashAttentionMetadata, device: torch.device, page: int) -> bool:
        starts, lengths, table = m.query_start_loc, m.seq_lens, m.block_table
        batch = len(starts) - 1
        return bool(
            all(t.dtype == torch.int32 and t.device == device for t in (starts, lengths, table))
            and starts.ndim == lengths.ndim == 1
            and starts.is_contiguous()
            and lengths.is_contiguous()
            and 0 < batch <= min(len(lengths), len(table))
            and table.stride(1) == 1
            and table.stride(0) >= table.shape[1]
            and table.shape[1] * page >= m.max_seq_len
        )

    @override
    def forward(
        self,
        layer: torch.nn.Module,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        kv_cache: Tensor,
        attn_metadata: FlashAttentionMetadata,
        output: Tensor,
        output_scale: Tensor | None = None,
        output_block_scale: Tensor | None = None,
    ) -> Tensor:
        """Write the same bits as FlashAttention-2 for a batch of short query spans."""
        m = attn_metadata
        if not (
            output_scale is None
            and output_block_scale is None
            and self._supports_batch(m)
            and self._supports_tensors(query, output, kv_cache, m.num_actual_tokens)
            and self._supports_index(m, query.device, kv_cache.shape[2])
        ):
            return self.source.forward(
                layer, query, key, value, kv_cache, m, output, output_scale, output_block_scale
            )
        keys, values = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
        table, lengths, starts = m.block_table, m.seq_lens, m.query_start_loc
        batch, groups = len(starts) - 1, self.num_queries_per_kv
        scratch = query.new_empty(
            (batch, self.num_kv_heads, m.max_query_len * groups), dtype=torch.float32
        )
        tensors = (query, keys, values, output, scratch, table, lengths, starts)
        args = _Args(
            *(t.data_ptr() for t in tensors),
            batch,
            self.num_kv_heads,
            groups,
            self.head_size,
            m.max_query_len,
            keys.size(1),
            table.size(1),
            table.stride(0),
            query.stride(0),
            output.stride(0),
            *keys.stride()[:3],
            self.scale,
        )
        stream = torch.cuda.current_stream(query.device).cuda_stream
        if status := self.launch(ctypes.byref(args), stream):
            msg = f"Grouped FlashAttention launch failed with CUDA status {status}."
            raise RuntimeError(msg)
        self.launches += 1
        return output


def groupable(model: torch.nn.Module) -> list[torch.nn.Module]:
    """Find the attention layers that can switch to the grouped kernel."""
    return [m for m in model.modules() if eligible(getattr(m, "impl", None))]


def install(model: torch.nn.Module, native: ModuleType) -> list[Grouped]:
    """Compile against the engine's own CUTLASS headers and replace every groupable layer."""
    layers = groupable(model)
    toolkit = find_spec("flashinfer")
    if not layers or toolkit is None or toolkit.origin is None:
        return []
    library = native.build(
        "hotkernel_attention",
        *("--use_fast_math", "--expt-relaxed-constexpr", "--expt-extended-lambda"),
        "-DFLASHATTENTION_DISABLE_DROPOUT",
        f"-I{Path(__file__).with_name('flash_attn')}",
        f"-I{Path(toolkit.origin).parent / 'data/cutlass/include'}",
    )
    if library is None:
        return []
    library.launch.argtypes = (ctypes.POINTER(_Args), ctypes.c_void_p)
    for layer in layers:
        layer.impl = Grouped(layer.impl, library.launch)
    return [layer.impl for layer in layers]
