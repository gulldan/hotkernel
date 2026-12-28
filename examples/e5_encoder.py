"""Packed XLM-R encoder for the local multilingual-e5-base search example."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from e5_norm import add_norm
from e5_precision import make_linear

_MAX_LENGTH = 512
_HEAD_WIDTH = 64
_BUDGETS = (12, 16, 24, 32, 36, 40, 44, 48, 56)
_GRAPH_LENGTH = 128
_SINGLE_BUDGETS = (8, 16, 24, 32, 40, 48, 56, 64, 80, 96, _GRAPH_LENGTH)
_PAD = 1


class _Layer:
    def __init__(self, layer: torch.nn.Module, precision: str) -> None:
        attention = layer.attention.self
        parts = attention.query, attention.key, attention.value
        self.qkv = make_linear(
            torch.cat([p.weight for p in parts]), torch.cat([p.bias for p in parts]), precision
        )
        self.heads = attention.num_attention_heads
        attention_out = layer.attention.output
        out, expand, reduce = attention_out.dense, layer.intermediate.dense, layer.output.dense
        self.out = make_linear(out.weight, out.bias, precision)
        self.expand = make_linear(expand.weight, expand.bias, precision, gelu=True)
        self.reduce = make_linear(reduce.weight, reduce.bias, precision)
        self.norms = (attention_out.LayerNorm, layer.output.LayerNorm)

    def __call__(
        self, x: torch.Tensor, queries: torch.Tensor, keys: torch.Tensor, longest: int
    ) -> torch.Tensor:
        qkv = self.qkv(x).view(1, -1, 3, self.heads, _HEAD_WIDTH)
        q, k, v = qkv.unbind(2)
        context = torch.ops.aten._efficient_attention_forward(  # noqa: SLF001
            q, k, v, None, queries, keys, longest, longest, 0.0, 0
        )[0]
        y, skip = add_norm(self.out(context.view_as(x)), x, self.norms[0], keep=True)
        branch = self.reduce(self.expand(y))
        return add_norm(branch, skip, self.norms[1], keep=False)[0]


def _extra_segments(rows: int, capacity: int) -> int:
    return 0 if rows == 1 else (capacity + _GRAPH_LENGTH - 1) // _GRAPH_LENGTH


def _inputs(rows: list[list[int]], capacity: int | None = None) -> torch.Tensor:
    tokens, positions, boundaries = [], [], [0]
    for row in rows:
        tokens.extend(row)
        if _PAD in row:
            # XLM-R skips literal padding tokens when assigning absolute positions.
            position = _PAD
            for token in row:
                position += int(token != _PAD)
                positions.append(position if token != _PAD else _PAD)
        else:
            positions.extend(range(2, 2 + len(row)))
        boundaries.append(len(tokens))
    padding = []
    if capacity is not None:
        remaining = capacity - len(tokens)
        padding = [_PAD] * remaining
        if extra := _extra_segments(len(rows), capacity):
            boundaries.extend(len(tokens) + remaining * i // extra for i in range(1, extra + 1))
        else:
            # A single padded query attends only to real keys. Keep both offsets in the upload.
            boundaries.extend((0, capacity))
    return torch.tensor(tokens + padding + positions + padding + boundaries, dtype=torch.int32)


def pack_dense(rows: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
    """Upload three contiguous INT32 tensors with 256-byte aligned starting addresses."""
    stride = max(map(len, rows))
    size = len(rows) * stride
    padded = [row + [_PAD] * (stride - len(row)) for row in rows]
    mask = torch.tensor([i < len(row) for row in rows for i in range(stride)], dtype=torch.int32)
    alignment = 256 // mask.element_size()
    pitch = ((size + alignment - 1) // alignment) * alignment
    storage = torch.zeros((3, pitch), dtype=torch.int32)
    storage[:2, :size] = _inputs(padded)[: 2 * size].view(2, size)
    storage[2, :size] = mask
    device = storage.cuda(non_blocking=True)[:, :size].view(3, len(rows), stride)
    return device[:2], device[2]


def pack_tokens(rows: list[list[int]]) -> torch.Tensor:
    """Upload unpadded token IDs, position IDs and sequence boundaries in one transfer."""
    return _inputs(rows).cuda(non_blocking=True)


class PackedEncoder:
    """Reuse CUDA graphs across lengths and run larger batches eagerly."""

    def __init__(
        self, model: torch.nn.Module, precision: str, batch_size: int, *, graphs: bool = True
    ) -> None:
        """Pack projections and prepare device buffers before timing."""
        self.layers = [_Layer(layer, precision) for layer in model.encoder.layer]
        self.embedding = model.embeddings
        self.dtype = torch.float32 if precision in {"fp32", "fp16x3"} else torch.float16
        self.rows = batch_size
        budgets = _SINGLE_BUDGETS if batch_size == 1 else _BUDGETS
        self.graphs = {
            budget * batch_size: self._capture(budget * batch_size) for budget in budgets if graphs
        }
        path = "CUDA graphs" if graphs else "GPU inputs"
        self.backend = f"Packed QKV, fused residual norm, {path} · {self.layers[0].qkv.backend}"
        # Exercise the long projection path before timing even when the first batches are short.
        self.encode_device(pack_tokens([[0, *([5] * 318), 2]]), 1)

    def _capture(self, capacity: int) -> tuple[torch.Tensor, torch.cuda.CUDAGraph, torch.Tensor]:
        buffer = _inputs([[0, 2]] * self.rows, capacity).cuda()
        longest = min(capacity, _GRAPH_LENGTH)
        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._encode(buffer, self.rows, capacity, longest)
        torch.cuda.current_stream().wait_stream(stream)
        with torch.cuda.graph(graph, stream=stream):
            output = self._encode(buffer, self.rows, capacity, longest)
        return buffer, graph, output

    def encode_device(self, storage: torch.Tensor, rows: int) -> torch.Tensor:
        """Consume the CUDA tensor from pack_tokens without staging it in a graph buffer."""
        n = (storage.numel() - rows - 1) // 2
        return self._encode(storage, rows, n, min(n, _MAX_LENGTH))

    def _encode(self, storage: torch.Tensor, rows: int, n: int, longest: int) -> torch.Tensor:
        tokens, positions, offsets = storage.split([n, n, storage.numel() - 2 * n])
        query_offsets = offsets
        if rows == 1 and offsets.numel() > rows + 1:
            offsets, query_offsets = offsets.chunk(2)
        ids = tokens[None]
        state = self.embedding(
            input_ids=ids, position_ids=positions[None], token_type_ids=torch.zeros_like(ids)
        )[0].to(self.dtype)
        for layer in self.layers:
            state = layer(state, query_offsets, offsets, longest)
        mean = torch.segment_reduce(state.float(), "mean", offsets=offsets, unsafe=True)
        return F.normalize(mean[:rows], dim=1)

    def __call__(self, rows: list[list[int]]) -> torch.Tensor:
        """Return FP32 normalized vectors, valid until the next graph replay."""
        n = sum(map(len, rows))
        if len(rows) == self.rows and max(map(len, rows)) <= _GRAPH_LENGTH:
            for capacity, (buffer, graph, output) in self.graphs.items():
                extra = _extra_segments(self.rows, capacity)
                if n + extra <= capacity:
                    buffer.copy_(_inputs(rows, capacity), non_blocking=True)
                    graph.replay()
                    return output
        return self.encode_device(pack_tokens(rows), len(rows))
