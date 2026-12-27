"""Packed XLM-R encoder for the local multilingual-e5-base search example."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from e5_precision import make_linear

_MAX_LENGTH = 512
_HEAD_WIDTH = 64
_BUDGETS = (16, 40, 56)


class _Layer:
    def __init__(self, layer: torch.nn.Module, precision: str) -> None:
        attention = layer.attention.self
        parts = attention.query, attention.key, attention.value
        self.qkv = make_linear(
            torch.cat([p.weight for p in parts]), torch.cat([p.bias for p in parts]), precision
        )
        self.heads = attention.num_attention_heads
        attention_out = layer.attention.output
        dense = (attention_out.dense, layer.intermediate.dense, layer.output.dense)
        self.out, self.expand, self.reduce = (
            make_linear(p.weight, p.bias, precision) for p in dense
        )
        self.norms = (attention_out.LayerNorm, layer.output.LayerNorm)

    def __call__(self, x: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        qkv = self.qkv(x).view(1, -1, 3, self.heads, _HEAD_WIDTH)
        q, k, v = qkv.unbind(2)
        # The prefix sums prevent attention across sentences, including unused graph slots.
        context = torch.ops.aten._efficient_attention_forward(  # noqa: SLF001
            q, k, v, None, offsets, offsets, _MAX_LENGTH, _MAX_LENGTH, 0.0, 0
        )[0]
        x = self.norms[0](self.out(context.reshape_as(x)).float() + x.float())
        y = self.expand(x.to(context.dtype))
        y = self.reduce(F.gelu(y))
        return self.norms[1](y.float() + x).to(context.dtype)


class PackedEncoder:
    """Reuse CUDA graphs across lengths and run larger batches eagerly."""

    def __init__(self, model: torch.nn.Module, precision: str, batch_size: int) -> None:
        """Pack projections and prepare device buffers before timing."""
        self.layers = [_Layer(layer, precision) for layer in model.encoder.layer]
        self.embedding = model.embeddings
        self.dtype = torch.float32 if precision == "fp32" else torch.float16
        self.backend = "Packed QKV, CUDA graphs with eager overflow · " + self.layers[0].qkv.backend
        self.rows = batch_size
        self.graphs = {
            budget * batch_size: self._capture(budget * batch_size) for budget in _BUDGETS
        }
        self._encode(self._inputs([[0, 2]], 3).cuda(), 1)

    def _capture(self, capacity: int) -> tuple[torch.Tensor, torch.cuda.CUDAGraph, torch.Tensor]:
        buffer = self._inputs([[0, 2]] * self.rows, capacity).cuda()
        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._encode(buffer, self.rows)
        torch.cuda.current_stream().wait_stream(stream)
        with torch.cuda.graph(graph, stream=stream):
            output = self._encode(buffer, self.rows)
        return buffer, graph, output

    @staticmethod
    def _inputs(rows: list[list[int]], capacity: int) -> torch.Tensor:
        tokens, positions, boundaries = [], [], [0]
        for row in rows:
            tokens.extend(row)
            positions.extend(range(2, 2 + len(row)))
            boundaries.append(len(tokens))
        # Distribute spare positions among independent short sequences for graph replay.
        remaining = capacity - len(tokens)
        count = len(rows)
        boundaries.extend(len(tokens) + remaining * i // count for i in range(1, count + 1))
        return torch.tensor(
            tokens + [1] * remaining + positions + [1] * remaining + boundaries, dtype=torch.int32
        )

    def _encode(self, storage: torch.Tensor, rows: int) -> torch.Tensor:
        n = (storage.numel() - 2 * rows - 1) // 2
        tokens, positions, offsets = storage.split([n, n, 2 * rows + 1])
        ids = tokens[None]
        state = self.embedding(
            input_ids=ids, position_ids=positions[None], token_type_ids=torch.zeros_like(ids)
        )[0].to(self.dtype)
        for layer in self.layers:
            state = layer(state, offsets)
        mean = torch.segment_reduce(state.float(), "mean", offsets=offsets.long(), unsafe=True)
        return F.normalize(mean[:rows], dim=1)

    def __call__(self, rows: list[list[int]]) -> torch.Tensor:
        """Return FP32 normalized vectors, valid until the next graph replay."""
        n = sum(map(len, rows))
        if len(rows) == self.rows:
            for capacity, (buffer, graph, output) in self.graphs.items():
                if n + self.rows <= capacity:
                    buffer.copy_(self._inputs(rows, capacity), non_blocking=True)
                    graph.replay()
                    return output
        return self._encode(self._inputs(rows, n + len(rows)).cuda(), len(rows))
