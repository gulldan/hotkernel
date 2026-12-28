"""Export multilingual E5 from token IDs to normalized vectors with standard ONNX operators."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from onnx import TensorProto, helper, numpy_helper

if TYPE_CHECKING:
    from torch import Tensor, nn


class _Encoder:
    def __init__(self, precision: str, width: int, heads: int) -> None:
        self.dtype = torch.float16 if precision == "fp16" else torch.float32
        self.model = helper.make_model(
            helper.make_graph([], "multilingual-e5-base", [], []),
            opset_imports=[helper.make_opsetid("", 17)],
            ir_version=9,
        )
        self.graph = self.model.graph
        for name in ("input_ids", "position_ids", "attention_mask"):
            self.graph.input.append(
                helper.make_tensor_value_info(name, TensorProto.INT32, ["batch", "length"])
            )
        self.graph.output.append(
            helper.make_tensor_value_info("embeddings", TensorProto.FLOAT, ["batch", width])
        )
        depth = width // heads
        self.constant("heads", [0, 0, heads, depth])
        self.constant("hidden", [0, 0, width])
        self.constant("attention_axes", [1, 2])
        self.constant("pool_axis", [2])
        self.constant("sequence_axis", [1])
        self.constant("scale", 1 / math.sqrt(depth))
        self.constant("penalty", -10000.0)
        self.constant("one", 1.0)
        self.constant("half", 0.5)
        self.constant("inv_sqrt_two", math.sqrt(0.5))
        self.constant("epsilon", 1e-12, dtype=torch.float32)

    def constant(
        self, name: str, value: float | list[int], *, dtype: torch.dtype | None = None
    ) -> None:
        data = torch.tensor(
            value, dtype=torch.int64 if isinstance(value, list) else dtype or self.dtype
        )
        self.graph.initializer.append(numpy_helper.from_array(data.numpy(), name=name))

    def weight(self, value: Tensor, *, dtype: torch.dtype | None = None) -> str:
        name = f"weight_{len(self.graph.initializer)}"
        array = value.detach().to(device="cpu", dtype=dtype or self.dtype).contiguous().numpy()
        self.graph.initializer.append(numpy_helper.from_array(array, name=name))
        return name

    def op(self, kind: str, *inputs: str, **attributes: float | list[int]) -> str:
        name = f"{kind}_{len(self.graph.node)}"
        self.graph.node.append(helper.make_node(kind, inputs, [name], name=name, **attributes))
        return name

    def cast(self, x: str, dtype: int) -> str:
        return self.op("Cast", x, to=dtype) if self.dtype == torch.float16 else x

    def norm(self, x: str, norm: nn.LayerNorm) -> str:
        return self.op(
            "LayerNormalization",
            x,
            self.weight(norm.weight, dtype=torch.float32),
            self.weight(norm.bias, dtype=torch.float32),
            epsilon=norm.eps,
        )

    def embed(self, block: nn.Module) -> str:
        words = self.op("Gather", self.weight(block.word_embeddings.weight), "input_ids")
        pos = self.op("Gather", self.weight(block.position_embeddings.weight), "position_ids")
        tokens = self.op("Add", words, self.weight(block.token_type_embeddings.weight[0]))
        return self.norm(self.cast(self.op("Add", tokens, pos), TensorProto.FLOAT), block.LayerNorm)

    def project(self, x: str, weight: Tensor, bias: Tensor) -> str:
        return self.op("Add", self.op("MatMul", x, self.weight(weight.T)), self.weight(bias))

    def attention(self, x: str, block: nn.Module, mask: str) -> str:
        attn = block.self
        projections = attn.query, attn.key, attn.value
        qkv = self.project(
            self.cast(x, TensorProto.FLOAT16),
            torch.cat([p.weight for p in projections]),
            torch.cat([p.bias for p in projections]),
        )
        parts = [f"{qkv}_{part}" for part in ("query", "key", "value")]
        self.graph.node.append(helper.make_node("Split", [qkv], parts, axis=-1))
        q, k, v = (self.op("Reshape", part, "heads") for part in parts)
        q = self.op("Transpose", q, perm=[0, 2, 1, 3])
        k = self.op("Transpose", k, perm=[0, 2, 3, 1])
        v = self.op("Transpose", v, perm=[0, 2, 1, 3])
        scores = self.op("MatMul", self.op("Mul", q, "scale"), k)
        weights = self.op("Softmax", self.op("Add", scores, mask), axis=-1)
        context = self.op("MatMul", weights, v)
        flat = self.op("Reshape", self.op("Transpose", context, perm=[0, 2, 1, 3]), "hidden")
        return self.residual(flat, x, block.output)

    def residual(self, x: str, skip: str, block: nn.Module) -> str:
        branch = self.project(x, block.dense.weight, block.dense.bias)
        return self.norm(
            self.op("Add", self.cast(branch, TensorProto.FLOAT), skip), block.LayerNorm
        )

    def layer(self, x: str, block: nn.Module, mask: str) -> str:
        state = self.attention(x, block.attention, mask)
        ff = block.intermediate.dense
        expanded = self.project(self.cast(state, TensorProto.FLOAT16), ff.weight, ff.bias)
        erf = self.op("Erf", self.op("Mul", expanded, "inv_sqrt_two"))
        gelu = self.op("Mul", self.op("Mul", expanded, "half"), self.op("Add", erf, "one"))
        return self.residual(gelu, state, block.output)

    def build(self, model: nn.Module) -> bytes:
        valid = self.op("Cast", "attention_mask", to=TensorProto.FLOAT)
        padding = self.op("Sub", "one", self.cast(valid, TensorProto.FLOAT16))
        mask = self.op("Unsqueeze", self.op("Mul", padding, "penalty"), "attention_axes")
        x = self.embed(model.embeddings)
        for block in model.encoder.layer:
            x = self.layer(x, block, mask)
        weights = self.op("Unsqueeze", valid, "pool_axis")
        total = self.op("ReduceSum", self.op("Mul", x, weights), "sequence_axis", keepdims=0)
        count = self.op("ReduceSum", weights, "sequence_axis", keepdims=0)
        mean = self.op("Div", total, count)
        length = self.op("ReduceL2", mean, axes=[1], keepdims=1)
        denom = self.op("Max", length, "epsilon")
        self.graph.node.append(helper.make_node("Div", [mean, denom], ["embeddings"]))
        return bytes(self.model.SerializeToString())


def build_onnx(model: nn.Module, precision: str) -> bytes:
    """Build the E5 inference graph for padded INT32 inputs and FP32 normalized outputs."""
    if precision not in {"fp32", "fp16"}:
        msg = "ONNX export requires fp32 or fp16"
        raise ValueError(msg)
    config = model.config
    return _Encoder(precision, config.hidden_size, config.num_attention_heads).build(model)
