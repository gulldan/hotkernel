"""Fused ONNX Runtime CUDA encoder for multilingual E5, using the same local weights."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F
from e5_encoder import _inputs, pack_dense
from e5_export import build_onnx
from onnx import helper, numpy_helper

if TYPE_CHECKING:
    from torch import Tensor

_DOMAIN = "com.microsoft"


class _Graph:
    def __init__(self, dtype: torch.dtype) -> None:
        self.dtype = dtype
        self.packed = dtype == torch.float16
        self.nodes: list[onnx.NodeProto] = []
        self.weights: list[onnx.TensorProto] = []

    def weight(self, value: Tensor) -> str:
        name = f"w{len(self.weights)}"
        array = value.detach().to(dtype=self.dtype, device="cpu").contiguous().numpy()
        self.weights.append(numpy_helper.from_array(array, name=name))
        return name

    def op(self, kind: str, *inputs: str, **attributes: float) -> str:
        name = f"{kind}_{len(self.nodes)}"
        domain = "" if kind == "MatMul" else _DOMAIN
        self.nodes.append(helper.make_node(kind, inputs, [name], domain=domain, **attributes))
        return name

    def residual(self, x: str, skip: str, block: torch.nn.Module) -> str:
        norm = block.LayerNorm
        branch = self.op("MatMul", x, self.weight(block.dense.weight.T))
        return self.op(
            "SkipLayerNormalization",
            branch,
            skip,
            self.weight(norm.weight),
            self.weight(norm.bias),
            self.weight(block.dense.bias),
            epsilon=norm.eps,
        )

    def layer(self, state: str, layer: torch.nn.Module) -> str:
        attn = layer.attention.self
        qkv = attn.query, attn.key, attn.value
        context = self.op(
            "PackedAttention" if self.packed else "Attention",
            state,
            self.weight(torch.cat([p.weight for p in qkv]).T),
            self.weight(torch.cat([p.bias for p in qkv])),
            *(("token_offset", "boundaries") if self.packed else ("mask",)),
            num_heads=attn.num_attention_heads,
        )
        y = self.residual(context, state, layer.attention.output)
        ff = layer.intermediate.dense
        expanded = self.op("MatMul", y, self.weight(ff.weight.T))
        activated = self.op("BiasGelu", expanded, self.weight(ff.bias))
        return self.residual(activated, y, layer.output)

    def build(self, model: torch.nn.Module) -> bytes:
        state = "embeddings"
        for layer in model.encoder.layer:
            state = self.layer(state, layer)
        dtype = onnx.TensorProto.FLOAT if self.dtype == torch.float32 else onnx.TensorProto.FLOAT16
        grid = ["batch", "length"]
        dims = ["tokens"] if self.packed else grid
        shape = [*dims, model.config.hidden_size]
        inputs = [helper.make_tensor_value_info("embeddings", dtype, shape)]
        masks = {"token_offset": grid, "boundaries": ["offsets"]} if self.packed else {"mask": grid}
        for name, dims in masks.items():
            inputs.append(helper.make_tensor_value_info(name, onnx.TensorProto.INT32, dims))
        outputs = [helper.make_tensor_value_info(state, dtype, shape)]
        graph = helper.make_graph(self.nodes, "E5", inputs, outputs, self.weights)
        return bytes(
            helper.make_model(
                graph,
                opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(_DOMAIN, 1)],
                ir_version=9,
            ).SerializeToString()
        )


def _pack(rows: list[list[int]]) -> tuple[Tensor, Tensor]:
    """Map real tokens to their original positions, followed by the unused padding slots."""
    stride = max(map(len, rows))
    real, padding = [], []
    for i, row in enumerate(rows):
        start = i * stride
        stop = start + len(row)
        real.extend(range(start, stop))
        padding.extend(range(stop, start + stride))
    tokens = _inputs(rows)
    layout = torch.tensor(real + padding, dtype=torch.int32)
    storage = torch.cat((tokens, layout)).cuda(non_blocking=True)
    return storage[: tokens.numel()], storage[tokens.numel() :].view(len(rows), stride)


_TYPES = {torch.float16: np.float16, torch.float32: np.float32, torch.int32: np.int32}


class _CudaSession:
    def __init__(self, graph: bytes) -> None:
        self.stream = torch.cuda.Stream()
        self.device = torch.cuda.current_device()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        cuda = {
            "device_id": self.device,
            "user_compute_stream": str(self.stream.cuda_stream),
            "use_tf32": "0",
        }
        self.session = ort.InferenceSession(
            graph,
            sess_options=options,
            providers=[("CUDAExecutionProvider", cuda)],
        )
        active = self.session.get_provider_options().get("CUDAExecutionProvider", {})
        if active.get("has_user_compute_stream") != "1" or active.get("use_tf32") != "0":
            msg = "ONNX Runtime must use the requested CUDA stream with TF32 disabled"
            raise NotImplementedError(msg)
        self.output = self.session.get_outputs()[0].name
        self.run = ort.RunOptions()
        self.run.add_run_config_entry("disable_synchronize_execution_providers", "1")

    def run_into(self, inputs: dict[str, Tensor], out: Tensor) -> None:
        current = torch.cuda.current_stream()
        if current.device != self.stream.device:
            msg = "The active CUDA device differs from the ONNX session device"
            raise ValueError(msg)
        io = self.session.io_binding()
        for name, tensor in (*inputs.items(), (self.output, out)):
            if tensor.device != current.device or not tensor.is_contiguous():
                msg = f"ONNX Runtime requires a contiguous buffer on {current.device} for {name}"
                raise ValueError(msg)
        for name, tensor in inputs.items():
            io.bind_input(
                name, "cuda", self.device, _TYPES[tensor.dtype], tensor.shape, tensor.data_ptr()
            )
        io.bind_output(
            self.output, "cuda", self.device, _TYPES[out.dtype], out.shape, out.data_ptr()
        )
        self.stream.wait_stream(current)
        try:
            self.session.run_with_iobinding(io, self.run)
        finally:
            current.wait_stream(self.stream)


class PortableEncoder:
    """Run the complete standard ONNX graph used for TensorRT conversion."""

    pack = staticmethod(pack_dense)

    def __init__(self, model: torch.nn.Module, precision: str) -> None:
        """Prepare the exported graph for direct comparison with TensorRT."""
        self.session = _CudaSession(build_onnx(model, precision.removeprefix("onnx-")))
        self.width = model.config.hidden_size
        self.backend = f"ONNX Runtime {ort.__version__} CUDA · standard ONNX · full encoder"

    def __call__(self, storage: Tensor, layout: Tensor) -> Tensor:
        """Produce normalized FP32 vectors on the device."""
        ids, pos = storage.unbind(0)
        out = torch.empty((len(layout), self.width), device=storage.device, dtype=torch.float32)
        self.session.run_into(
            {"input_ids": ids, "position_ids": pos, "attention_mask": layout}, out
        )
        return out


class OnnxEncoder:
    """Run fused transformer blocks between PyTorch embeddings and pooling on CUDA."""

    def __init__(self, model: torch.nn.Module, precision: str) -> None:
        """Fuse the encoder blocks in memory and bind the session to the active device."""
        self.embedding = model.embeddings
        self.dtype = torch.float32 if precision == "onnx-fp32" else torch.float16
        # Unfused FP32 PackedAttention reads a validation flag on the host in each layer.
        graph = _Graph(self.dtype)
        self.packed = graph.packed
        self.pack = _pack if self.packed else pack_dense
        self.session = _CudaSession(graph.build(model))
        attention = "PackedAttention" if self.packed else "Attention"
        self.backend = (
            f"ONNX Runtime {ort.__version__} CUDA · {attention}, "
            "BiasGelu and SkipLayerNormalization"
        )

    def __call__(self, storage: Tensor, layout: Tensor) -> Tensor:
        """Bind contiguous CUDA inputs and a fresh output, retaining them through enqueue."""
        if self.packed:
            n = (storage.numel() - len(layout) - 1) // 2
            tokens, positions, offsets = storage.split([n, n, len(layout) + 1])
            ids, pos = tokens[None], positions[None]
            masks = {"token_offset": layout, "boundaries": offsets}
        else:
            ids, pos = storage.unbind(0)
            masks = {"mask": layout}
        x = self.embedding(input_ids=ids, position_ids=pos, token_type_ids=torch.zeros_like(ids))
        x = (x[0] if self.packed else x).to(self.dtype)
        out = torch.empty_like(x)
        self.session.run_into({"embeddings": x, **masks}, out)
        if self.packed:
            mean = torch.segment_reduce(
                out.float(), "mean", offsets=masks["boundaries"], unsafe=True
            )
        else:
            mean = (out * layout[..., None]).sum(1) / layout.sum(1, keepdim=True)
        return F.normalize(mean, dim=1)
