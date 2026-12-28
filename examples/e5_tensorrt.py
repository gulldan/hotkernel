"""Build a strongly typed E5 TensorRT plan and execute it on CUDA tensors."""

from __future__ import annotations

import tensorrt as trt
import torch

_LOGGER = trt.Logger(trt.Logger.WARNING)
_INPUTS = ("input_ids", "position_ids", "attention_mask")
_MAX_LENGTH = 512
_OPT_LENGTH = 32
_ALIGNMENT_BYTES = 256
_MATRIX_RANK = 2


def build_plan(graph: bytes, max_batch: int) -> bytes:
    """Compile the exact ONNX dtypes for this GPU, including partial batches."""
    if max_batch < 1:
        msg = "TensorRT requires a positive maximum batch size"
        raise ValueError(msg)
    builder = trt.Builder(_LOGGER)
    flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, _LOGGER)
    if not parser.parse(graph):
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        msg = "TensorRT rejected the E5 graph. " + " ".join(errors)
        raise ValueError(msg)
    profile = builder.create_optimization_profile()
    for name in _INPUTS:
        profile.set_shape(name, (1, 1), (max_batch, _OPT_LENGTH), (max_batch, _MAX_LENGTH))
    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    if config.add_optimization_profile(profile) < 0:
        msg = "TensorRT could not register the E5 optimization profile"
        raise RuntimeError(msg)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        msg = "TensorRT could not compile the E5 encoder"
        raise RuntimeError(msg)
    return bytes(plan)


class TensorRTEncoder:
    """Run a locally built plan using a dedicated stream and named GPU buffers."""

    def __init__(self, plan: bytes, precision: str) -> None:
        """Create fresh execution state for one benchmark candidate."""
        from e5_encoder import pack_dense  # noqa: PLC0415 -- exporting a plan needs no Triton

        self.pack = pack_dense
        self.runtime = trt.Runtime(_LOGGER)
        self.engine = self.runtime.deserialize_cuda_engine(plan)
        if self.engine is None:
            msg = "TensorRT could not load the locally compiled E5 plan"
            raise RuntimeError(msg)
        if any(self.engine.get_tensor_dtype(name) != trt.int32 for name in _INPUTS) or (
            self.engine.get_tensor_dtype("embeddings") != trt.float32
        ):
            msg = "Expected INT32 inputs and FP32 embeddings"
            raise ValueError(msg)
        self.context = self.engine.create_execution_context()
        if self.context is None:
            msg = "TensorRT could not create an execution context"
            raise RuntimeError(msg)
        self.stream = torch.cuda.Stream()
        self.backend = f"TensorRT {trt.__version__} · {precision.upper()} · TF32 off"

    def __call__(self, storage: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Run the full encoder without staging vectors through host memory."""
        current = torch.cuda.current_stream()
        if current.device != self.stream.device:
            msg = "The active CUDA device differs from the TensorRT engine device"
            raise ValueError(msg)
        if mask.ndim != _MATRIX_RANK or storage.shape != (2, *mask.shape):
            msg = "Expected two ID matrices and a matching attention mask"
            raise ValueError(msg)
        inputs = (*storage.unbind(0), mask)
        for name, data in zip(_INPUTS, inputs, strict=True):
            if (
                data.device != current.device
                or data.dtype != torch.int32
                or not data.is_contiguous()
                or data.data_ptr() % _ALIGNMENT_BYTES
            ):
                msg = f"TensorRT requires an aligned, contiguous CUDA INT32 buffer for {name}"
                raise ValueError(msg)
            if not self.context.set_input_shape(name, tuple(data.shape)):
                msg = f"TensorRT rejected {name} with shape {tuple(data.shape)}"
                raise ValueError(msg)
            if not self.context.set_tensor_address(name, data.data_ptr()):
                msg = f"TensorRT could not bind {name}"
                raise RuntimeError(msg)
        shape = tuple(self.context.get_tensor_shape("embeddings"))
        out = torch.empty(shape, device=current.device, dtype=torch.float32)
        if not self.context.set_tensor_address("embeddings", out.data_ptr()):
            msg = "TensorRT could not bind the embedding output"
            raise RuntimeError(msg)
        self.stream.wait_stream(current)
        try:
            if not self.context.execute_async_v3(self.stream.cuda_stream):
                msg = "TensorRT could not enqueue E5 inference"
                raise RuntimeError(msg)
        finally:
            current.wait_stream(self.stream)
        return out
