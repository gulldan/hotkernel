"""Run numerical and graph replay checks in the GPU interpreter with local E5 weights."""

import argparse
import copy
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from e5_encoder import PackedEncoder, pack_tokens
from e5_norm import add_norm
from e5_precision import make_linear
from e5_search import _host_topk

from hotkernel.device.arch import precision_plan

_MIN_COSINE = {"fp32": 0.99999, "fp16": 0.999, "fp8": 0.98, "int8": 0.98, "fp16x3": 0.99999}


def _check_projection(precision: str, shape: tuple[int, int, int] = (37, 139, 97)) -> None:
    # Odd matrix dimensions, a zero row and zero output channel exercise both padding and scales.
    rows, width, channels = shape
    weight = torch.randn((channels, width), device="cuda") / width**0.5
    weight[0].zero_()
    bias = torch.randn(channels, device="cuda") / 10
    x = torch.randn(rows, width, device="cuda")
    x[-1].zero_()
    encode = make_linear(weight, bias, precision)
    y = encode(x if precision in {"fp32", "fp16x3"} else x.half())
    expected = torch.addmm(bias, x, weight.T)
    if precision == "fp16x3":
        torch.testing.assert_close(y, expected, rtol=1e-5, atol=2e-5)
        activated = make_linear(weight, bias, precision, gelu=True)(x)
        torch.testing.assert_close(
            activated, torch.nn.functional.gelu(expected), rtol=1e-5, atol=2e-5
        )
        print(f"FP16x3 {shape} max absolute error {(y - expected).abs().max().item():.3g}")
    if (
        not torch.isfinite(y).all()
        or torch.cosine_similarity(y.float(), expected).min() < _MIN_COSINE[precision]
    ):
        msg = f"{precision} projection failed"
        raise AssertionError(msg)
    torch.testing.assert_close(y[-1], bias.to(y.dtype))
    torch.testing.assert_close(y[:, 0], bias[0].to(y.dtype).expand(len(x)))


def _check_norm() -> None:
    norm = torch.nn.LayerNorm(768, device="cuda")
    norm.weight.uniform_(0.5, 1.5)
    norm.bias.uniform_(-0.2, 0.2)
    for dtype in (torch.float16, torch.float32):
        branch = torch.randn(7, 768, device="cuda", dtype=dtype)
        residual = torch.randn_like(branch)
        for keep in (True, False):
            expected = norm(branch.float() + residual.float())
            output, residual = add_norm(branch, residual, norm, keep=keep)
            torch.testing.assert_close(output, expected.to(dtype))
            if keep:
                torch.testing.assert_close(residual, expected)


def _check_topk() -> None:
    for rows in (1, 3, 16):
        scores = torch.randn(rows, 257, device="cuda", dtype=torch.float32)
        expected = tuple(t.cpu() for t in torch.topk(scores, 5, dim=1))
        result = _host_topk(scores)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        torch.testing.assert_close(copy.deepcopy(result), expected, rtol=0, atol=0)


def _check_replay(model: torch.nn.Module, tokenizer: AutoTokenizer) -> None:
    encoder = PackedEncoder(model, "fp32", 4)
    batches = []
    for count, words in [(4, 4), (4, 25), (4, 43), (4, 101), (2, 9), (4, 6), (1, 520)]:
        texts = ["query: " + "hello " * (words + index) for index in range(count)]
        batches.append(tokenizer(texts, truncation=True, max_length=512)["input_ids"])
    # The 14 fixed tokens include a literal <pad>. Vary the last neighbor across graph limits.
    fixed = [[0, 123, 2], [0, 151, 1, 87, 2], [0, 72, 42, 82, 71, 2]]
    batches.extend(
        [*fixed, [0, *([length] * (length - 2)), 2]] for length in (33, 34, 128, 129, 512, 33)
    )
    for ids in batches:
        inputs = tokenizer.pad({"input_ids": ids}, padding=True, return_tensors="pt").to("cuda")
        mask = inputs["attention_mask"]
        state = model(**inputs).last_hidden_state
        mean = (state * mask[..., None]).sum(1) / mask.sum(1)[:, None]
        expected = torch.nn.functional.normalize(mean, dim=1)
        torch.testing.assert_close(encoder(ids), expected, rtol=1e-5, atol=2e-5)
        device = encoder.encode_device(pack_tokens(ids), len(ids))
        torch.testing.assert_close(device, expected, rtol=1e-5, atol=2e-5)


def _check_single(model: torch.nn.Module) -> None:
    encoder = PackedEncoder(model, "fp32", 1)
    limits = (
        (8, 8),
        (9, 16),
        (56, 56),
        (57, 64),
        (65, 80),
        (97, 128),
        (128, 128),
        (129, None),
        (3, 8),
    )
    for length, capacity in limits:
        tokens = [0, *([length] * (length - 2)), 2]
        ids = torch.tensor([tokens], device="cuda")
        state = model(input_ids=ids, attention_mask=torch.ones_like(ids)).last_hidden_state
        expected = torch.nn.functional.normalize(state.mean(1), dim=1)
        actual = encoder([tokens])
        replayed = next((n for n, (_, _, out) in encoder.graphs.items() if out is actual), None)
        if replayed != capacity:
            msg = f"Unexpected single-query replay path for {length} tokens"
            raise AssertionError(msg)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-5)


def _engines(model: torch.nn.Module, args: argparse.Namespace) -> Iterator[tuple[str, Any]]:
    if args.onnx:
        from e5_onnx import OnnxEncoder, PortableEncoder  # noqa: PLC0415 -- optional runtimes

        for dtype in ("fp32", "fp16"):
            yield dtype, OnnxEncoder(model, f"onnx-{dtype}")
            yield dtype, PortableEncoder(model, f"onnx-{dtype}")
    if args.tensorrt:
        from e5_export import build_onnx  # noqa: PLC0415
        from e5_tensorrt import TensorRTEncoder, build_plan  # noqa: PLC0415

        for dtype in ("fp32", "fp16"):
            plan = build_plan(build_onnx(model, dtype), max_batch=3)
            yield dtype, TensorRTEncoder(plan, dtype)


def _check_engines(
    model: torch.nn.Module, tokenizer: AutoTokenizer, args: argparse.Namespace
) -> None:
    rows = [[0, 83, 2], [0, 14, 1, 37, 2], [0, *([122] * 119), 2]]
    longest = [[0, *([49] * 510), 2]]
    for precision, encoder in _engines(model, args):
        for batch in (rows, rows[:1], rows[1:], longest, rows):
            data = tokenizer.pad({"input_ids": batch}, padding=True, return_tensors="pt").to("cuda")
            mask = data["attention_mask"]
            state = model(**data).last_hidden_state
            mean = (state * mask[..., None]).sum(1) / mask.sum(1)[:, None]
            expected = torch.nn.functional.normalize(mean, dim=1)
            inputs = encoder.pack(batch)
            outputs = [encoder(*inputs) for _ in range(3)]
            for output in outputs:
                if precision == "fp32":
                    torch.testing.assert_close(output, expected, rtol=1e-5, atol=2e-5)
                elif not (torch.cosine_similarity(output, expected) >= _MIN_COSINE["fp16"]).all():
                    msg = f"{encoder.backend} failed the FP16 embedding check"
                    raise AssertionError(msg)
        print(f"{encoder.backend} {precision} passed alternating input shapes")
        del encoder


def main() -> None:
    """Exercise the E5 example without importing Torch into HotKernel itself."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--onnx", action="store_true", help="Test ONNX Runtime on CUDA as well.")
    parser.add_argument("--tensorrt", action="store_true", help="Compile and check TensorRT plans.")
    args = parser.parse_args()
    torch.manual_seed(17)
    torch.set_float32_matmul_precision("highest")
    with torch.inference_mode():
        major, minor = torch.cuda.get_device_capability()
        plan = precision_plan(f"sm_{major}{minor}", compensated=True)
        for precision in plan["suggested"]:
            _check_projection(precision)
            print(precision.upper(), "projection passed")
        if "fp16x3" in plan["suggested"]:
            for shape in [(37, 97, 139), (320, 768, 2304), (257, 3072, 768)]:
                _check_projection("fp16x3", shape)
        _check_norm()
        _check_topk()
        print("Residual LayerNorm, CPU top-5 and output snapshots passed")
        model = AutoModel.from_pretrained(args.model, local_files_only=True, dtype=torch.float32)
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        _check_replay(model.eval().cuda(), tokenizer)
        _check_single(model)
        _check_engines(model, tokenizer, args)
        print("Graph replay, CUDA inputs, inline padding, overflow and partial batches passed")


if __name__ == "__main__":
    main()
