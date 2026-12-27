"""Run numerical and graph replay checks in the GPU interpreter with local E5 weights."""

import argparse
import sys
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from e5_encoder import PackedEncoder
from e5_precision import make_linear

_MIN_COSINE = {"fp32": 0.99999, "fp16": 0.999, "fp8": 0.98, "int8": 0.98}


def _check_projection(precision: str) -> None:
    # Odd matrix dimensions, a zero row and zero output channel exercise both padding and scales.
    weight = torch.randn((97, 139), device="cuda") / 10
    weight[0].zero_()
    bias = torch.randn(97, device="cuda") / 10
    x = torch.randn(37, 139, device="cuda")
    x[-1].zero_()
    encode = make_linear(weight, bias, precision)
    y = encode(x if precision == "fp32" else x.half())
    expected = torch.addmm(bias, x, weight.T)
    if (
        not torch.isfinite(y).all()
        or torch.cosine_similarity(y.float(), expected).min() < _MIN_COSINE[precision]
    ):
        msg = f"{precision} projection failed"
        raise AssertionError(msg)
    torch.testing.assert_close(y[-1], bias.to(y.dtype))
    torch.testing.assert_close(y[:, 0], bias[0].to(y.dtype).expand(len(x)))


def _check_replay(model: torch.nn.Module, tokenizer: AutoTokenizer) -> None:
    encoder = PackedEncoder(model, "fp32", 4)
    for count, words in [(4, 4), (4, 25), (4, 43), (4, 101), (2, 9), (4, 6), (1, 520)]:
        texts = ["query: " + "hello " * (words + index) for index in range(count)]
        inputs = tokenizer(
            texts, truncation=True, max_length=512, padding=True, return_tensors="pt"
        ).to("cuda")
        mask = inputs["attention_mask"]
        state = model(**inputs).last_hidden_state
        mean = (state * mask[..., None]).sum(1) / mask.sum(1)[:, None]
        ids = tokenizer(texts, truncation=True, max_length=512)["input_ids"]
        torch.testing.assert_close(
            encoder(ids), torch.nn.functional.normalize(mean, dim=1), rtol=1e-5, atol=2e-5
        )


def main() -> None:
    """Exercise the E5 example without importing Torch into HotKernel itself."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    torch.manual_seed(17)
    with torch.inference_mode():
        for precision in _MIN_COSINE:
            _check_projection(precision)
            print(precision.upper(), "projection passed")
        model = AutoModel.from_pretrained(args.model, local_files_only=True, dtype=torch.float32)
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        _check_replay(model.eval().cuda(), tokenizer)
        print("Graph replay, mixed lengths, overflow and partial batches passed")


if __name__ == "__main__":
    main()
