"""Exercise the isolated worker with independent weights and batch layouts."""

from __future__ import annotations

import os

import pytest

pytestmark = pytest.mark.skipif(
    os.getenv("HOTKERNEL_TEST_DENSE_CUDA") != "1",
    reason="Requires a CUDA BF16 device and the vLLM worker environment",
)


@pytest.mark.parametrize(
    ("n", "k"),
    [(80, 192), (352, 768), (768, 1536), (1536, 640), (2816, 2048), (8192, 1024), (32768, 768)],
)
def test_projection_matches_every_bf16_bit(n: int, k: int) -> None:
    import torch  # noqa: PLC0415
    from vllm.model_executor.determinism.batch_invariant import matmul_persistent  # noqa: PLC0415

    from hotkernel.workers import hotkernel_dense as dense  # noqa: PLC0415

    generator = torch.Generator(device="cuda").manual_seed(42)
    options = {"dtype": torch.bfloat16, "device": "cuda", "generator": generator}
    weight = torch.randn((n, k), **options)
    sizes = (1, 3, 7, 15, 16, 17, 29, 32, 63, 64, 65, 129, 255, 513, 1023, 1024, 1513, 2049, 4096)
    for m in sizes:
        x = torch.randn((m, k), **options)
        expected = matmul_persistent(x, weight.t())
        actual = torch.ops.hotkernel_dense.project(x, weight)
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16)), (m, n, k)
    assert (n, k) in dense._launched


def test_only_supported_operations_are_replaced() -> None:
    import torch  # noqa: PLC0415
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod  # noqa: PLC0415
    from vllm.model_executor.layers.vocab_parallel_embedding import (  # noqa: PLC0415
        UnquantizedEmbeddingMethod,
    )

    from hotkernel.workers import hotkernel_dense as dense  # noqa: PLC0415

    class Custom(UnquantizedLinearMethod):
        pass

    weight = torch.randn((384, 256), device="cuda", dtype=torch.bfloat16)
    model = torch.nn.ModuleList()
    for method, matrix in (
        (UnquantizedLinearMethod(), weight),
        (UnquantizedEmbeddingMethod(), weight),
        (Custom(), weight),
        (UnquantizedLinearMethod(), weight[:31]),
        (UnquantizedLinearMethod(), weight.t()),
        (UnquantizedLinearMethod(), weight.float()),
        (UnquantizedLinearMethod(), weight.cpu()),
        (UnquantizedLinearMethod(), weight[:, :32].contiguous()),
    ):
        layer = torch.nn.Module()
        layer.quant_method = method
        layer.weight = matrix
        model.append(layer)
    original = [layer.quant_method for layer in model]
    assert dense._install(model) == 2
    assert [layer.quant_method for layer in model[2:]] == original[2:]
    assert model[0].weight is model[1].weight is weight
    ids = torch.tensor([0, 3, 8], device="cuda")
    assert torch.equal(model[1].quant_method.embedding(model[1], ids), weight[ids])
    x = weight[:9]
    for inputs, bias in (
        (x, None),
        (x, x.new_ones(weight.shape[0])),
        (x.unsqueeze(0), None),
        (x[::2], None),
    ):
        actual = model[0].quant_method.apply(model[0], inputs, bias)
        expected = original[0].apply(model[0], inputs, bias)
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    with pytest.raises(ValueError, match="width"):
        dense._project(x[:, :-1], weight)
    with pytest.raises(ValueError, match="weight"):
        dense._project(x, weight.t())
