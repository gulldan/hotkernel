"""Exercise the isolated worker with independent weights and batch layouts."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    import torch

pytestmark = pytest.mark.skipif(
    os.getenv("HOTKERNEL_TEST_DENSE_CUDA") != "1",
    reason="Requires a CUDA BF16 device and the vLLM worker environment",
)


@pytest.mark.parametrize(("decode", "prefill"), [(True, False), (False, False), (False, True)])
def test_packed_dispatch_keeps_native_weights_and_respects_budget(
    *, decode: bool, prefill: bool
) -> None:
    import torch  # noqa: PLC0415
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod  # noqa: PLC0415

    from hotkernel.workers import hotkernel_dense as dense  # noqa: PLC0415

    sms = torch.cuda.get_device_properties(0).multi_processor_count
    layers = torch.nn.ModuleList()
    for _ in range(5):
        layer = torch.nn.Linear(256, 512, bias=False, device="cuda", dtype=torch.bfloat16)
        layer.quant_method = UnquantizedLinearMethod()
        layers.append(layer)
    layers[1].weight = layers[0].weight
    layers[2].bias = torch.nn.Parameter(layers[2].weight[:, 0].clone())
    state = layers.state_dict()
    assert dense._install(layers, prefill=prefill, decode_only=decode) == 5
    budget = layers[3].weight.numel() // 64 * 100
    assert dense._install_packed(layers, sms, budget - 1)["packed_layers"] == 0
    stats = dense._install_packed(layers, sms, budget)
    assert stats == {"packed_layers": 1, "packed_bytes": budget}
    assert [layer.quant_method.packed for layer in layers] == [False, False, False, True, False]
    assert state.keys() == layers.state_dict().keys()
    layer = layers[3]
    x = torch.randn((64, 256), device="cuda", dtype=torch.bfloat16)
    for inputs, bias, packed in (
        (x[:1], None, True),
        (x[:15], None, True),
        (x[:16], None, True),
        (x[:17], None, False),
        (x, None, False),
        (x[:16:2], None, False),
        (x[:16], layers[2].bias, False),
    ):
        dense._packed_launched.clear()
        actual = layer.quant_method.apply(layer, inputs, bias)
        expected = dense.linear_batch_invariant(inputs, layer.weight, bias)
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
        assert bool(dense._packed_launched) is packed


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
    dense._prefill_launched.clear()
    for m in sizes:
        x = torch.randn((m, k), **options)
        expected = matmul_persistent(x, weight.t())
        actual = torch.ops.hotkernel_dense.project(x, weight)
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16)), (m, n, k)
        selective = torch.ops.hotkernel_dense.decode(x, weight)
        assert torch.equal(selective.view(torch.int16), expected.view(torch.int16)), (m, n, k)
        grouped = torch.ops.hotkernel_dense.prefill(x, weight)
        assert torch.equal(grouped.view(torch.int16), expected.view(torch.int16)), (m, n, k)
        assert ((n, k) in dense._prefill_launched) == (m > 16)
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


def test_prefill_worker_only_groups_larger_inputs() -> None:
    import torch  # noqa: PLC0415
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod  # noqa: PLC0415

    from hotkernel.workers import hotkernel_dense as dense  # noqa: PLC0415

    dense._launched.clear()
    dense._prefill_launched.clear()
    layer = torch.nn.Module()
    layer.quant_method = UnquantizedLinearMethod()
    layer.weight = torch.randn((2048, 512), device="cuda", dtype=torch.bfloat16)
    assert dense._install(layer, prefill=True) == 1
    for m in (1, 16, 33, 127, 385, 768, 1024, 2048):
        x = torch.randn((m, 512), device="cuda", dtype=torch.bfloat16)
        actual = layer.quant_method.apply(layer, x)
        expected = torch.ops.hotkernel_dense.project(x, layer.weight)
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
        assert bool(dense._prefill_launched) == (m > 16)
    assert dense._prefill_launched == {(2048, 512)}


@pytest.mark.parametrize("precision", ["FP8", "NVFP4"])
def test_shortlist_rescores_with_original_weights(precision: str) -> None:
    import torch  # noqa: PLC0415

    from hotkernel.workers import hotkernel_dense as dense  # noqa: PLC0415

    if torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("FP8 decoding requires SM 89 or later")
    generator = torch.Generator(device="cuda").manual_seed(42)
    weight = torch.randn((4224, 256), device="cuda", dtype=torch.bfloat16, generator=generator)
    weight[-1].zero_()
    original = weight.clone()
    nvfp4 = precision == "NVFP4"
    if nvfp4 and not dense._supports_nvfp4(weight):
        pytest.skip("NVFP4 requires SM 120 or 121 and the vLLM and Triton FP4 operators")
    worker = dense.NVFP4Worker if nvfp4 else dense.DecodeWorker
    packed, scales = worker._pack(weight)
    assert torch.equal(original, weight)
    assert torch.isfinite(scales.float()).all()
    if nvfp4:
        assert packed.dtype == torch.uint8
        assert packed.shape == (len(weight), 128)
        assert scales.shape == (len(weight), 16)
    else:
        assert (scales > 0).all()
    assert torch.isfinite(packed.float()).all()
    dense._head_shapes.clear()
    dense._nvfp4_shapes.clear()
    for m in (17, 1, 7, 16):
        x = weight[:m]
        expected = dense._project(x, weight)
        actual = torch.ops.hotkernel_dense.head(x, weight, packed, scales)
        keep = torch.isfinite(actual)
        assert (keep.sum(dim=1) == (32 if m <= 16 else len(weight))).all()
        assert torch.equal(actual[keep].view(torch.int16), expected[keep].view(torch.int16))
        assert torch.equal(actual.argmax(dim=1), expected.argmax(dim=1))
        assert torch.isneginf(actual[~keep]).all()
        assert bool(dense._nvfp4_shapes) == (nvfp4 and m <= 16)
    assert dense._head_shapes == {weight.shape}
    assert dense._nvfp4_shapes == ({weight.shape} if nvfp4 else set())
    for inputs, matrix, factors in (
        (weight[:3, :-1], packed, scales),
        (weight[:3], packed[:-1], scales),
        (weight[:3], packed, scales[::2]),
    ):
        with pytest.raises(ValueError, match=f"{precision} output head"):
            dense._head(inputs, weight, matrix, factors)


def test_shortlist_keeps_shared_candidates_in_their_own_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch  # noqa: PLC0415

    from hotkernel.workers import hotkernel_dense as dense  # noqa: PLC0415

    if torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("FP8 decoding requires SM 89 or later")
    generator = torch.Generator(device="cuda").manual_seed(42)
    small = torch.randn((128, 256), device="cuda", dtype=torch.bfloat16, generator=generator)
    inputs = small[:16].clone()
    inputs[0].zero_()
    inputs[1].copy_(inputs[-1])
    factors = dense._pack_head(small)
    expected = dense._project(inputs, small)
    monkeypatch.setattr(dense, "_INDEX_LIMIT", small.numel() + 1)
    actual = dense._head(inputs, small, *factors)
    keep = torch.isfinite(actual)
    assert (keep.sum(dim=1) == dense._SHORTLIST).all()
    assert torch.equal(actual[keep].view(torch.int16), expected[keep].view(torch.int16))
    assert torch.isneginf(actual[~keep]).all()
    monkeypatch.setattr(dense, "_RESCORE_ROWS", 16)
    padded = dense._head(inputs, small, *factors)
    assert torch.equal(actual.view(torch.int16), padded.view(torch.int16))
    strided = inputs.repeat_interleave(2, dim=0)[::2]
    full = dense._head(strided, small, *factors)
    assert torch.equal(full.view(torch.int16), expected.view(torch.int16))
    monkeypatch.setattr(dense, "_INDEX_LIMIT", small.numel())
    with pytest.raises(ValueError, match="output head"):
        dense._head(inputs, small, *factors)


def test_nvfp4_requires_supported_device_and_both_aligned_dimensions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch  # noqa: PLC0415

    from hotkernel.workers import hotkernel_dense as dense  # noqa: PLC0415

    weight = torch.randn((256, 256), device="cuda", dtype=torch.bfloat16)
    for invalid in (weight[:192], weight[:, :192].contiguous()):
        with pytest.raises(ValueError, match="128-aligned"):
            dense._pack_nvfp4(invalid)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device: (9, 0))
    with pytest.raises(ValueError, match="SM 120 or 121"):
        dense._pack_nvfp4(weight)


@pytest.fixture(params=["FP8", "NVFP4"])
def draft_head(request: pytest.FixtureRequest) -> torch.nn.Module:
    import torch  # noqa: PLC0415

    from hotkernel.workers import hotkernel_dense as dense  # noqa: PLC0415

    if torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("FP8 decoding requires SM 89 or later")
    generator = torch.Generator(device="cuda").manual_seed(42)
    layer = torch.nn.Module()
    layer.weight = torch.randn((512, 256), device="cuda", dtype=torch.bfloat16, generator=generator)
    nvfp4 = request.param == "NVFP4"
    if nvfp4 and not dense._supports_nvfp4(layer.weight):
        pytest.skip("NVFP4 requires SM 120 or 121 and the vLLM and Triton FP4 operators")
    worker = dense.NVFP4Worker if nvfp4 else dense.DecodeWorker
    layer.hk_packed, layer.hk_scales = worker._pack(layer.weight)
    layer.quant_method = dense._Head()
    return layer


def test_nvfp4_handles_contiguous_slices_with_unaligned_storage() -> None:
    import torch  # noqa: PLC0415

    from hotkernel.workers import hotkernel_dense as dense  # noqa: PLC0415

    weight = torch.randn(512 * 256 + 1, device="cuda", dtype=torch.bfloat16)[1:].view(512, 256)
    if not dense._supports_nvfp4(weight):
        pytest.skip("NVFP4 requires SM 120 or 121 and the vLLM and Triton FP4 operators")
    assert weight.data_ptr() % dense._NVFP4_ALIGNMENT != 0
    packed, scales = dense._pack_nvfp4(weight)
    aligned = weight.clone()
    other, factors = dense._pack_nvfp4(aligned)
    assert torch.equal(packed, other)
    assert torch.equal(scales.view(torch.uint8), factors.view(torch.uint8))
    for rows in (1, 16, 33, 64):
        x = weight[:rows]
        result = dense._head(x, aligned, packed, scales, verify_drafts=True)
        assert torch.equal(result, dense._project(x, aligned))


def test_draft_rank_matches_independent_row_groups(draft_head: torch.nn.Module) -> None:
    import torch  # noqa: PLC0415

    from hotkernel.workers import hotkernel_dense as dense  # noqa: PLC0415

    layer = draft_head
    x = layer.weight[:65].clone()
    x[16].copy_(x[0])
    x[32].zero_()
    x[48].copy_(x[1])
    factors = layer.hk_packed, layer.hk_scales
    default = layer.quant_method.apply(layer, x[:17])
    assert torch.equal(default, dense._project(x[:17], layer.weight))
    layer.quant_method.verify_drafts = True
    for m in (1, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64):
        inputs = x[:m]
        scores = dense._rank(inputs, *factors)
        groups = torch.cat([dense._rank(part, *factors) for part in inputs.split(16)])
        assert torch.equal(scores.view(torch.int16), groups.view(torch.int16))
        actual = layer.quant_method.apply(layer, inputs)
        expected = dense.linear_batch_invariant(inputs, layer.weight)
        assert actual.shape == expected.shape
        keep = torch.isfinite(actual)
        assert (keep.sum(1) == dense._SHORTLIST).all()
        assert torch.equal(actual[keep].view(torch.int16), expected[keep].view(torch.int16))
        assert torch.isneginf(actual[~keep]).all()
        # Equal scores at the cutoff can select different tokens across topk implementations.
        cutoff = scores.topk(dense._SHORTLIST, dim=1).values[:, -1:]
        assert not ((scores > cutoff) & ~keep).any()
        assert not ((scores < cutoff) & keep).any()
    for inputs in (x, x[::2]):
        full = layer.quant_method.apply(layer, inputs)
        expected = dense.linear_batch_invariant(inputs, layer.weight)
        assert torch.equal(full.view(torch.int16), expected.view(torch.int16))


def test_draft_rank_preserves_inactive_rows(draft_head: torch.nn.Module) -> None:
    import torch  # noqa: PLC0415

    from hotkernel.workers import hotkernel_dense as dense  # noqa: PLC0415

    weight = draft_head.weight
    packed, scales = draft_head.hk_packed, draft_head.hk_scales
    n, k = weight.shape
    m = 49
    x = weight[:m]
    # Leave one active row and 15 inactive rows in the final group.
    scores = weight.new_full((64, n), torch.nan)
    if packed.dtype == torch.uint8:
        unit = torch.ones((1,), device=x.device)
        q, qs = dense._custom_ops.scaled_fp4_quant(x, unit, is_sf_swizzled_layout=False)
        width = dense._NVFP4_COLUMNS
        dense._score_nvfp4[(4, n // width)](
            q,
            qs,
            packed,
            scales,
            scores,
            m,
            n,
            k,
            width,
            dense._WIDE_TILE,
            multi=True,
            num_warps=4,
            num_stages=3,
        )
    else:
        width = dense._WIDE_TILE
        dense._score[(4, n // width)](
            x,
            packed,
            scales,
            scores,
            m,
            n,
            k,
            width,
            dense._K,
            multi=True,
            num_warps=4,
            num_stages=4,
        )
    assert torch.isfinite(scores[:m]).all()
    assert torch.isnan(scores[m:]).all()


def test_draft_graph_reads_each_replay(draft_head: torch.nn.Module) -> None:
    import torch  # noqa: PLC0415

    layer = draft_head
    layer.quant_method.verify_drafts = True
    torch.cuda.synchronize()
    with torch.cuda.stream(torch.cuda.Stream()):
        x = layer.weight[:33].clone()
        for _ in range(3):
            layer.quant_method.apply(layer, x)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            output = layer.quant_method.apply(layer, x)
        for offset in (0, 33, 17):
            x.copy_(layer.weight[offset : offset + len(x)])
            output.fill_(torch.nan)
            graph.replay()
            expected = layer.quant_method.apply(layer, x)
            assert torch.equal(output.view(torch.int16), expected.view(torch.int16))


def test_draft_grid_and_padded_offsets(monkeypatch: pytest.MonkeyPatch) -> None:
    from hotkernel.workers import hotkernel_dense as dense  # noqa: PLC0415

    rank = dense._can_rank
    for width in (dense._WIDE_TILE, dense._NVFP4_COLUMNS):
        n = (dense._MAX_GRID_Y + 1) * width
        assert rank(16, n, 128, width, verify_drafts=False)
        assert not rank(17, n, 128, width, verify_drafts=True)
        assert rank(64, n - width, 128, width, verify_drafts=True)
        assert not rank(64, 512, 128, width, verify_drafts=False)
        assert not rank(65, 512, 128, width, verify_drafts=True)
        assert not rank(0, 512, 128, width, verify_drafts=True)
    monkeypatch.setattr(dense, "_INDEX_LIMIT", 32 * 1024)
    assert not rank(17, 1024, 128, 128, verify_drafts=True)
    assert not rank(17, 128, 1024, 128, verify_drafts=True)
    assert rank(17, 512, 128, 128, verify_drafts=True)
