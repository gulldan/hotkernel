"""Exercise lossless BF16 packing and the CUDA projection against invariant vLLM."""

from __future__ import annotations

import os
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

_CUDA = os.getenv("HOTKERNEL_TEST_DENSE_CUDA") == "1"
pytestmark = pytest.mark.skipif(
    not _CUDA, reason="Requires a CUDA BF16 device and the vLLM worker environment"
)

if TYPE_CHECKING or _CUDA:
    import torch
    from vllm.model_executor.determinism.batch_invariant import linear_batch_invariant
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod

    from hotkernel.workers import hotkernel_dense as dense
    from hotkernel.workers import hotkernel_packing as packing


def _equal_bits(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype == torch.bfloat16
    assert actual.device == expected.device
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize("columns", [16, 32, 64])
def test_packed_layout_preserves_all_bf16_patterns(columns: int) -> None:
    bits = torch.arange(65536, device="cuda", dtype=torch.int32).short().reshape(256, 256)
    weight = bits.clone().view(torch.bfloat16)
    packed = packing.pack(weight, columns)
    assert packed is not None
    mantissas, codes, exceptions, base = packed
    assert type(base) is int
    assert 0 <= base <= 244
    for tensor, dtype, width in (
        (mantissas, torch.int16, 32),
        (codes, torch.int16, 16),
        (exceptions, torch.int32, 1),
    ):
        assert tensor.shape == (256 // columns, 4, columns, width)
        assert tensor.dtype == dtype
        assert tensor.device == weight.device
        assert tensor.is_contiguous()
    assert sum(t.nbytes for t in (mantissas, codes, exceptions)) == 100 * weight.numel() // 64
    _equal_bits(packing.unpack(*packed), bits.view(torch.bfloat16))
    _equal_bits(weight, bits.view(torch.bfloat16))


def test_exception_slots_count_distinct_exponents_across_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(packing, "_CHUNK_ELEMENTS", 16 * 64)
    exponents = (120 + torch.arange(80 * 192, device="cuda") % 12).reshape(80, 192)
    exponents[:16].fill_(120)
    rare = (0, 1, 190, 254)
    exponents[-1, -8:] = torch.tensor(rare * 2, device="cuda")
    weight = (exponents << 7).short().view(torch.bfloat16)
    packed = packing.pack(weight, 16)
    assert packed is not None
    _, _, exceptions, base = packed
    assert base == 120
    word = int(exceptions[-1, -1, -1, 0])
    assert {(word >> shift) & 255 for shift in (0, 8, 16, 24)} == set(rare)
    _equal_bits(packing.unpack(*packed), weight)
    exponents[-1, -9] = 22
    assert packing.pack((exponents << 7).short().view(torch.bfloat16), 16) is None


@pytest.mark.parametrize(
    ("columns", "warps", "stages", "n", "k"),
    [(16, 2, 4, 80, 192), (32, 4, 5, 1024, 4608), (64, 4, 3, 9216, 1024), (64, 8, 5, 2048, 1024)],
)
def test_projection_matches_invariant_vllm_for_every_prefix(
    columns: int, warps: int, stages: int, n: int, k: int
) -> None:
    generator = torch.Generator(device="cuda").manual_seed(314)
    options = {"dtype": torch.bfloat16, "device": "cuda", "generator": generator}
    weight = torch.randn((n, k), **options).clamp_(-4, 4)
    weight[weight.abs() < 2**-9] = 0
    # Signed zeros, subnormals and four distinct uncommon exponents in one group.
    weight.view(torch.int16)[0, :8] = torch.tensor(
        [0, -32768, 1, -32767, 128, -32640, 99 << 7, 132 << 7],
        dtype=torch.int16,
        device="cuda",
    )
    inputs = torch.randn((64, k), **options)
    reference = linear_batch_invariant(inputs, weight)
    packed = packing.pack(weight, columns)
    assert packed is not None
    for m in range(1, 65):
        expected = linear_batch_invariant(inputs[:m], weight)
        _equal_bits(expected, reference[:m])
        w, s = (warps, stages) if m <= 16 else (4, 3)
        actual = packing.project(inputs[:m], *packed, warps=w, stages=s)
        _equal_bits(actual, expected)


def _offset(tensor: torch.Tensor) -> torch.Tensor:
    shifted = tensor.new_empty(tensor.numel() + 1)[1:].view_as(tensor)
    assert shifted.is_contiguous()
    assert shifted.storage_offset() == 1
    return shifted.copy_(tensor)


def test_projection_accepts_contiguous_views_at_element_offsets() -> None:
    generator = torch.Generator(device="cuda").manual_seed(81)
    x = torch.randn((7, 320), dtype=torch.bfloat16, device="cuda", generator=generator)
    weight = torch.randn((192, 320), dtype=torch.bfloat16, device="cuda", generator=generator)
    packed = packing.pack(_offset(weight), 32)
    assert packed is not None
    mantissas, codes, exceptions, base = packed
    shifted = _offset(mantissas), _offset(codes), _offset(exceptions), base
    _equal_bits(packing.unpack(*shifted), weight)
    actual = packing.project(_offset(x), *shifted, warps=4, stages=4)
    _equal_bits(actual, linear_batch_invariant(x, weight))


@pytest.mark.parametrize("rows", [16, 31, 48, 64])
def test_cuda_graph_replay_reads_changed_inputs_and_writes_every_output(rows: int) -> None:
    with torch.cuda.stream(torch.cuda.Stream()):
        generator = torch.Generator(device="cuda").manual_seed(100)
        options = {"dtype": torch.bfloat16, "device": "cuda", "generator": generator}
        weight = torch.randn((512, 768), **options)
        original = torch.randn((rows, 768), **options)
        changed = torch.randn((rows, 768), **options)
        x = original.clone()
        packed = packing.pack(weight, 64)
        assert packed is not None
        for _ in range(3):
            packing.project(x, *packed, warps=4, stages=3)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            out = packing.project(x, *packed, warps=4, stages=3)
        for data in (original, changed, original):
            x.copy_(data)
            out.fill_(float("nan"))
            graph.replay()
            _equal_bits(out, linear_batch_invariant(data, weight))


def test_pack_rejects_incompatible_weights_and_tiles() -> None:
    weight = torch.ones((128, 256), device="cuda", dtype=torch.bfloat16)
    for invalid in (
        weight.float(),
        weight.T,
        weight[:0],
        weight[:, :0],
        weight[:-1],
        weight[:, :-1].contiguous(),
        weight.unsqueeze(0),
    ):
        with pytest.raises(ValueError, match="BF16"):
            packing.pack(invalid, 16)
    for columns in (0, 8, 128):
        with pytest.raises(ValueError, match="aligned"):
            packing.pack(weight, columns)


def test_index_limit_guards_encoding_and_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    weight = torch.ones((64, 128), dtype=torch.bfloat16, device="cuda")
    packed = packing.pack(weight, 16)
    assert packed is not None
    monkeypatch.setattr(packing, "_INDEX_LIMIT", weight.numel())
    with pytest.raises(ValueError, match="indexing"):
        packing.pack(weight, 16)
    with pytest.raises(ValueError, match="indexing"):
        packing.project(weight[:1], *packed, warps=2, stages=4)


def test_verification_rows_must_fit_input_indexing(monkeypatch: pytest.MonkeyPatch) -> None:
    x = torch.ones((64, 256), dtype=torch.bfloat16, device="cuda")
    packed = packing.pack(x[:16], 16)
    assert packed is not None
    monkeypatch.setattr(packing, "_INDEX_LIMIT", x.numel())
    with pytest.raises(ValueError, match="indexing"):
        packing.project(x, *packed, warps=4, stages=3)


def test_only_compatible_workers_verify_packed_suffix_drafts() -> None:
    suffix = SimpleNamespace(method="suffix", num_speculative_tokens=2)
    for worker in (dense.DenseWorker, dense.DecodeWorker, dense.NVFP4Worker):
        assert worker._can_verify_drafts(suffix)
        assert not worker._can_verify_drafts(SimpleNamespace(method="ngram_gpu"))
        assert not worker._can_verify_drafts(None)
    for worker in (dense.PrefillWorker, dense.HeadWorker):
        assert not worker._can_verify_drafts(suffix)


@pytest.mark.parametrize("decode_only", [False, True])
@pytest.mark.parametrize("depth", [None, 1, 2])
def test_wider_packed_dispatch_requires_draft_verification(
    depth: int | None, *, decode_only: bool
) -> None:
    worker = dense.DecodeWorker if decode_only else dense.DenseWorker
    spec = None if depth is None else SimpleNamespace(method="suffix", num_speculative_tokens=depth)
    verify_drafts = worker._can_verify_drafts(spec)
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    layer = torch.nn.Linear(256, 512, bias=False, device="cuda", dtype=torch.bfloat16)
    layer.quant_method = UnquantizedLinearMethod()
    assert dense._install(layer, decode_only=worker._decode_only) == 1
    stats = dense._install_packed(layer, sms, 1 << 20, verify_drafts=verify_drafts)
    assert stats["packed_layers"] == 1
    x = torch.randn((65, 256), device="cuda", dtype=torch.bfloat16)
    for size in (1, 16, 17, 31, 32, 33, 47, 48, 64, 65):
        dense._launched.clear()
        dense._packed_launched.clear()
        dense._prefill_launched.clear()
        result = layer.quant_method.apply(layer, x[:size])
        _equal_bits(result, linear_batch_invariant(x[:size], layer.weight))
        packed = size <= (16 if depth is None else 64)
        assert bool(dense._packed_launched) == packed
        assert bool(dense._launched) == (packed or not decode_only)
        assert not dense._prefill_launched


def test_dense_suffix_keeps_the_full_bf16_vocabulary() -> None:
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    layer = torch.nn.Linear(256, 512, bias=False, device="cuda", dtype=torch.bfloat16)
    layer.quant_method = UnquantizedLinearMethod()
    head = torch.nn.Embedding(1024, 256, device="cuda", dtype=torch.bfloat16)
    head.quant_method = UnquantizedEmbeddingMethod()
    model = torch.nn.ModuleList([layer, head])
    assert dense._install(model) == 2
    stats = dense._install_packed(model, sms, 1 << 20, verify_drafts=True)
    assert stats["packed_layers"] == 1
    assert not head.quant_method.packed
    x = torch.randn((65, 256), device="cuda", dtype=torch.bfloat16)
    for size in (16, 17, 32, 33, 48, 64, 65):
        logits = head.quant_method.apply(head, x[:size])
        _equal_bits(logits, linear_batch_invariant(x[:size], head.weight))


def test_projection_rejects_inconsistent_packed_buffers_before_launch() -> None:
    x = torch.ones((16, 256), device="cuda", dtype=torch.bfloat16)
    packed = packing.pack(x.repeat(8, 1), 32)
    assert packed is not None
    mantissas, codes, exceptions, base = packed
    strided = codes.repeat_interleave(2, dim=-1)[..., ::2]
    for invalid in (
        (mantissas.float(), codes, exceptions, base),
        (mantissas, codes.byte(), exceptions, base),
        (mantissas, codes, exceptions.short(), base),
        (mantissas[:1], codes, exceptions, base),
        (mantissas, codes[:, :1].contiguous(), exceptions, base),
        (mantissas, codes, exceptions.squeeze(-1), base),
        (mantissas, strided, exceptions, base),
        (mantissas, codes.cpu(), exceptions, base),
        (mantissas, codes, exceptions, -1),
        (mantissas, codes, exceptions, 245),
        (mantissas, codes, exceptions, True),
    ):
        with pytest.raises(ValueError, match="packed"):
            packing.unpack(*invalid)
        with pytest.raises(ValueError, match="packed"):
            packing.project(x, *invalid, warps=4, stages=4)
    for inputs in (
        x.float(),
        x.cpu(),
        x[:0],
        x.repeat(5, 1)[:65],
        x[::2],
        x[:, :-64].contiguous(),
        x[0],
    ):
        with pytest.raises(ValueError, match="input rows"):
            packing.project(inputs, *packed, warps=4, stages=4)
    for warps, stages in ((0, 4), (3, 4), (16, 4), (4, 0), (4, 6)):
        with pytest.raises(ValueError, match="launch configuration"):
            packing.project(x, *packed, warps=warps, stages=stages)
