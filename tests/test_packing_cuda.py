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


@pytest.mark.parametrize("columns", [32, 64])
def test_prompt_blocks_match_invariant_vllm(columns: int) -> None:
    weight = _palette_weight().repeat(4, 8)
    packed = packing.pack(weight, columns)
    assert packed is not None
    x = torch.randn((640, weight.shape[1]), device="cuda", dtype=torch.bfloat16)
    for rows in (65, 80, 127, 128, 129, 192, 193, 320, 321, 640):
        actual = packing.prompt(x[:rows], weight, packed[:3], packed[3], swiglu=False)
        fits = packing._can_permute(weight.device) and packed[3] >= packing._HIGH_TAG
        assert (actual is not None) == (fits and rows <= packing._PROMPT_ROWS[columns])
        assert (actual is not None) == (rows <= packing.prompt_rows(packed[:3], packed[3]))
        if actual is not None:
            _equal_bits(actual, linear_batch_invariant(x[:rows], weight))
    assert packing.prompt(x[:, ::2], weight, packed[:3], packed[3], swiglu=False) is None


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
        grouped = (
            verify_drafts
            and size > 64
            and sms >= 16
            and torch.cuda.get_device_properties(0).shared_memory_per_block_optin
            >= dense._MIN_SHARED
        )
        assert bool(dense._launched) == (packed or not decode_only or grouped)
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


def _palette_weight() -> torch.Tensor:
    indices = torch.arange(64 * 192, device="cuda", dtype=torch.int32)
    sign = (indices // 12 % 2) << 15
    bits = ((110 + indices % 12) << 7) | sign | (indices & 127)
    return bits.short().view(64, 192).view(torch.bfloat16)


@pytest.mark.parametrize(
    ("rows", "blocks", "depth", "memory", "expected"),
    [
        (64, 32, 32, 99_328, 8),
        (64, 32, 32, 99_327, 7),
        (32, 32, 32, 99_327, 8),
        (64, 48, 72, 120_000, 5),
        (64, 32, 31, 120_000, 5),
        (64, 32, 72, 64_000, 5),
    ],
)
def test_narrow_grid_pipeline_fits_shared_memory(
    rows: int, blocks: int, depth: int, memory: int, expected: int
) -> None:
    assert packing._byte_stages(rows, 32, depth, memory, underfilled=blocks < 48) == expected


@pytest.mark.parametrize(
    ("rows", "blocks", "depth", "expected"),
    [(48, 47, 16, 4), (48, 48, 16, 3), (48, 47, 15, 3), (64, 47, 16, 3)],
)
def test_wide_pipeline_requires_underfilled_three_tile_grid(
    rows: int, blocks: int, depth: int, expected: int
) -> None:
    assert packing._byte_stages(rows, 64, depth, 98_304, underfilled=blocks < 48) == expected


@pytest.mark.parametrize("columns", [32, 64])
def test_long_reduction_preserves_bf16_across_pipeline_depths(columns: int) -> None:
    weight = _palette_weight().repeat(5, 17)
    if not packing._can_permute(weight.device):
        pytest.skip("High-byte projection requires supported NVIDIA hardware and Triton")
    packed = packing.pack(weight, columns)
    assert packed is not None
    assert packed[-1] >= 256
    x = torch.randn((64, weight.shape[1]), device="cuda", dtype=weight.dtype)
    for rows in (17, 32, 33, 39, 47, 48, 49, 64):
        expected = linear_batch_invariant(x[:rows], weight)
        _equal_bits(packing.project(x[:rows], *packed, warps=4, stages=3), expected)


def test_depth_major_packing_handles_partial_chunks_and_rejects_mixed_layouts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    weight = _palette_weight().repeat(3, 16)
    if not packing._can_permute(weight.device):
        pytest.skip("High-byte projection requires supported NVIDIA hardware and Triton")
    monkeypatch.setattr(packing, "_CHUNK_ELEMENTS", 2 * 32 * weight.shape[1])
    packed = packing.pack(weight, 32)
    assert packed is not None
    mantissas, codes, exceptions, base = packed
    assert all(t.transpose(0, 1).is_contiguous() for t in packed[:3])
    _equal_bits(packing.unpack(*packed), weight)
    x = torch.randn((64, weight.shape[1]), device=weight.device, dtype=weight.dtype)
    for rows in (1, 16, 33, 48, 64):
        expected = linear_batch_invariant(x[:rows], weight)
        _equal_bits(packing.project(x[:rows], *packed, warps=4, stages=3), expected)
    assert exceptions.shape == (6, 12, 32, 1)
    with pytest.raises(ValueError, match="packed"):
        packing.unpack(mantissas.contiguous(), codes.contiguous(), exceptions.contiguous(), base)
    with pytest.raises(ValueError, match="packed"):
        packing.project(x, mantissas, codes.contiguous(), exceptions, base, warps=4, stages=3)
    with pytest.raises(ValueError, match="packed"):
        packing.unpack(mantissas.contiguous(), codes, exceptions, base)


@pytest.mark.parametrize(
    ("rows", "columns", "sms", "expected"),
    [
        (65, 2048, 48, None),
        (127, 3072, 48, None),
        (128, 3072, 48, (64, 64, 4, 4)),
        (129, 3072, 48, None),
        (129, 3072, 96, (64, 64, 4, 4)),
        (384, 1024, 48, (64, 64, 4, 4)),
        (385, 1024, 48, (128, 64, 4, 3)),
        (769, 1024, 48, None),
        (128, 1008, 48, None),
    ],
)
def test_prompt_grid_limits(
    rows: int, columns: int, sms: int, expected: tuple[int, int, int, int] | None
) -> None:
    assert dense._prompt_tile(rows, columns, sms) == expected


def test_prompt_tiles_preserve_invariant_logits_at_dispatch_boundaries() -> None:
    weight = torch.randn((1024, 512), dtype=torch.bfloat16, device="cuda")
    x = torch.randn((801, 512), dtype=weight.dtype, device=weight.device)
    for rows in (65, 128, 129, 384, 385, 640, 769):
        actual = dense._packed(x[:rows], weight, [], 0, "verify")
        _equal_bits(actual, linear_batch_invariant(x[:rows], weight))


@pytest.mark.parametrize(("second", "expected"), [(2, 12), (1, 24)])
def test_depth_palette_overflow_retries_across_chunks(
    monkeypatch: pytest.MonkeyPatch, second: int, expected: int
) -> None:
    weight = _palette_weight().repeat(2, 8)
    if not packing._can_permute(weight.device):
        pytest.skip("High-byte projection requires supported NVIDIA hardware and Triton")
    monkeypatch.setattr(packing, "_CHUNK_ELEMENTS", 32 * 64 * 4)
    bits = weight.view(torch.int16)[-1]
    bits[0:4] = torch.arange(4, device=weight.device, dtype=torch.int16) << 8
    bits[64 * second] = 4 << 8
    packed = packing.pack(weight, 32)
    assert packed is not None
    assert packed[2].shape[1] == expected
    _equal_bits(packing.unpack(*packed), weight)
    x = torch.randn((48, weight.shape[1]), device=weight.device, dtype=weight.dtype)
    target = linear_batch_invariant(x, weight)
    _equal_bits(packing.project(x, *packed, warps=4, stages=3), target)
    monkeypatch.setattr(packing, "_can_permute", lambda _: False)
    _equal_bits(packing.project(x, *packed, warps=4, stages=3), target)


def test_prompt_warmup_covers_groups_and_rejects_drift(monkeypatch: pytest.MonkeyPatch) -> None:
    assert dense._prompt_probes(1024, 48, 64) == []
    assert dense._prompt_probes(3072, 48, 640) == [65, 80, 128]
    assert dense._prompt_probes(3072, 48, 640, 320) == [65, 80, 321, 336]
    assert dense._prompt_probes(9216, 48, 200, 192) == [65, 80, 193]
    # Every row group served by the original weights keeps its own probe.
    assert {193, 385} <= set(dense._prompt_probes(1024, 48, 640, 192))
    assert dense._prompt_probes(1024, 48, 84) == [65, 80]
    assert dense._prompt_probes(64, 128, 32768)[-1] <= 1024
    assert dense._prompt_tile(1025, 64, 128) is None
    assert dense._prompt_probes(1024, 48, 896)[-1] == 768
    layer = torch.nn.Linear(256, 512, bias=False, device="cuda", dtype=torch.bfloat16)
    layer.quant_method = UnquantizedLinearMethod()
    assert dense._install(layer, decode_only=True) == 1
    assert dense._install_packed(layer, 48, 1 << 20, verify_drafts=True)["packed_layers"] == 1
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    dense._warm_prompts(layer, sms, 640)
    kernels = packing._packed_linear, packing._swiglu_linear, dense._linear
    device = torch.cuda.current_device()
    compiled = [len(kernel.device_caches[device][0]) for kernel in kernels]
    x = torch.randn((640, 256), device="cuda", dtype=torch.bfloat16)
    for rows in range(65, 641, 5):
        layer.quant_method.apply(layer, x[:rows])
    assert compiled == [len(kernel.device_caches[device][0]) for kernel in kernels]
    monkeypatch.setattr(dense, "linear_batch_invariant", lambda x, w: x.new_zeros(len(x), len(w)))
    with pytest.raises(RuntimeError, match="BF16 check"):
        dense._warm_prompts(layer, 48, 128)


def test_shared_table_worker_reports_real_buffer_size() -> None:
    weight = _palette_weight().repeat(8, 1)
    if not packing._can_permute(weight.device):
        pytest.skip("High-byte projection requires supported NVIDIA hardware and Triton")
    layer = torch.nn.Linear(192, 512, bias=False, device="cuda", dtype=torch.bfloat16)
    layer.weight = torch.nn.Parameter(weight)
    layer.quant_method = UnquantizedLinearMethod()
    assert dense._install(layer, decode_only=True) == 1
    stats = dense._install_packed(layer, sms=8, budget=1 << 20, verify_drafts=True)
    assert stats == {
        "packed_layers": 1,
        "packed_bytes": sum(t.nbytes for t in layer.buffers()),
        "packed_quad_tiles": weight.numel() // (64 * 64),
    }
    x = torch.randn((48, 192), device="cuda", dtype=weight.dtype)
    _equal_bits(layer.quant_method.apply(layer, x), linear_batch_invariant(x, weight))


@pytest.mark.parametrize(("columns", "shift", "size"), [(32, 0, 100), (64, 2, 97)])
def test_high_bytes_and_portable_decoder(
    monkeypatch: pytest.MonkeyPatch, columns: int, shift: int, size: int
) -> None:
    weight = _palette_weight()
    if not packing._can_permute(weight.device):
        pytest.skip("High-byte projection requires supported NVIDIA hardware and Triton")
    weight.view(torch.int16)[0, :4] = torch.tensor(
        [0, -32768, 256, -32512], device=weight.device, dtype=torch.int16
    )
    generator = torch.Generator(device=weight.device).manual_seed(316)
    x = torch.randn((64, 192), dtype=weight.dtype, device=weight.device, generator=generator)
    expected = linear_batch_invariant(x, weight)
    packed = packing.pack(weight, columns)
    assert packed is not None
    assert packed[3] == (shift + 1) * packing._HIGH_TAG + 55
    assert packed[2].shape == (64 // columns, 3, columns >> shift, 1)
    assert sum(t.nbytes for t in packed[:3]) == size * weight.numel() // 64
    _equal_bits(packing.unpack(*packed), weight)
    for rows in (1, 16, 17, 32, 48, 64):
        actual = packing.project(x[:rows], *packed, warps=4, stages=3)
        _equal_bits(actual, expected[:rows])
    monkeypatch.setattr(packing, "_can_permute", lambda _: False)
    _equal_bits(packing.project(x, *packed, warps=4, stages=3), expected)
    portable = packing.pack(weight, columns)
    assert portable is not None
    assert portable[3] == 110
    _equal_bits(packing.project(x, *portable, warps=4, stages=3), expected)


@pytest.mark.parametrize("columns", [32, 64])
def test_high_byte_overflow_reencodes_earlier_chunks(
    monkeypatch: pytest.MonkeyPatch, columns: int
) -> None:
    monkeypatch.setattr(packing, "_can_permute", lambda _: True)
    monkeypatch.setattr(packing, "_CHUNK_ELEMENTS", columns * 64)
    weight = _palette_weight()
    narrow = packing.pack(weight, 16)
    assert narrow is not None
    assert narrow[3] == 110
    # Five distinct high bytes fit as three exponents in the original format.
    weight.view(torch.int16)[-1, -5:] = torch.tensor(
        [0, -32768, 256, -32512, 512], device=weight.device, dtype=torch.int16
    )
    assert list(packing._offsets(weight, columns)) == [packing._HIGH_TAG + 55, 110]
    packed = packing.pack(weight, columns)
    assert packed is not None
    assert packed[3] == 110
    _equal_bits(packing.unpack(*packed), weight)


@pytest.mark.parametrize(("distance", "shift", "size"), [(2, 1, 98), (1, 0, 100)])
def test_palette_sharing_retries_smaller_groups(
    monkeypatch: pytest.MonkeyPatch, distance: int, shift: int, size: int
) -> None:
    weight = _palette_weight().repeat(2, 1)
    bits = weight.view(torch.int16)
    # A fifth distinct exception in the last block breaks only the wider groups.
    bits[-4, -4:] = torch.tensor([0, -32768, 256, -32512], device="cuda", dtype=torch.int16)
    bits[-4 + distance, -1] = 512
    with monkeypatch.context() as patch:
        patch.setattr(packing, "_can_permute", lambda _: True)
        patch.setattr(packing, "_CHUNK_ELEMENTS", 64 * 64)
        packed = packing.pack(weight, 64)
    assert packed is not None
    assert packed[3] == (shift + 1) * packing._HIGH_TAG + 55
    assert packed[2].shape == (2, 3, 64 >> shift, 1)
    assert sum(t.nbytes for t in packed[:3]) == size * weight.numel() // 64
    _equal_bits(packing.unpack(*packed), weight)
    generator = torch.Generator(device="cuda").manual_seed(293)
    x = torch.randn((48, 192), device="cuda", dtype=weight.dtype, generator=generator)
    expected = linear_batch_invariant(x, weight)
    _equal_bits(packing.project(x, *packed, warps=4, stages=3), expected)
    monkeypatch.setattr(packing, "_can_permute", lambda _: False)
    _equal_bits(packing.project(x, *packed, warps=4, stages=3), expected)


@pytest.mark.parametrize("unavailable", [48, 49])
def test_packing_skips_unavailable_tile(monkeypatch: pytest.MonkeyPatch, unavailable: int) -> None:
    layer = torch.nn.Linear(256, 512, bias=False, device="cuda", dtype=torch.bfloat16)
    layer.quant_method = UnquantizedLinearMethod()
    assert dense._install(layer, decode_only=True) == 1
    attempted: list[int] = []

    def limited(x: torch.Tensor, *_args: object, **_kwargs: int) -> torch.Tensor:
        attempted.append(x.shape[0])
        if x.shape[0] == unavailable:
            raise dense.OutOfResources(105472, 98304, "shared memory")
        return linear_batch_invariant(x, layer.weight)

    monkeypatch.setattr(packing, "project", limited)
    result = dense._install_packed(layer, sms=8, budget=1 << 20, verify_drafts=True)
    assert attempted[-1] == unavailable
    assert result == {"packed_layers": 0, "packed_bytes": 0}
    assert not layer.quant_method.packed
    assert not list(layer.buffers())


def test_palette_rejects_mismatched_table_sizes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(packing, "_can_permute", lambda _: True)
    weight = _palette_weight()
    for columns in (32, 64):
        packed = packing.pack(weight, columns)
        assert packed is not None
        payload, codes, tables, tag = packed
        for wrong in (
            (tables, tag + packing._HIGH_TAG),
            (tables, 245),
            (tables[:, :, ::2].contiguous(), tag),
            (tables.repeat_interleave(2, dim=2), tag),
        ):
            with pytest.raises(ValueError, match="packed"):
                packing.unpack(payload, codes, *wrong)
            with pytest.raises(ValueError, match="packed"):
                packing.project(weight, payload, codes, *wrong, warps=4, stages=3)


@pytest.mark.parametrize("columns", [16, 32, 64])
def test_swiglu_pairs_survive_column_and_reduction_chunks(
    monkeypatch: pytest.MonkeyPatch, columns: int
) -> None:
    weight = _palette_weight().repeat(3, 3)
    weight[weight.shape[0] // 2 :].neg_()
    monkeypatch.setattr(packing, "_CHUNK_ELEMENTS", columns * 128)
    packed = packing.pack(weight, columns, swiglu=True)
    assert packed is not None
    expected = torch.stack(weight.chunk(2), dim=1).flatten(0, 1)
    _equal_bits(packing.unpack(*packed), expected)


def _swiglu_block(
    monkeypatch: pytest.MonkeyPatch, *, residual: bool = False, drift: bool = False
) -> torch.nn.Module:
    """Exercise vLLM's tuple and CUDA activation contracts without a distributed engine."""

    class Projection(torch.nn.Module):
        tp_size = 1
        return_bias = True
        bias = None

        def __init__(self, rows: int, width: int) -> None:
            super().__init__()
            self.quant_method = UnquantizedLinearMethod()
            gen = torch.Generator(device="cuda").manual_seed(rows)
            data = torch.randn((rows, width), generator=gen, device="cuda", dtype=torch.bfloat16)
            self.weight = torch.nn.Parameter(data / 32, requires_grad=False)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
            return self.quant_method.apply(self, x), None

    class Gate(Projection):
        output_sizes = (256, 256)

    class Activation(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = x.new_empty((*x.shape[:-1], x.shape[-1] // 2))
            torch.ops._C.silu_and_mul(out, x)
            return out + 1 if drift else out

    class Block(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.expand = Gate(512, 128)
            self.reduce = Projection(128, 256)
            self.activate = Activation()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            both, _ = self.expand(x)
            hidden = self.activate(both)
            value, _ = self.reduce(hidden)
            return value + x if residual else value

    monkeypatch.setattr(dense, "MergedColumnParallelLinear", Gate)
    monkeypatch.setattr(dense, "RowParallelLinear", Projection)
    monkeypatch.setattr(dense, "SiluAndMul", Activation)
    block = Block()
    assert dense._install(block, decode_only=True) == 2
    return block


def test_swiglu_fusion_requires_unambiguous_single_rank_dataflow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert not dense._swiglu_pairs(_swiglu_block(monkeypatch, residual=True))
    block = _swiglu_block(monkeypatch)
    assert dense._swiglu_pairs(block) == {block.expand: (block, "activate")}
    hook = block.activate.register_forward_hook(lambda *_: None)
    assert not dense._swiglu_pairs(block)
    hook.remove()
    block.expand.tp_size = 2
    assert not dense._swiglu_pairs(block)
    block.expand.tp_size = 1
    block.expand.output_sizes = (128, 384)
    assert not dense._swiglu_pairs(block)
    block.expand.output_sizes = (256, 256)
    block.expand.return_bias = False
    assert not dense._swiglu_pairs(block)
    block.expand.return_bias = True
    block.reduce.quant_method = UnquantizedLinearMethod()
    del block.reduce.weight
    assert not dense._swiglu_pairs(block)


@pytest.mark.parametrize(("fuse", "drift"), [(False, False), (True, True)])
def test_swiglu_disabled_or_drift_keeps_separate_operators(
    monkeypatch: pytest.MonkeyPatch, *, fuse: bool, drift: bool
) -> None:
    block = _swiglu_block(monkeypatch, drift=drift)
    act = block.activate
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    stats = dense._install_packed(block, sms, 1 << 20, verify_drafts=True, fuse_swiglu=fuse)
    assert stats["packed_layers"] == 2
    assert "fused_swiglu_layers" not in stats
    assert block.activate is act
    assert block.expand.quant_method.mode == "verify"
    layer = block.expand
    restored = packing.unpack(
        layer.hk_mantissas, layer.hk_codes, layer.hk_exceptions, layer.hk_base
    )
    _equal_bits(restored, layer.weight)


def test_fused_swiglu_preserves_prompt_fallback_and_graph_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with torch.cuda.stream(torch.cuda.Stream()):
        block = _swiglu_block(monkeypatch)
        act = block.activate
        sms = torch.cuda.get_device_properties(0).multi_processor_count
        stats = dense._install_packed(block, sms, 1 << 20, verify_drafts=True, fuse_swiglu=True)
        assert stats["fused_swiglu_layers"] == 1
        assert stats["packed_bytes"] == sum(t.nbytes for t in block.buffers())
        assert isinstance(block.activate, torch.nn.Identity)

        def reference(x: torch.Tensor) -> torch.Tensor:
            hidden = act(linear_batch_invariant(x, block.expand.weight))
            return linear_batch_invariant(hidden, block.reduce.weight)

        x = torch.randn(1025, 128, device="cuda", dtype=torch.bfloat16)
        prompts = (65, 80, 128, 192, 193, 208, 320, 321, 336, 640, 1024, 1025)
        for rows in (1, 16, 17, 32, 33, 47, 48, 49, 64, *prompts):
            dense._swiglu_launched.clear()
            _equal_bits(block(x[:rows]), reference(x[:rows]))
            assert bool(dense._swiglu_launched) == (rows <= 64)
        _equal_bits(block(x[::2]), reference(x[::2].contiguous()))
        fake = dense._fake_packed(x[:48], block.expand.weight, [], 0, "swiglu")
        assert fake.shape == (48, 256)
        for rows in (48, 320, 640):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                out = block(x[:rows])
            for _ in range(2):
                x.normal_()
                graph.replay()
                _equal_bits(out, reference(x[:rows]))
