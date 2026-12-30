"""Check the bundled CUDA kernels and the weight reader against the stock operators."""

from __future__ import annotations

import itertools
import os
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

_CUDA = os.getenv("HOTKERNEL_TEST_DENSE_CUDA") == "1"
pytestmark = pytest.mark.skipif(not _CUDA, reason="Requires the CUDA vLLM worker environment")

if TYPE_CHECKING or _CUDA:
    import torch
    from vllm.v1.attention.backends.flash_attn import AttentionType, FlashAttentionImpl

    from hotkernel.workers import hotkernel_attention as attention
    from hotkernel.workers import hotkernel_dense as dense
    from hotkernel.workers import hotkernel_native as native
    from hotkernel.workers import hotkernel_packing as packing
    from hotkernel.workers import hotkernel_prefetch as prefetch


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.view(torch.int16)


@pytest.mark.parametrize(
    ("m", "n"), [(1, 32), (2, 33), (3, 997), (7, 16384), (8, 23199), (31, 40961), (48, 65536)]
)
def test_shortlist_keeps_the_largest_scores(m: int, n: int) -> None:
    assert dense._select() is not None
    normal = torch.randn((m, n), device="cuda", dtype=torch.bfloat16)
    spikes = normal.clone()
    spikes[:, ::32] += 64
    ties = torch.randint(-3, 4, (m, n), device="cuda").bfloat16()
    zeros = torch.zeros_like(normal)
    zeros[:, ::2] = -0.0
    for scores in (normal, spikes, ties, zeros, torch.full_like(normal, -torch.inf)):
        before = scores.clone()
        ids = dense._shortlist(scores)
        assert torch.equal(_bits(scores), _bits(before))
        assert ids.shape == (m, 32)
        assert all(len(set(row)) == 32 for row in ids.tolist())
        kept = scores.gather(1, ids).sort(dim=1, descending=True).values
        assert torch.equal(kept, scores.topk(32, dim=1).values)


def test_shortlist_without_a_compiler_uses_topk(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(native.shutil, "which", lambda *_, **__: None)
    assert native.build("hotkernel_shortlist") is None
    monkeypatch.setattr(dense, "_select", lambda: None)
    scores = torch.randn((3, 997), device="cuda", dtype=torch.bfloat16)
    expected = scores.topk(32, dim=1).indices.sort(dim=1).values
    assert torch.equal(dense._shortlist(scores).sort(dim=1).values, expected)


def _attention_batch(
    lengths: list[int], counts: list[int], layout: tuple[int, int, int], size: int
) -> tuple[torch.Tensor, torch.Tensor, SimpleNamespace]:
    heads, groups, page = layout
    qheads, b = heads * groups, len(lengths)
    slots = (max(lengths) + 127) // 128 * 128 // page
    options = {"device": "cuda", "dtype": torch.bfloat16}
    # Packed QKV output leaves a gap between query rows, as in a real decoder.
    query = torch.randn((sum(counts), qheads + 2 * heads, size), **options)[:, :qheads]
    cache = torch.randn((b * slots, heads, page, 2 * size), **options)

    def index(values: list[int]) -> torch.Tensor:
        return torch.tensor(values, device="cuda", dtype=torch.int32)

    metadata = SimpleNamespace(
        causal=True,
        max_num_splits=1,
        scheduler_metadata=None,
        mm_prefix_query_range_tensor=None,
        rswa_prefix_lens=None,
        max_query_len=max(counts),
        max_seq_len=max(lengths),
        num_actual_tokens=sum(counts),
        query_start_loc=index([0, *itertools.accumulate(counts)]),
        seq_lens=index(lengths),
        block_table=torch.randperm(b * slots, dtype=torch.int32, device="cuda").view(b, slots),
    )
    return query, cache, metadata


@pytest.mark.parametrize("size", [64, 128])
@pytest.mark.parametrize(
    ("lengths", "counts", "layout"),
    [
        ([3, 4, 63, 64, 65, 127, 128, 129, 513, 2048], [3] * 10, (8, 2, 16)),
        ([400, 31, 1500, 700], [3, 1, 2, 3], (8, 2, 16)),
        ([900], [3], (4, 2, 32)),
        ([64, 700, 65], [2, 1, 2], (3, 3, 16)),
        ([400, 31, 1500, 700], [2] * 4, (4, 4, 16)),
    ],
)
def test_grouped_attention_matches_flash_attention(
    lengths: list[int], counts: list[int], layout: tuple[int, int, int], size: int
) -> None:
    heads, groups, _ = layout
    source = FlashAttentionImpl(heads * groups, size, size**-0.5, heads, None, None, "auto")
    source.attn_type = AttentionType.DECODER
    assert attention.eligible(source)
    model = torch.nn.Module()
    model.layer = torch.nn.Module()
    model.layer.impl = source
    (grouped,) = attention.install(model, native)
    unit = torch.ones(1, device="cuda")
    scales = {f"_{name}_scale": unit for name in "qkv"} | {f"_{n}_scale_float": 1.0 for n in "qkv"}
    layer = SimpleNamespace(**scales)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        query, cache, metadata = _attention_batch(lengths, counts, layout, size)

        def run(impl: FlashAttentionImpl) -> torch.Tensor:
            output = torch.full_like(query.contiguous(), torch.nan)
            return impl.forward(layer, query, None, None, cache, metadata, output)

        assert torch.equal(_bits(run(grouped)), _bits(run(source)))
        assert grouped.launches == 1
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            replayed = run(grouped)
        for _ in range(2):
            query.normal_()
            graph.replay()
            assert torch.equal(_bits(replayed), _bits(run(source)))


def test_grouped_attention_leaves_other_layouts_alone() -> None:
    wide = FlashAttentionImpl(8, 256, 256**-0.5, 4, None, None, "auto")
    model = torch.nn.Module()
    model.layer = torch.nn.Module()
    model.layer.impl = wide
    assert attention.install(model, native) == []
    assert model.layer.impl is wide


def test_weight_reader_changes_no_output_bits(monkeypatch: pytest.MonkeyPatch) -> None:
    with torch.cuda.stream(torch.cuda.Stream()):
        weights = [torch.randn((1024, 1024), device="cuda", dtype=torch.bfloat16) for _ in "abc"]
        packed = [parts for weight in weights if (parts := packing.pack(weight, 32))]
        assert len(packed) == len(weights)
        reader = prefetch.Prefetcher([parts[:3] for parts in packed])
        x = torch.randn((48, 1024), device="cuda", dtype=torch.bfloat16)

        def forward(*, read: bool) -> torch.Tensor:
            y = x
            # Execute out of slot order: the reader must learn the order from the first pass.
            for slot in (2, 0, 1):
                progress, step = None, 0
                if read:
                    reader.observe(slot)
                    progress, step = reader.begin(slot)
                y = packing.project(
                    y, *packed[slot], warps=4, stages=2, progress=progress, step=step
                )
                if read:
                    reader.end(slot)
            return y

        expected = forward(read=False)
        for passes in (0, 1, 2):
            assert torch.equal(_bits(forward(read=True)), _bits(expected))
            assert reader.passes == passes
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            replayed = forward(read=True)
        for _ in range(2):
            x.normal_()
            graph.replay()
            assert torch.equal(_bits(replayed), _bits(forward(read=False)))
        # A piecewise graph can end between two projections, so the reader stays off.
        monkeypatch.setattr(prefetch, "in_piecewise_cudagraph", lambda: True)
        assert torch.equal(_bits(forward(read=True)), _bits(forward(read=False)))
        assert reader.passes == 3
