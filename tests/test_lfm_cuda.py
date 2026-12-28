"""Run in the pinned vLLM image on Ada with the projection worker mounted."""

from __future__ import annotations

import os

import pytest

pytestmark = pytest.mark.skipif(
    os.getenv("HOTKERNEL_TEST_LFM_CUDA") != "1",
    reason="Requires the isolated vLLM 0.36.0 image on an Ada GPU",
)


def test_projection_matches_every_bf16_bit() -> None:
    import torch  # noqa: PLC0415
    from vllm.model_executor.determinism.batch_invariant import matmul_persistent  # noqa: PLC0415

    from hotkernel.workers import hotkernel_lfm as lfm  # noqa: PLC0415

    assert torch.cuda.get_device_capability() == (8, 9)
    generator = torch.Generator(device="cuda").manual_seed(42)
    options = {"dtype": torch.bfloat16, "device": "cuda", "generator": generator}
    sizes = (
        1,
        2,
        3,
        7,
        8,
        15,
        16,
        17,
        29,
        31,
        32,
        63,
        64,
        65,
        127,
        129,
        255,
        511,
        512,
        513,
        719,
        1023,
        1024,
        1025,
        1513,
        2048,
        2049,
        4095,
        4096,
    )
    for n, k in [*lfm._PROJECTIONS, lfm._HEAD]:
        weight = torch.randn((n, k), **options)
        for m in sizes:
            if (n, k) == lfm._HEAD and m > 32:
                continue
            x = torch.randn((m, k), **options)
            expected = matmul_persistent(x, weight.t())
            actual = torch.ops.hotkernel_lfm.project(x, weight)
            assert torch.equal(actual.view(torch.int16), expected.view(torch.int16)), (m, n, k)


def test_projection_rejects_unsafe_layouts() -> None:
    import torch  # noqa: PLC0415

    from hotkernel.workers import hotkernel_lfm as lfm  # noqa: PLC0415

    inputs = torch.empty((16, 1024), device="cuda", dtype=torch.bfloat16)
    weight = inputs.new_empty((1024, 1024))
    for x, w in (
        (inputs[::2], weight),
        (inputs[:, :-1], weight),
        (inputs, weight[:8]),
        (inputs, weight.t()),
        (inputs.float(), weight),
        (inputs[:0], weight),
    ):
        with pytest.raises(ValueError, match="Unsupported LFM projection"):
            lfm._project(x, w)
