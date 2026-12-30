"""Exercise the native vLLM verifier, local suffix proposer and batch-local CUDA fill."""

from __future__ import annotations

import os
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

_CUDA = os.getenv("HOTKERNEL_TEST_DENSE_CUDA") == "1"
pytestmark = pytest.mark.skipif(not _CUDA, reason="Requires the CUDA vLLM worker environment")

if TYPE_CHECKING or _CUDA:
    import torch
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler
    from vllm.v1.worker.gpu.spec_decode.suffix.speculator import SuffixSpeculator

    from hotkernel.workers import hotkernel_lookahead as lookahead


def _runner(monkeypatch: pytest.MonkeyPatch, slots: int = 2) -> SimpleNamespace:
    device = torch.device("cuda", torch.cuda.current_device())
    spec = SimpleNamespace(
        method="suffix",
        num_speculative_tokens=slots,
        suffix_decoding_max_tree_depth=3,
        suffix_decoding_max_cached_requests=0,
        suffix_decoding_corpus_tokens=0,
        enable_adaptive_verification=False,
        rejection_sample_method="standard",
        fly_entropy_threshold=0.3,
        fly_entropy_top_k=3,
    )
    config = SimpleNamespace(
        speculative_config=spec,
        model_config=SimpleNamespace(max_model_len=16),
        scheduler_config=SimpleNamespace(max_num_seqs=3),
    )
    # The batch maps to request slots 2 and 0. Their committed histories end in 10 and 14.
    histories = torch.tensor(
        [[4, 7, 13, 14], [0] * 4, [1, 2, 3, 10]], dtype=torch.int32, device=device
    )
    state = SimpleNamespace(
        all_token_ids=SimpleNamespace(gpu=histories),
        total_len=SimpleNamespace(gpu=torch.full((3,), 4, dtype=torch.int32, device=device)),
        prefill_len=SimpleNamespace(gpu=torch.zeros(3, dtype=torch.int32, device=device)),
    )
    # Provide identity logit processing without constructing a model. The actual verifier
    # and suffix classes run their CUDA kernels, including the ordinary rejection step.
    monkeypatch.setattr(lookahead, "Sampler", SimpleNamespace)
    sampler = SimpleNamespace(
        req_states=state,
        compute_nans=False,
        logprobs_mode="raw_logprobs",
        return_sampling_mask=False,
        trace_replay_state=None,
        use_fp64_gumbel=False,
        may_mask_logits=torch.zeros(3, dtype=torch.bool).numpy(),
        get_logprobs_dims=lambda _: None,
        apply_sampling_params=lambda logits, *_: logits,
        sampling_states=SimpleNamespace(
            temperature=SimpleNamespace(gpu=torch.zeros(3, device=device)),
            draft_temperature=SimpleNamespace(gpu=torch.zeros(3, device=device)),
            seeds=SimpleNamespace(gpu=torch.arange(3, device=device)),
        ),
    )
    return SimpleNamespace(
        device=device,
        vllm_config=config,
        speculative_config=spec,
        req_states=state,
        vocab_size=128,
        max_num_reqs=3,
        sampler=sampler,
        speculator=SuffixSpeculator(config, device, state),
        rejection_sampler=RejectionSampler(sampler, spec, device),
        cache_config=SimpleNamespace(enable_prefix_caching=False),
        model_state=SimpleNamespace(num_new_sampled_tokens_per_step=1),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=1
        ),
        pcp_manager=None,
        batch_sharder=None,
    )


def _batch(slots: int = 2) -> tuple[SimpleNamespace, torch.Tensor]:
    width = slots + 1
    mapping = torch.tensor([2, 0], dtype=torch.int64)
    offsets = torch.tensor([0, width, 2 * width], dtype=torch.int32)
    positions = torch.arange(width, device="cuda").repeat(2)
    seq_lens = torch.full((2,), width + 2, dtype=torch.int32)
    # Row zero rejects its first draft. Row one accepts token 13.
    tokens = [3, 77, 78][:width] + [7, 13, 79][:width]
    best = [10, 11, 12][:width] + [13, 14, 15][:width]
    logits = torch.zeros((len(best), 128), device="cuda")
    logits.scatter_(1, torch.tensor(best, device="cuda")[:, None], 10.0)
    batch = SimpleNamespace(
        num_reqs=2,
        num_draft_tokens=2 * slots,
        input_ids=torch.tensor(tokens, device="cuda", dtype=torch.int32),
        positions=positions + 2,
        logits_indices=torch.arange(len(tokens), device="cuda"),
        idx_mapping=mapping.cuda(),
        idx_mapping_np=mapping.numpy(),
        expanded_idx_mapping=mapping.repeat_interleave(width).cuda(),
        expanded_local_pos=positions.int(),
        cu_num_logits=offsets.cuda(),
        cu_num_logits_np=offsets.numpy(),
        seq_lens=seq_lens.cuda(),
        seq_lens_cpu_upper_bound=seq_lens,
    )
    return batch, logits


def _propose(
    suffix: lookahead.Lookahead, batch: SimpleNamespace, verified: SimpleNamespace, **kwargs: object
) -> torch.Tensor:
    last = suffix.req_states.all_token_ids.gpu[:, -1].long()
    return suffix.propose(
        batch,
        None,
        None,
        last,
        None,
        verified.num_sampled,
        verified.num_rejected,
        last,
        last,
        last,
        last,
        **kwargs,
    )


@pytest.mark.parametrize("slots", [1, 2])
def test_lookahead_keeps_native_verification_and_consumes_each_batch_once(
    monkeypatch: pytest.MonkeyPatch, slots: int
) -> None:
    runner = _runner(monkeypatch, slots)
    batch, logits = _batch(slots)
    reference = runner.rejection_sampler(logits.clone(), batch)
    assert lookahead.supported(runner)
    suffix = lookahead.install(runner)
    assert runner.speculator is suffix
    assert runner.rejection_sampler.enable_adaptive_verification is False
    assert not lookahead.supported(runner)
    verified = runner.rejection_sampler(logits, batch)
    assert torch.equal(reference.num_sampled, verified.num_sampled)
    assert torch.equal(reference.num_rejected, verified.num_rejected)
    assert verified.num_sampled.tolist() == [1, 2]
    assert suffix.counters() == [0] * 7
    for i, size in enumerate((1, 2)):
        assert torch.equal(
            reference.sampled_token_ids[i, :size], verified.sampled_token_ids[i, :size]
        )
    expected = [[11], [14]] if slots == 1 else [[11, 12], [15, 14]]
    assert _propose(suffix, batch, verified, num_speculative_tokens=slots).tolist() == expected
    assert suffix.counters() == [2 * slots - 1, 1, 2, 2 * slots, 1, 0, 0]
    assert _propose(suffix, batch, verified).tolist() == [[10] * slots, [14] * slots]
    assert suffix.counters() == [2 * slots - 1, 1, 2, 2 * slots, 1, 0, 1]
    assert suffix.pending is None
    assert suffix.proposals() == 2 * slots - 1


def test_lookahead_counts_verified_pairs_without_filling_slots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = _runner(monkeypatch)
    suffix = lookahead.install(runner)
    batch, logits = _batch()
    batch.input_ids[1:3] = torch.tensor([10, 11], device=runner.device)
    batch.input_ids[5] = 14
    for step in (1, 2):
        verified = runner.rejection_sampler(logits, batch)
        assert verified.num_sampled.tolist() == [3, 3]
        _propose(suffix, batch, verified, num_speculative_tokens=0)
        assert suffix.counters() == [0, step, 2 * step, 4 * step, 4 * step, 2 * step, 0]


@pytest.mark.parametrize("slots", [1, 2])
def test_lookahead_excludes_partial_prefills_and_dummy_passes(
    monkeypatch: pytest.MonkeyPatch, slots: int
) -> None:
    runner = _runner(monkeypatch, slots)
    suffix = lookahead.install(runner)
    batch, _ = _batch(slots)
    batch.num_draft_tokens = 0
    batch.cu_num_logits = torch.arange(3, dtype=torch.int32, device=runner.device)
    batch.expanded_idx_mapping = batch.idx_mapping
    verified = SimpleNamespace(
        num_sampled=torch.zeros(2, device=runner.device, dtype=torch.int32),
        num_rejected=torch.zeros(2, device=runner.device, dtype=torch.int32),
    )
    _propose(suffix, batch, verified, dummy_run=True)
    _propose(suffix, batch, verified, is_profile=True)
    assert suffix.counters() == [0] * 7
    _propose(suffix, batch, verified)
    assert suffix.counters() == [0, 1, 0, 0, 0, 0, 0]
    verified.num_sampled[1] = 1
    _propose(suffix, batch, verified)
    assert suffix.counters() == [0, 2, 1, 0, 0, 0, 0]


def test_lookahead_only_fills_empty_greedy_suffixes_within_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = _runner(monkeypatch)
    suffix = lookahead.install(runner)
    batch, logits = _batch()
    verified = runner.rejection_sampler(logits, batch)
    assert _propose(suffix, batch, verified, num_speculative_tokens=1).tolist() == [
        [11, 10],
        [15, 14],
    ]
    assert suffix.proposals() == 2
    runner.req_states.all_token_ids.gpu[2, -2] = 10
    verified = runner.rejection_sampler(logits, batch)
    runner.sampler.sampling_states.temperature.gpu[0] = 0.75
    assert _propose(suffix, batch, verified).tolist() == [[10, 10], [14, 14]]
    assert suffix.num_valid[:2].tolist() == [1, 0]
    assert suffix.proposals() == 2
    assert suffix.counters() == [2, 2, 4, 8, 2, 0, 0]


def test_lookahead_drops_stale_or_unusable_predictions(monkeypatch: pytest.MonkeyPatch) -> None:
    runner = _runner(monkeypatch)
    suffix = lookahead.install(runner)
    batch, logits = _batch()
    native = [[10, 10], [14, 14]]
    verified = runner.rejection_sampler(logits, batch)
    assert _propose(suffix, _batch()[0], verified).tolist() == native
    assert _propose(suffix, batch, verified).tolist() == native
    for budget in (0, -1, 3, True):
        verified = runner.rejection_sampler(logits, batch)
        assert _propose(suffix, batch, verified, num_speculative_tokens=budget).tolist() == native
    verified = runner.rejection_sampler(logits, batch)
    _propose(suffix, batch, verified, dummy_run=True)
    assert _propose(suffix, batch, verified).tolist() == native
    verified = runner.rejection_sampler(logits, batch)
    suffix.reset_state()
    assert _propose(suffix, batch, verified).tolist() == native
    assert suffix.proposals() == 0


def test_lookahead_checks_row_boundaries_and_owners(monkeypatch: pytest.MonkeyPatch) -> None:
    runner = _runner(monkeypatch)
    suffix = lookahead.install(runner)
    batch, logits = _batch()
    verified = runner.rejection_sampler(logits, batch)
    batch.expanded_idx_mapping[2] = 0
    batch.cu_num_logits[-1] = logits.shape[0] + 1
    assert _propose(suffix, batch, verified).tolist() == [[10, 10], [14, 14]]
    assert suffix.counters() == [0, 1, 0, 0, 0, 0, 2]
    batch, logits = _batch()
    verified = runner.rejection_sampler(logits, batch)
    batch.cu_num_logits = batch.cu_num_logits[:-1]
    assert _propose(suffix, batch, verified).tolist() == [[10, 10], [14, 14]]
    assert suffix.counters() == [0, 1, 0, 0, 0, 0, 3]
    batch, logits = _batch()
    verified = runner.rejection_sampler(logits, batch)
    verified.num_sampled[0] = 0
    verified.num_rejected[1] = 2
    assert _propose(suffix, batch, verified).tolist() == [[10, 10], [14, 14]]
    assert suffix.counters() == [0, 2, 0, 0, 0, 0, 5]
    assert suffix.proposals() == 0


def test_lookahead_rejects_unsupported_runners_before_installation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = _runner(monkeypatch)
    original = runner.rejection_sampler, runner.speculator
    assert not lookahead.supported(SimpleNamespace())
    settings = runner.speculative_config
    for instance, key, value in (
        (settings, "method", "ngram_gpu"),
        (settings, "num_speculative_tokens", 3),
        (settings, "suffix_decoding_max_cached_requests", 1),
        (settings, "suffix_decoding_corpus_tokens", 1),
        (settings, "enable_adaptive_verification", True),
        (runner.cache_config, "enable_prefix_caching", True),
        (runner.parallel_config, "tensor_parallel_size", 2),
        (runner.parallel_config, "pipeline_parallel_size", 2),
        (runner.parallel_config, "data_parallel_size", 2),
        (runner.sampler, "trace_replay_state", object()),
        (runner.rejection_sampler, "watermark_key", 1),
        (runner.rejection_sampler, "synthetic_conditional_rates", object()),
        (runner.rejection_sampler, "use_block_verification", True),
        (runner.rejection_sampler, "fly_window_size", 1),
        (runner, "batch_sharder", object()),
        (runner, "pcp_manager", object()),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(instance, key, value)
            assert not lookahead.supported(runner)
            with pytest.raises(RuntimeError, match="Lookahead"):
                lookahead.install(runner)
            assert original == (runner.rejection_sampler, runner.speculator)
    assert lookahead.supported(runner)
