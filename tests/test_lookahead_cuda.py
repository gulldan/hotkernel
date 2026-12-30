"""Exercise the native vLLM verifier, local suffix proposer and batch-local CUDA fill."""

from __future__ import annotations

import hashlib
import os
from importlib import import_module
from pathlib import Path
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
        num_tokens=len(tokens),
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
    suffix: lookahead.Lookahead,
    batch: SimpleNamespace,
    verified: SimpleNamespace,
    *,
    hidden: torch.Tensor | None = None,
    **kwargs: object,
) -> torch.Tensor:
    last = suffix.req_states.all_token_ids.gpu[:, -1].long()
    return suffix.propose(
        batch,
        None,
        None,
        last if hidden is None else hidden,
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
    assert suffix.draft_sha256 is None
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


def _calibrated(
    monkeypatch: pytest.MonkeyPatch,
    root: Path,
) -> tuple[SimpleNamespace, torch.nn.Module, dict[str, torch.Tensor]]:
    if torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("FP8 proposal weights require CUDA compute capability 8.9+")
    runner = _runner(monkeypatch)
    model = torch.nn.ModuleList([torch.nn.Identity() for _ in range(3)])
    runner.get_model = lambda: model
    runner.max_num_tokens = 16
    config = runner.vllm_config.model_config
    config.hf_text_config = SimpleNamespace(num_hidden_layers=3, hidden_size=64)
    config.get_vocab_size = lambda: runner.vocab_size
    identity = torch.eye(64, dtype=torch.bfloat16)
    weights = {
        "embedding": torch.zeros((128, 64), dtype=torch.bfloat16),
        "merge": torch.cat((torch.zeros_like(identity), identity), dim=1),
        "update": identity.clone(),
        "out": identity[:32].clone(),
        "middle": identity.clone(),
        "vocab": torch.arange(32),
    }
    # The first token depends only on the tapped features. The second depends
    # only on the first proposal via the folded token embedding.
    weights["embedding"][4, 9] = 1
    weights["embedding"][5, 12] = 1
    runner.vllm_config.additional_config = {
        "hotkernel_lookahead": True,
        "hotkernel_draft_head": str(root / "draft.safetensors"),
    }
    _save_head(runner, weights)
    return runner, model, weights


def _save_head(runner: SimpleNamespace, weights: dict[str, torch.Tensor]) -> None:
    params = runner.vllm_config.additional_config
    path = Path(params["hotkernel_draft_head"])
    import_module("safetensors.torch").save_file(weights, path, metadata={"depth": "3", "tap": "2"})
    params["hotkernel_draft_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()


def test_calibrated_draft_uses_the_committed_row_and_native_verifier(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    runner, model, _ = _calibrated(monkeypatch, tmp_path)
    verifier = runner.rejection_sampler
    suffix = lookahead.install(runner)
    assert suffix.head is not None
    assert suffix.draft_sha256 == runner.vllm_config.additional_config["hotkernel_draft_sha256"]
    assert runner.rejection_sampler is verifier
    batch, logits = _batch()
    verified = runner.rejection_sampler(logits, batch)
    states = torch.zeros((8, 64), device=runner.device, dtype=torch.bfloat16)
    batch.logits_indices += 2
    batch.num_tokens += 2
    states[2, 4] = 1
    states[6, 5] = 1
    model[1](states)
    labels = torch.zeros_like(states)
    assert _propose(suffix, batch, verified, hidden=labels).tolist() == [[4, 9], [5, 12]]
    assert suffix.counters() == [4, 1, 2, 4, 1, 0, 0]
    model[1](states)
    assert _propose(suffix, batch, verified, hidden=labels, num_speculative_tokens=1).tolist() == [
        [4, 10],
        [5, 14],
    ]
    assert suffix.counters() == [6, 2, 4, 8, 2, 0, 0]
    # A repeated pair takes precedence over the auxiliary head. Non-greedy
    # requests must always retain the ordinary suffix output.
    runner.req_states.all_token_ids.gpu[2, :2] = runner.req_states.all_token_ids.gpu[2, 2:]
    runner.sampler.sampling_states.temperature.gpu[0] = 0.5
    model[1](states)
    assert _propose(suffix, batch, verified, hidden=labels).tolist() == [[3, 10], [14, 14]]
    assert suffix.counters() == [6, 3, 6, 12, 3, 0, 0]


@pytest.mark.parametrize(
    "invalid", ["digest", "shape", "ids", "duplicate", "dtype", "tap", "shared", "missing", "nan"]
)
def test_calibrated_draft_rejects_incompatible_heads_before_attaching_hooks(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    invalid: str,
) -> None:
    runner, model, weights = _calibrated(monkeypatch, tmp_path)
    original = runner.rejection_sampler, runner.speculator
    if invalid == "shape":
        weights["out"] = weights["out"][:, :-1].contiguous()
    elif invalid == "ids":
        weights["vocab"][0] = 128
    elif invalid == "duplicate":
        weights["vocab"][0] = 1
    elif invalid == "nan":
        weights["embedding"][0, 1] = float("nan")
    elif invalid == "dtype":
        weights["merge"] = weights["merge"].float()
    elif invalid == "tap":
        runner.vllm_config.model_config.hf_text_config.num_hidden_layers = 4
    elif invalid == "shared":
        model[2] = model[1]
    elif invalid == "missing":
        del weights["middle"]
    _save_head(runner, weights)
    if invalid == "digest":
        runner.vllm_config.additional_config["hotkernel_draft_sha256"] = "0" * 64
    with pytest.raises(ValueError, match=r"draft|calibrated"):
        lookahead.install(runner)
    assert original == (runner.rejection_sampler, runner.speculator)
    assert not model[1]._forward_hooks


def test_calibrated_draft_state_includes_only_aligned_residuals() -> None:
    buffer = torch.zeros((8, 64), dtype=torch.bfloat16, device="cuda")
    sample = torch.ones_like(buffer[:2])
    rows = torch.zeros(1, dtype=torch.int32, device="cuda")
    lookahead._capture_state(buffer, (sample, sample), rows)
    assert rows.item() == len(sample)
    assert torch.equal(buffer[:2], sample + sample)
    assert not bool(buffer[2:].any())
    for invalid in ((sample, None), (sample, sample[0]), sample.float(), sample.t()):
        with pytest.raises(ValueError, match="residual"):
            lookahead._capture_state(buffer, invalid, rows)


def test_calibrated_draft_reuses_the_tap_buffer_on_cuda_graph_replay(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    runner, model, _ = _calibrated(monkeypatch, tmp_path)
    suffix = lookahead.install(runner)
    batch, logits = _batch()
    verified = runner.rejection_sampler(logits, batch)
    features = torch.zeros((12, 64), device=runner.device, dtype=torch.bfloat16)
    features[:, 4] = 1
    hidden = torch.zeros_like(features)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        model[1](features)
        _propose(suffix, batch, verified, hidden=hidden)
    torch.cuda.current_stream().wait_stream(stream)
    graphs = {}
    for length in (6, 12):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            model[1](features[:length])
        graphs[length] = graph
    for length, column, expected in [(12, 5, [5, 12]), (6, 4, [4, 9]), (12, 4, [4, 9])]:
        features.zero_()
        features[:, column] = 1
        graphs[length].replay()
        assert _propose(suffix, batch, verified, hidden=hidden[:length]).tolist() == [
            expected,
            expected,
        ]
        assert suffix.head.tap_rows.item() == 0
    assert suffix.counters() == [16, 4, 8, 16, 4, 0, 0]


def test_draft_rejects_missing_or_short_taps_and_padded_indices(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    runner, model, _ = _calibrated(monkeypatch, tmp_path)
    suffix = lookahead.install(runner)
    batch, logits = _batch()
    verified = runner.rejection_sampler(logits, batch)
    features = torch.zeros((12, 64), device=runner.device, dtype=torch.bfloat16)
    features[:, 4] = 1
    hidden = torch.zeros_like(features)
    native = [[10, 10], [14, 14]]

    def check(expected: list[list[int]]) -> None:
        assert _propose(suffix, batch, verified, hidden=hidden).tolist() == expected

    model[1](features)
    check([[4, 9], [4, 9]])
    # No second forward. A replay must not pick up either request's old features.
    check(native)
    assert suffix.counters()[-1] == 2
    model[1](features[:4])
    check(native)
    assert suffix.counters()[-1] == 4
    model[1](features[:6])
    check([[4, 9], [4, 9]])
    model[1](features)
    batch.logits_indices[4] = batch.num_tokens
    check([[4, 9], native[1]])
    assert suffix.counters()[-1] == 5


@pytest.mark.parametrize("case", ["reset", "profile", "dummy", "zero_budget", "invalid"])
def test_draft_discards_a_tap_after_skipped_or_invalid_steps(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, case: str
) -> None:
    runner, model, _ = _calibrated(monkeypatch, tmp_path)
    suffix = lookahead.install(runner)
    batch, logits = _batch()
    verified = runner.rejection_sampler(logits, batch)
    features = torch.ones((8, 64), device=runner.device, dtype=torch.bfloat16)
    model[1](features)
    if case == "reset":
        suffix.reset_state()
    else:
        kwargs = {"dummy_run": case == "dummy", "is_profile": case == "profile"}
        _propose(
            suffix,
            batch,
            verified,
            hidden=features[:1] if case == "invalid" else features,
            num_speculative_tokens=0 if case == "zero_budget" else 2,
            **kwargs,
        )
    assert suffix.head.tap_rows.item() == 0
    assert _propose(suffix, batch, verified, hidden=features).tolist() == [[10, 10], [14, 14]]
    assert suffix.proposals() == 0
