"""Reuse discarded target predictions as guesses for empty local suffix drafts.

The discarded rows assumed a rejected prefix. Only the next ordinary vLLM
verification can accept their tokens. No rejected model state is reused.
"""

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl
from torch import Tensor
from typing_extensions import override
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler
from vllm.v1.worker.gpu.spec_decode.suffix.speculator import SuffixSpeculator

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.sample.output import SamplerOutput
    from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache

_MATRIX_DIMS = 2
_SLOTS = (1, 2)
_COUNTERS = 7


@triton.jit  # ty: ignore[dynamic-function-decorator-return] -- optional GPU dependency
def _count_verification(counters, width, taken):  # noqa: ANN001, ANN202
    # One token comes from the target even on rejection. The verified prefix
    # excludes it, and a pair contributes two accepted tokens but only one row.
    tl.atomic_add(counters + 2, 1, sem="relaxed")
    if width > 1:
        tl.atomic_add(counters + 3, width - 1, sem="relaxed")
    accepted = taken - 1
    if accepted > 0:
        tl.atomic_add(counters + 4, accepted, sem="relaxed")
    if accepted > 1:
        tl.atomic_add(counters + 5, 1, sem="relaxed")


@triton.jit  # ty: ignore[dynamic-function-decorator-return] -- optional GPU dependency
def _fill_suffix(picks, offsets, mapping, owners, sampled, rejected, valid, drafts, temperature, counters, rows, capacity, budget, slots: tl.constexpr):  # noqa: ANN001, ANN202, PLR0913, PLR0917, E501  # fmt: skip
    b = tl.program_id(0).to(tl.int64)
    if b == 0:
        tl.atomic_add(counters + 1, 1, sem="relaxed")
    req = tl.load(mapping + b).to(tl.int64)
    lo = tl.load(offsets + b).to(tl.int64)
    hi = tl.load(offsets + b + 1).to(tl.int64)
    take = tl.load(sampled + b).to(tl.int64)
    drop = tl.load(rejected + b).to(tl.int64)
    if (
        (req < 0)
        | (req >= capacity)
        | (lo < 0)
        | (hi <= lo)
        | (hi > rows)
        | ((b == 0) & (lo != 0))
        | ((b == tl.num_programs(0) - 1) & (hi != rows))
        | (hi - lo > slots + 1)
    ):
        tl.atomic_add(counters + 6, 1, sem="relaxed")
        return
    owned = tl.load(owners + lo) == req
    for i in tl.static_range(1, slots + 1):
        owned = owned & (tl.load(owners + lo + i, mask=lo + i < hi, other=req) == req)
    if ~owned:
        tl.atomic_add(counters + 6, 1, sem="relaxed")
        return
    # Intermediate prefill chunks produce no sampled token and verify no drafts.
    if (take == 0) & (drop == 0) & (hi - lo == 1):
        return
    if (take < 1) | (drop < 0) | (take + drop != hi - lo):
        tl.atomic_add(counters + 6, 1, sem="relaxed")
        return
    _count_verification(counters, hi - lo, take)
    if (drop == 0) | (budget == 0):
        return
    if (tl.load(temperature + req) != 0.0) | (tl.load(valid + b) != 0):
        return
    row = lo + take
    count = tl.minimum(drop, budget)
    lane = tl.arange(0, slots)
    candidates = tl.load(picks + row + lane, mask=lane < count, other=0)
    tl.store(drafts + b * slots + lane, candidates, mask=lane < count)
    tl.atomic_add(counters, count, sem="relaxed")


def _indices(value: Tensor, size: int, device: torch.device) -> bool:
    return bool(
        isinstance(value, Tensor)
        and value.device == device
        and value.shape == (size,)
        and value.dtype in (torch.int32, torch.int64)
        and value.is_contiguous()
    )


def supported(runner: "GPUModelRunner") -> bool:
    """Check the loaded engine without changing its configuration or reading GPU values."""
    try:
        spec = runner.speculative_config
        suffix = runner.speculator
        verifier = runner.rejection_sampler
        parallel = runner.parallel_config
        temperature = runner.sampler.sampling_states.temperature.gpu
        return bool(
            type(suffix) is SuffixSpeculator
            and type(verifier) is RejectionSampler
            and type(runner.sampler) is Sampler
            and verifier.sampler is runner.sampler
            and spec is runner.vllm_config.speculative_config
            and spec.method == "suffix"
            and type(spec.num_speculative_tokens) is int
            and spec.num_speculative_tokens in _SLOTS
            and spec.num_speculative_tokens
            == suffix.num_speculative_steps
            == verifier.num_speculative_steps
            and spec.suffix_decoding_max_cached_requests == 0
            and spec.suffix_decoding_corpus_tokens == 0
            and not suffix.has_corpus
            and not runner.cache_config.enable_prefix_caching
            and not spec.enable_adaptive_verification
            and not suffix.enable_adaptive_verification
            and not verifier.enable_adaptive_verification
            and not verifier.use_block_verification
            and not verifier.fly_window_size
            and verifier.synthetic_conditional_rates is None
            and verifier.watermark_key is None
            and runner.sampler.trace_replay_state is None
            and runner.model_state.num_new_sampled_tokens_per_step == 1
            and runner.batch_sharder is None
            and runner.pcp_manager is None
            and parallel.tensor_parallel_size
            == parallel.pipeline_parallel_size
            == parallel.data_parallel_size
            == 1
            and suffix.max_num_reqs == runner.max_num_reqs
            and temperature.is_cuda
            and temperature.device == suffix.drafts.device
            and temperature.dtype == torch.float32
            and temperature.ndim == 1
            and temperature.numel() >= runner.max_num_reqs
            and temperature.is_contiguous()
            and _indices(suffix.num_valid, runner.max_num_reqs, temperature.device)
        )
    except AttributeError:
        return False


class Lookahead(SuffixSpeculator):
    """Keep real suffix matches intact and fill only completely empty rows."""

    def __init__(self, runner: "GPUModelRunner") -> None:
        """Bind to the worker's own request slots and target temperatures."""
        super().__init__(runner.vllm_config, runner.device, runner.req_states)
        self._temperature = runner.sampler.sampling_states.temperature
        self._counters = torch.zeros(_COUNTERS, device=runner.device, dtype=torch.int64)
        self.pending: tuple[InputBatch, Tensor] | None = None

    def counters(self) -> list[int]:
        """Snapshot proposals, steps, sampled rows, verified slots, accepted, pairs and errors.

        Verification includes native suffix drafts, before client stop and length limits.
        A step may consist entirely of partial prefills and have no sampled rows.
        """
        return [int(value) for value in self._counters.tolist()]

    def proposals(self) -> int:
        """Read the cumulative number of filled slots outside timed passes."""
        return int(self._counters[0].item())

    @override
    def reset_state(self) -> None:
        self.pending = None
        super().reset_state()

    @override
    def propose(
        self,
        input_batch: "InputBatch",
        attn_metadata: object,
        slot_mappings: object,
        last_hidden_states: Tensor,
        aux_hidden_states: list[Tensor] | None,
        num_sampled: Tensor,
        num_rejected: Tensor,
        last_sampled: Tensor,
        next_prefill_tokens: Tensor,
        temperature: Tensor,
        seeds: Tensor,
        *args: object,
        **kwargs: object,
    ) -> Tensor:
        """Consume predictions from this exact verification call at most once."""
        pending, self.pending = self.pending, None
        drafts = super().propose(
            input_batch,
            attn_metadata,
            slot_mappings,
            last_hidden_states,
            aux_hidden_states,
            num_sampled,
            num_rejected,
            last_sampled,
            next_prefill_tokens,
            temperature,
            seeds,
            *args,
            **kwargs,
        )
        if kwargs.get("dummy_run") or kwargs.get("is_profile"):
            return drafts
        slots = self.num_speculative_steps
        budget = kwargs.get("num_speculative_tokens", slots)
        size = input_batch.num_reqs
        device = self._counters.device
        if not size:
            return drafts
        if pending is None and input_batch.num_draft_tokens == 0:
            # vLLM bypasses the rejection sampler for ordinary generation and prefill.
            picks = input_batch.expanded_idx_mapping
            budget = 0
        elif pending is not None and pending[0] is input_batch:
            picks = pending[1]
        else:
            self._counters[-1].add_(1)
            return drafts
        if (
            not args
            and type(budget) is int
            and 0 <= budget <= slots
            and 0 < size <= self.max_num_reqs
            and drafts.shape == (size, slots)
            and drafts.device == device
            and drafts.dtype == torch.int64
            and drafts.is_contiguous()
            and _indices(input_batch.cu_num_logits, size + 1, device)
            and _indices(input_batch.idx_mapping, size, device)
            and picks.numel() == size + input_batch.num_draft_tokens
            and _indices(input_batch.expanded_idx_mapping, picks.numel(), device)
            and _indices(num_sampled, size, device)
            and _indices(num_rejected, size, device)
        ):
            _fill_suffix[(size,)](
                picks,
                input_batch.cu_num_logits,
                input_batch.idx_mapping,
                input_batch.expanded_idx_mapping,
                num_sampled,
                num_rejected,
                self.num_valid,
                drafts,
                self._temperature.gpu,
                self._counters,
                picks.numel(),
                self.max_num_reqs,
                budget,
                slots,
                num_warps=1,
            )
        else:
            self._counters[-1].add_(1)
        return drafts


class _Capture:
    """Delegate verification unchanged and retain only a batch-local greedy prediction."""

    def __init__(self, runner: "GPUModelRunner", suffix: Lookahead) -> None:
        self.verifier = runner.rejection_sampler
        self.vocab_size = runner.vocab_size
        self.suffix = suffix

    @property
    def enable_adaptive_verification(self) -> bool:
        """Expose the verifier's fixed draft mode during vLLM graph warmup."""
        return bool(self.verifier.enable_adaptive_verification)

    def __call__(
        self,
        logits: Tensor,
        input_batch: "InputBatch",
        draft_logits: "DraftLogitsCache | None" = None,
    ) -> "SamplerOutput":
        self.suffix.pending = None
        result = self.verifier(logits, input_batch, draft_logits)
        size = input_batch.num_reqs
        if (
            draft_logits is None
            and type(size) is int
            and 0 < size <= self.suffix.max_num_reqs
            and type(input_batch.num_draft_tokens) is int
            and 0 < input_batch.num_draft_tokens <= size * self.suffix.num_speculative_steps
            and logits.ndim == _MATRIX_DIMS
            and logits.device == self.suffix.drafts.device
            and logits.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and logits.shape == (size + input_batch.num_draft_tokens, self.vocab_size)
        ):
            self.suffix.pending = input_batch, logits.argmax(dim=1)
        return result


def install(runner: "GPUModelRunner") -> Lookahead:
    """Attach to a single compatible model runner before its first request."""
    if not supported(runner):
        msg = "Lookahead requires local one- or two-token suffix verification on one CUDA device."
        raise RuntimeError(msg)
    suffix = Lookahead(runner)
    runner.rejection_sampler = _Capture(runner, suffix)
    runner.speculator = suffix
    return suffix
