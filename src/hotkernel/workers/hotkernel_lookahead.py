"""Propose greedy tokens locally while leaving acceptance to vLLM's verifier."""

import hashlib
import json
from importlib import import_module
from pathlib import Path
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
def _verified_row(b, offsets, mapping, owners, sampled, rejected, counters, rows, capacity, slots: tl.constexpr):  # noqa: ANN001, ANN202, PLR0913, PLR0917, E501  # fmt: skip
    if b == 0:
        tl.atomic_add(counters + 1, 1, sem="relaxed")
    req = tl.load(mapping + b).to(tl.int64)
    lo = tl.load(offsets + b).to(tl.int64)
    hi = tl.load(offsets + b + 1).to(tl.int64)
    take = tl.load(sampled + b).to(tl.int64)
    drop = tl.load(rejected + b).to(tl.int64)
    valid = (
        (req >= 0)
        & (req < capacity)
        & (lo >= 0)
        & (lo < hi)
        & (hi <= rows)
        & ((b != 0) | (lo == 0))
        & ((b != tl.num_programs(0) - 1) | (hi == rows))
        & (hi - lo <= slots + 1)
    )
    for i in tl.static_range(0, slots + 1):
        owned = tl.load(owners + lo + i, mask=valid & (lo + i < hi), other=req) == req
        valid = valid & owned
    # Intermediate prefill chunks produce no sampled token and verify no drafts.
    partial = (take == 0) & (drop == 0) & (hi - lo == 1)
    ready = valid & (take > 0) & (take <= hi - lo) & (drop >= 0) & (take + drop == hi - lo)
    if ready:
        _count_verification(counters, hi - lo, take)
    elif ~(valid & partial):
        tl.atomic_add(counters + 6, 1, sem="relaxed")
    return req, lo, take, drop, ready


@triton.jit  # ty: ignore[dynamic-function-decorator-return] -- optional GPU dependency
def _fill_suffix(picks, offsets, mapping, owners, sampled, rejected, valid, drafts, temperature, counters, rows, capacity, budget, slots: tl.constexpr):  # noqa: ANN001, ANN202, PLR0913, PLR0917, E501  # fmt: skip
    b = tl.program_id(0).to(tl.int64)
    req, lo, take, drop, valid_row = _verified_row(
        b, offsets, mapping, owners, sampled, rejected, counters, rows, capacity, slots
    )
    if ~valid_row:
        return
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


@triton.jit  # ty: ignore[dynamic-function-decorator-return] -- optional GPU dependency
def _gather(h, middle, tap_rows, stride, indices, offsets, reqmap, owners, sampled, rejected, last, temp, out, tokens, capacity, rows, numrows, vocab, counters, scratch, pitch, nblocks, radix, width: tl.constexpr, dim: tl.constexpr, block: tl.constexpr):  # noqa: ANN001, ANN202, PLR0913, PLR0917, E501  # fmt: skip
    b = tl.program_id(0).to(tl.int64)
    req, lo, count, _, valid = _verified_row(
        b, offsets, reqmap, owners, sampled, rejected, counters, numrows, capacity, 2
    )
    # Keep a request's own continuation if at least two suffix tokens matched.
    # vLLM packs each score as match length times radix plus the earlier end position.
    j = tl.arange(0, width)
    best = tl.max(tl.load(scratch + b * pitch + j, mask=j < nblocks, other=0), 0)
    pos = lo + count - 1
    row = tl.load(indices + pos, mask=valid, other=0).to(tl.int64)
    current = (tl.load(tap_rows) >= rows) & (row >= 0) & (row < rows)
    if valid & ~current:
        tl.atomic_add(counters + 6, 1, sem="relaxed")
    ok = valid & current & (best < 2 * radix)
    t = tl.load(last + req, mask=ok, other=0).to(tl.int64)
    ok = ok & (t >= 0) & (t < vocab) & (tl.load(temp + req, mask=ok, other=1.0) == 0.0)
    i = tl.arange(0, block)
    x = tl.load(h + row * stride + i, mask=ok & (i < dim), other=0.0).to(tl.float32)
    norm = tl.rsqrt(tl.sum(x * x, 0) / dim + 1.0e-6)
    y = tl.load(middle + row * dim + i, mask=ok & (i < dim), other=0.0).to(tl.float32)
    other = tl.rsqrt(tl.sum(y * y, 0) / dim + 1.0e-6)
    tl.store(out + b * (2 * dim) + i, x * norm, mask=i < dim)
    tl.store(out + b * (2 * dim) + dim + i, y * other, mask=i < dim)
    tl.store(tokens + b, tl.where(ok, t, -1))


@triton.jit  # ty: ignore[dynamic-function-decorator-return] -- optional GPU dependency
def _choose(scores, vocab, tokens, drafts, total, tap_rows, choices: tl.constexpr, stage: tl.constexpr, vocab_size, hidden, inp, dim: tl.constexpr, block: tl.constexpr):  # noqa: ANN001, ANN202, PLR0913, PLR0917, E501  # fmt: skip
    b = tl.program_id(0)
    if stage == 0:
        # A later launch can clear the marker after all gather blocks have read it.
        tl.store(tap_rows, 0, mask=b == 0)
    if tl.load(tokens + b) < 0:
        return
    x = tl.load(scores + b * choices + tl.arange(0, choices))
    candidate = tl.argmax(x, 0)
    token = tl.load(vocab + candidate).to(tl.int64)
    if (token < 0) | (token >= vocab_size):
        tl.store(tokens + b, -1)
        return
    tl.store(drafts + b * 2 + stage, token)
    tl.atomic_add(total, 1, sem="relaxed")
    if stage == 0:
        i = tl.arange(0, block)
        h = tl.load(hidden + b * dim + i, mask=i < dim, other=0.0).to(tl.float32)
        norm = tl.rsqrt(tl.sum(h * h, 0) / dim + 1.0e-6)
        tl.store(inp + b * dim + i, h * norm, mask=i < dim)
        tl.store(tokens + b, token)


_BLOCK_K = 64
_MIN_N = 32
_INT_LIMIT = 1 << 31
_MAX_VECTOR = 1 << 16
_CHUNK = 1 << 20


@triton.jit  # ty: ignore[dynamic-function-decorator-return] -- optional GPU dependency
def _draft_linear(x, weight, scale, bias, tokens, y, m, n, k, vocab, merge: tl.constexpr, bn: tl.constexpr, bk: tl.constexpr):  # noqa: ANN001, ANN202, PLR0913, PLR0917, E501  # fmt: skip
    cols = tl.program_id(0) * bn + tl.arange(0, bn)
    rows = tl.program_id(1) * 16 + tl.arange(0, 16)
    src = tl.where(rows < m, rows, 0)
    offsets = tl.arange(0, bk)
    acc = tl.zeros((16, bn), tl.float32)
    for chunk in range(k // bk):
        pos = chunk * bk + offsets
        a = tl.load(x + src[:, None] * k + pos[None, :])
        w = tl.load(weight + cols[:, None] * k + pos[None, :]).to(tl.bfloat16)
        acc = tl.dot(a, tl.trans(w), acc)
    value = acc * tl.load(scale + cols)[None, :]
    if merge:
        idx = tl.load(tokens + src).to(tl.int64)
        valid = (idx >= 0) & (idx < vocab)
        safe = tl.where(valid, idx, 0)
        token_bias = tl.load(bias + safe[:, None] * n + cols[None, :])
        z = value + token_bias.to(tl.float32)
        value = z * tl.sigmoid(z)
    tl.store(y + rows[:, None] * n + cols[None, :], value, mask=rows[:, None] < m)


def _pack(weight: Tensor) -> tuple[Tensor, Tensor]:
    """Compress only the auxiliary weights in bounded workspace."""
    fmt = torch.float8_e4m3fn
    packed = torch.empty(weight.shape, device=weight.device, dtype=fmt)
    scales = torch.empty(weight.shape[0], device=weight.device, dtype=torch.float32)
    step = max(1, _CHUNK // weight.shape[1])
    for start in range(0, weight.shape[0], step):
        block = slice(start, start + step)
        src = weight[block].float()
        gain = (src.abs().amax(dim=1) / torch.finfo(fmt).max).clamp_min_(
            torch.finfo(torch.float32).tiny
        )
        scales[block] = gain
        packed[block] = (src / gain[:, None]).clamp_(-torch.finfo(fmt).max, torch.finfo(fmt).max)
    return packed, scales


def _fold(embedding: Tensor, merge: Tensor) -> Tensor:
    """Compute the token contribution once, without retaining the original embedding."""
    table = embedding.new_empty((embedding.shape[0], merge.shape[0]))
    step = max(1, _CHUNK // table.shape[1])
    projection = merge[:, embedding.shape[1] :].t().contiguous()
    for start in range(0, len(table), step):
        rows = slice(start, start + step)
        table[rows] = torch.mm(embedding[rows], projection)
    return table


def _multiply(
    x: Tensor, packed: tuple[Tensor, Tensor], table: Tensor, tokens: Tensor, *, merge: bool = False
) -> Tensor:
    weight, scale = packed
    m, k = x.shape
    n = weight.shape[0]
    sms = torch.cuda.get_device_properties(x.device).multi_processor_count
    bn = 64 if n // 64 >= sms and n % 64 == 0 else _MIN_N
    out = x.new_empty((m, n))
    _draft_linear[(n // bn, triton.cdiv(m, 16))](
        x,
        weight,
        scale,
        table,
        tokens,
        out,
        m,
        n,
        k,
        table.shape[0],
        merge,
        bn,
        _BLOCK_K,
        num_warps=2,
        num_stages=4,
    )
    return out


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


_BF16_MATRIX_NAMES = {"embedding", "merge", "middle", "update", "out"}
_FP8_CAPABILITY = (8, 9)
_DRAFT_SLOTS = 2


def _read_weights(
    filename: str, expected: str, capacity: int
) -> tuple[dict[str, Tensor], dict[str, str]]:
    """Decode the exact bytes that passed the digest check, before any GPU allocation."""
    path = Path(filename)
    if not path.is_absolute() or path.suffix != ".safetensors" or not path.is_file():
        msg = "A calibrated draft requires a local absolute .safetensors path."
        raise ValueError(msg)
    with path.open("rb") as stream:
        size = path.stat().st_size
        if not 0 < size <= capacity:
            msg = "Draft checkpoint exceeds the available memory budget."
            raise ValueError(msg)
        payload = stream.read(size + 1)
    if len(payload) != size or hashlib.sha256(payload).hexdigest() != expected:
        msg = "Calibrated draft checkpoint SHA-256 mismatch."
        raise ValueError(msg)
    weights = import_module("safetensors.torch").load(payload)
    header = json.loads(payload[8 : 8 + int.from_bytes(payload[:8], "little")])
    if set(weights) != _BF16_MATRIX_NAMES | {"vocab"} or any(
        weights[key].ndim != _MATRIX_DIMS
        or not weights[key].numel()
        or weights[key].dtype != torch.bfloat16
        or not weights[key].is_contiguous()
        for key in _BF16_MATRIX_NAMES
    ):
        msg = "Expected five calibrated BF16 matrices and a vocabulary index."
        raise ValueError(msg)
    for name in _BF16_MATRIX_NAMES:
        low, high = torch.aminmax(weights[name])
        if not bool(torch.isfinite(low) & torch.isfinite(high)):
            msg = "Calibrated draft weights must be finite."
            raise ValueError(msg)
    return weights, header.get("__metadata__") or {}


def _validated_tap(
    runner: "GPUModelRunner", weights: dict[str, Tensor], metadata: dict[str, str], capacity: int
) -> torch.nn.Module:
    """Validate the decoder stack and every dimension used for unchecked loads."""
    config = runner.vllm_config.model_config
    cfg = config.hf_text_config
    depth = cfg.num_hidden_layers
    tap = int(metadata.get("tap", "0"))
    dim = cfg.hidden_size
    vocab = weights["embedding"].shape[0]
    width = weights["merge"].shape[0]
    ids = weights["vocab"]
    choices = ids.numel()
    batch = runner.max_num_reqs
    hidden = runner.max_num_tokens
    if (
        int(metadata.get("depth", "0")) != depth
        or not 0 < tap < depth
        or min(vocab, width, dim, choices, batch, hidden) < 1
        or vocab > config.get_vocab_size()
        or not _indices(ids, choices, torch.device("cpu"))
        or choices > min(vocab, _MAX_VECTOR)
        or not 0 <= int(ids.min()) <= int(ids.max()) < vocab
        or ids.unique().numel() != choices
        or weights["embedding"].shape != (vocab, dim)
        or weights["merge"].shape != (width, 2 * dim)
        or weights["middle"].shape != (width, dim)
        or weights["update"].shape != (dim, width)
        or weights["out"].shape != (choices, dim)
    ):
        msg = "Calibrated draft dimensions or token IDs do not match the target."
        raise ValueError(msg)
    if (
        dim % _BLOCK_K
        or width % _BLOCK_K
        or choices % _MIN_N
        or choices != triton.next_power_of_2(choices)
        or dim > _MAX_VECTOR
        or max(2 * dim, width, choices) * (batch + 16) >= _INT_LIMIT
        or max(2 * dim * width, dim * choices, vocab * width) >= _INT_LIMIT
        or triton.cdiv(batch, 16) >= _MAX_VECTOR
    ):
        msg = "Unsupported calibrated draft kernel dimensions."
        raise ValueError(msg)
    # Include the folded embedding, compressed projections, tap, staging and workspaces.
    peak = (
        sum(w.nbytes for w in weights.values())
        + 2 * vocab * width
        + 8 * dim * width
        + dim * choices
        + 4 * (2 * width + dim + choices)
        + 2 * hidden * dim
        + 4 * batch * (width + choices + 4 * dim)
        + 16 * _CHUNK
    )
    if peak > capacity:
        msg = "Insufficient workspace for the calibrated draft head."
        raise ValueError(msg)
    groups = [
        m
        for m in runner.get_model().modules()
        if isinstance(m, torch.nn.ModuleList) and len(m) == depth
    ]
    if len(groups) != 1 or sum(layer is groups[0][tap - 1] for layer in groups[0]) != 1:
        msg = "The requested draft tap needs an unambiguous, unshared decoder block."
        raise ValueError(msg)
    return groups[0][tap - 1]


def _capture_state(buffer: Tensor, result: object, tap_rows: Tensor) -> None:
    parts = result if isinstance(result, tuple) else (result,)
    if len(parts) not in (1, 2) or not isinstance(parts[0], Tensor):
        msg = "Unsupported decoder block output for calibrated draft."
        raise ValueError(msg)
    first = parts[0]
    if any(
        not isinstance(state, Tensor)
        or state.ndim != _MATRIX_DIMS
        or state.dtype != buffer.dtype
        or state.device != buffer.device
        or state.shape[0] > buffer.shape[0]
        or state.shape[1] != buffer.shape[1]
        or state.shape != first.shape
        for state in parts
    ):
        msg = "Unsupported calibrated draft residual layout."
        raise ValueError(msg)
    view = buffer[: first.shape[0]]
    if len(parts) == 1:
        view.copy_(first)
    else:
        torch.add(first, parts[1], out=view)
    # CUDA graph replay repeats the tensor writes, not the Python callback.
    tap_rows.fill_(first.shape[0])


class _DraftHead:
    """Use a frozen, local predictor only to propose tokens for the native verifier."""

    def __init__(self, runner: "GPUModelRunner", filename: str, digest: str) -> None:
        device = runner.device
        if (
            runner.speculative_config.num_speculative_tokens != _DRAFT_SLOTS
            or not torch.version.cuda
            or torch.cuda.get_device_capability(device) < _FP8_CAPABILITY
            or not hasattr(torch, "float8_e4m3fn")
        ):
            msg = "The FP8 draft head requires two suffix slots and CUDA compute capability 8.9+."
            raise ValueError(msg)
        free, total = torch.cuda.mem_get_info(device)
        cache = runner.cache_config
        limit = int(total * getattr(cache, "gpu_memory_utilization", 1.0))
        reserved = getattr(cache, "kv_cache_memory_bytes", None) or 0
        capacity = (min(free, limit - torch.cuda.memory_allocated(device)) - reserved) // 4
        weights, metadata = _read_weights(filename, digest, capacity)
        layer = _validated_tap(runner, weights, metadata, capacity)
        self.vocab, self.dim = weights["embedding"].shape
        self.ids = weights["vocab"].to(device)
        self.choices = self.ids.numel()
        merge = weights["merge"].to(device)
        self.lookup = _fold(weights["embedding"].to(device), merge)
        self.merge = _pack(merge[:, : self.dim])
        self.pair = _pack(torch.cat((merge[:, : self.dim], weights["middle"].to(device)), dim=1))
        self.update = _pack(weights["update"].to(device))
        self.out = _pack(weights["out"].to(device))

        state = self.lookup.new_zeros((runner.max_num_tokens, self.dim))
        self.middle = state
        tap_rows = torch.zeros(1, device=device, dtype=torch.int32)
        self.tap_rows = tap_rows

        def capture(_module: torch.nn.Module, _args: tuple[object, ...], result: object) -> None:
            _capture_state(state, result, tap_rows)

        self.hook = layer.register_forward_hook(capture)

    def fill(  # noqa: PLR0913, PLR0917
        self,
        suffix: "Lookahead",
        batch: "InputBatch",
        hidden: Tensor,
        last: Tensor,
        sampled: Tensor,
        rejected: Tensor,
        temperature: Tensor,
        drafts: Tensor,
        counts: Tensor,
        budget: int,
    ) -> None:
        size = batch.num_reqs
        device = drafts.device
        ids = batch.logits_indices
        scratch = suffix.scratch
        rows = batch.num_tokens
        if (
            not isinstance(hidden, Tensor)
            or hidden.ndim != _MATRIX_DIMS
            or hidden.device != device
            or hidden.dtype != self.middle.dtype
            or hidden.shape[1] != self.dim
            or hidden.stride(1) != 1
            or type(rows) is not int
            or not 0 < rows <= min(hidden.shape[0], self.middle.shape[0])
            or scratch.ndim != _MATRIX_DIMS
            or size > scratch.shape[0]
            or not 0 < suffix.n_blocks <= min(scratch.shape[1], _MAX_VECTOR)
            or scratch.stride(1) != 1
            or scratch.device != device
            or scratch.dtype != torch.int64
            or last.device != device
            or last.dtype not in (torch.int32, torch.int64)
            or last.numel() < suffix.max_num_reqs
            or not last.is_contiguous()
            or not _indices(ids, size + batch.num_draft_tokens, device)
        ):
            counts[-1].add_(1)
            self.tap_rows.zero_()
            return
        first = self.lookup.new_empty((size, self.dim * 2))
        tokens = sampled.new_empty((size,), dtype=torch.int64)
        block = triton.next_power_of_2(self.dim)
        _gather[(size,)](
            hidden,
            self.middle,
            self.tap_rows,
            hidden.stride(0),
            ids,
            batch.cu_num_logits,
            batch.idx_mapping,
            batch.expanded_idx_mapping,
            sampled,
            rejected,
            last,
            temperature,
            first,
            tokens,
            suffix.max_num_reqs,
            rows,
            ids.numel(),
            self.vocab,
            counts,
            scratch,
            scratch.stride(0),
            suffix.n_blocks,
            suffix.max_model_len + 1,
            triton.next_power_of_2(suffix.n_blocks),
            self.dim,
            block,
            num_warps=4,
        )
        if not budget:
            self.tap_rows.zero_()
            return
        following = self.lookup.new_zeros((size, self.dim))
        for stage in range(budget):
            inputs, weights = (first, self.pair) if stage == 0 else (following, self.merge)
            mixed = _multiply(inputs, weights, self.lookup, tokens, merge=True)
            state = _multiply(mixed, self.update, self.lookup, tokens)
            scores = _multiply(state, self.out, self.lookup, tokens)
            _choose[(size,)](
                scores,
                self.ids,
                tokens,
                drafts,
                counts,
                self.tap_rows,
                self.choices,
                stage,
                self.vocab,
                state,
                following,
                self.dim,
                block,
                num_warps=4,
            )


class Lookahead(SuffixSpeculator):
    """Augment request-local suffixes using discarded picks or a calibrated draft head."""

    def __init__(self, runner: "GPUModelRunner") -> None:
        """Bind to the worker's own request slots and target temperatures."""
        super().__init__(runner.vllm_config, runner.device, runner.req_states)
        self._temperature = runner.sampler.sampling_states.temperature
        self._counters = torch.zeros(_COUNTERS, device=runner.device, dtype=torch.int64)
        self.pending: tuple[InputBatch, Tensor] | None = None
        self.head: _DraftHead | None = None
        self.draft_sha256: str | None = None
        config = getattr(runner.vllm_config, "additional_config", None)
        if isinstance(config, dict) and (
            "hotkernel_draft_head" in config or "hotkernel_draft_sha256" in config
        ):
            filename = config.get("hotkernel_draft_head")
            digest = config.get("hotkernel_draft_sha256")
            if not isinstance(filename, str) or not isinstance(digest, str):
                msg = "A calibrated draft needs both a file and its SHA-256 digest."
                raise ValueError(msg)
            self.head = _DraftHead(runner, filename, digest)
            self.draft_sha256 = digest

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
        if self.head is not None:
            self.head.tap_rows.zero_()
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
        if kwargs.get("dummy_run") or kwargs.get("is_profile") or not input_batch.num_reqs:
            if self.head is not None:
                self.head.tap_rows.zero_()
            return drafts
        slots = self.num_speculative_steps
        budget = kwargs.get("num_speculative_tokens", slots)
        size = input_batch.num_reqs
        device = self._counters.device
        rows = size + input_batch.num_draft_tokens
        if args or not (
            type(budget) is int
            and 0 <= budget <= slots
            and 0 < size <= self.max_num_reqs
            and drafts.shape == (size, slots)
            and drafts.device == device
            and drafts.dtype == torch.int64
            and drafts.is_contiguous()
            and _indices(input_batch.cu_num_logits, size + 1, device)
            and _indices(input_batch.idx_mapping, size, device)
            and _indices(input_batch.expanded_idx_mapping, rows, device)
            and _indices(num_sampled, size, device)
            and _indices(num_rejected, size, device)
        ):
            self._counters[-1].add_(1)
            if self.head is not None:
                self.head.tap_rows.zero_()
            return drafts
        if self.head is not None:
            self.head.fill(
                self,
                input_batch,
                last_hidden_states,
                last_sampled,
                num_sampled,
                num_rejected,
                self._temperature.gpu,
                drafts,
                self._counters,
                budget,
            )
            return drafts
        if pending is None and input_batch.num_draft_tokens == 0:
            # vLLM bypasses the rejection sampler for ordinary generation and prefill.
            picks = input_batch.expanded_idx_mapping
            budget = 0
        elif pending is not None and pending[0] is input_batch and pending[1].numel() == rows:
            picks = pending[1]
        else:
            self._counters[-1].add_(1)
            return drafts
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
    if suffix.head is None:
        runner.rejection_sampler = _Capture(runner, suffix)
    runner.speculator = suffix
    return suffix
