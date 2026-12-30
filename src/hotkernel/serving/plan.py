"""A bounded local BF16 serving search. Only known engine arguments reach a worker."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hotkernel.profiling.opportunities import has_outlier
from hotkernel.profiling.patterns import kernel_category
from hotkernel.serving.prefix import overlaps

ENGINES = ("vllm", "sglang")
DECODE_EXPERIMENTS = ("decode", "full_vocab")
QUEUE_POLICIES = ("default", "tiered")
GPU_EXPERIMENTS = ("adaptive", *DECODE_EXPERIMENTS, "nvfp4", "draft")
EXPERIMENTS = ("tune", "control", "prefix", "kernels", "scheduler", "nsight", *GPU_EXPERIMENTS)
SGLANG_BACKENDS = (
    "auto",
    "flashinfer",
    "fa3",
    "fa4",
    "triton",
    "intel_xpu",
    "ascend",
    "aiter",
)
REPLAY_MODES = ("continuous", "fixed", "invariant")
DENSE_WORKER = "hotkernel_dense.DenseWorker"
PREFILL_WORKER = "hotkernel_dense.PrefillWorker"
HEAD_WORKER = "hotkernel_dense.HeadWorker"
DECODE_WORKER = "hotkernel_dense.DecodeWorker"
NVFP4_WORKER = "hotkernel_dense.NVFP4Worker"
HEAD_WORKERS = (HEAD_WORKER, DECODE_WORKER, NVFP4_WORKER)
PROJECTION_WORKERS = (DENSE_WORKER, PREFILL_WORKER, *HEAD_WORKERS)
MAX_CONCURRENCY = 64
MIN_REPEATS = 2
MAX_REPEATS = 10
MIN_CONTEXT = 32
TOKEN_MAX = 2**31 - 1
_SHORT_CHUNK = 512
_MAX_SIZES = 16
_MAX_GROUPS = 32
_MAX_LABEL = 64
_GAP_SHARE = 0.1


@dataclass(frozen=True)
class Workload:
    """Validated input snapshot shared by every candidate."""

    raw: bytes
    eos: int
    limits: dict[str, int]
    longest: int
    lengths: dict[str, int]
    overlap: tuple[int, ...]
    scopes: int
    groups: dict[str, list[str]]

    def context_stats(self) -> dict[str, float]:
        """Measure prompt lengths separately from the largest requested token budget."""
        lengths = list(self.lengths.values())
        return {
            "input_min": min(lengths),
            "input_p50": statistics.median(lengths),
            "input_p95": statistics.quantiles(lengths, n=20, method="inclusive")[-1]
            if len(lengths) > 1
            else lengths[0],
            "input_max": max(lengths),
            "max_requested": max(n + self.limits[k] for k, n in self.lengths.items()),
        }

    @property
    def digest(self) -> str:
        """Identify the exact prompt order and decoding contract."""
        return hashlib.sha256(self.raw).hexdigest()


def _token(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= TOKEN_MAX


def _rows(
    rows: object,
    context: int,
    seen: dict[str, int],
    prompts: set[tuple[int, ...]],
    *,
    distinct: bool = True,
) -> int:
    if not isinstance(rows, list) or not rows:
        msg = "Expected nonempty warm and queries arrays."
        raise ValueError(msg)
    longest = 0
    for row in rows:
        if not isinstance(row, dict):
            msg = "Expected an object for each request."
            raise TypeError(msg)
        rid, ids, limit = row.get("id"), row.get("prompt"), row.get("limit")
        if not isinstance(rid, str) or not rid.strip() or rid in seen:
            msg = "Use distinct nonempty string request IDs."
            raise ValueError(msg)
        if not isinstance(row.get("scope", ""), str):
            msg = "Use string scope labels for each cache isolation boundary."
            raise TypeError(msg)
        if (
            not isinstance(ids, list)
            or not ids
            or not all(map(_token, ids))
            or (distinct and tuple(ids) in prompts)
        ):
            msg = "Expected distinct nonempty lists of nonnegative token IDs."
            raise ValueError(msg)
        if not _token(limit) or not limit or len(ids) + limit > context:
            msg = "Use positive token limits and keep prompt + limit within max_model_len."
            raise ValueError(msg)
        longest = max(longest, len(ids))
        seen[rid] = limit
        if distinct:
            prompts.add(tuple(ids))
    return longest


def _categories(queries: list[dict[str, Any]]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for q in queries:
        label = q.get("category")
        if (
            not isinstance(label, str)
            or not label.strip()
            or not label.isprintable()
            or len(label) > _MAX_LABEL
        ):
            msg = "Each query needs a printable category of 1-64 characters for this breakdown."
            raise ValueError(msg)
        groups.setdefault(label, []).append(q["id"])
        if len(groups) > _MAX_GROUPS:
            msg = "Use at most 32 categories."
            raise ValueError(msg)
    return groups


def read_workload(  # noqa: PLR0913 -- independent input checks and explicit label opt-in
    file: str | bytes,
    context: int,
    concurrency: int,
    *,
    vocab_size: int | None = None,
    offline: bool = False,
    by_category: bool = False,
) -> Workload:
    """Allow trace duplicates and isolated cache scopes only for offline analysis."""
    raw = file if isinstance(file, bytes) else Path(file).expanduser().read_bytes()
    data = json.loads(raw)
    if not isinstance(data, dict) or not _token(data.get("eos")):
        msg = "The workload needs one nonnegative integer eos token ID."
        raise ValueError(msg)
    seen: dict[str, int] = {}
    prompts: set[tuple[int, ...]] = set()
    if not offline:
        _rows(data.get("warm"), context, seen, prompts)
    warm = tuple(seen)
    longest = _rows(data.get("queries"), context, seen, prompts, distinct=not offline)
    queries = data["queries"]
    scopes = {q.get("scope", "") for q in queries}
    if not offline and len(scopes | {q.get("scope", "") for q in data["warm"]}) > 1:
        msg = "Replay each isolated scope separately. Offline analysis accepts multiple scopes."
        raise ValueError(msg)
    if vocab_size is not None and (
        type(vocab_size) is not int
        or data["eos"] >= vocab_size
        or any(max(prompt) >= vocab_size for prompt in prompts)
    ):
        msg = "Prompt and EOS token IDs must fit the checkpoint vocabulary."
        raise ValueError(msg)
    for rid in warm:
        del seen[rid]
    if len(seen) < concurrency:
        msg = "Provide at least as many queries as concurrent requests."
        raise ValueError(msg)
    lengths = {q["id"]: len(q["prompt"]) for q in queries}
    groups = _categories(queries) if by_category else {}
    return Workload(
        raw, data["eos"], seen, longest, lengths, overlaps(queries), len(scopes), groups
    )


@dataclass(frozen=True)
class Trial:
    """One isolated engine configuration, independent of worker timing results."""

    engine: str
    name: str
    settings: dict[str, Any]

    def align_prefill(self, size: int) -> Trial:
        """Apply the scheduler's minimum only to SGLang prefill trials."""
        if self.engine != "sglang" or "chunked_prefill_size" not in self.settings:
            return self
        name = f"SGLang chunk {size}"
        if self.settings["disable_overlap_schedule"]:
            name += " serial"
        return Trial(self.engine, name, self.settings | {"chunked_prefill_size": size})


@dataclass(frozen=True)
class Search:
    """Policies shared across engine trials."""

    engines: tuple[str, ...]
    concurrency: int
    repeats: int
    context: int
    fraction: float
    min_speedup: float
    timeout: int
    kv_cache_mib: int | None = 1024
    experiment: str = "tune"
    replay: str = "continuous"
    seed: int = 42
    sglang_backend: str = "auto"
    sglang_memory_fraction: float | None = None
    require_faster_ttft: bool = False
    queue_policy: str = "default"
    draft_head: str | None = None

    def __post_init__(self) -> None:
        """Validate the common limits before starting any process."""
        if (
            not self.engines
            or not set(self.engines) <= set(ENGINES)
            or len(set(self.engines)) != len(self.engines)
        ):
            msg = "Choose vllm and/or sglang once each, baseline engine first."
            raise ValueError(msg)
        if any(
            type(x) is not int for x in (self.concurrency, self.repeats, self.timeout, self.context)
        ) or not (
            1 <= self.concurrency <= MAX_CONCURRENCY
            and MIN_REPEATS <= self.repeats <= MAX_REPEATS
            and self.timeout > 0
            and self.context >= MIN_CONTEXT
        ):
            msg = "Use concurrency 1-64, repeats 2-10, max_model_len >=32 and timeout >0."
            raise ValueError(msg)
        if self.sglang_memory_fraction is not None and not 0 < self.sglang_memory_fraction < 1:
            msg = "Use sglang_memory_fraction in (0, 1) or omit it to share memory_fraction."
            raise ValueError(msg)
        if self.sglang_backend not in SGLANG_BACKENDS:
            msg = "Use auto or a supported SGLang attention backend."
            raise ValueError(msg)
        self._validate_experiment()
        self._validate_draft()
        if self.kv_cache_mib is not None and (
            type(self.kv_cache_mib) is not int or self.kv_cache_mib <= 0
        ):
            msg = "Use a positive kv_cache_mib or null for automatic sizing."
            raise ValueError(msg)
        if (
            not 0 < self.fraction < 1
            or not math.isfinite(self.min_speedup)
            or self.min_speedup <= 1
        ):
            msg = "Use memory_fraction in (0, 1) and a finite min_speedup >1."
            raise ValueError(msg)

    def _validate_experiment(self) -> None:
        if not isinstance(self.require_faster_ttft, bool):
            msg = "Use a boolean for require_faster_ttft."
            raise TypeError(msg)
        if self.queue_policy not in QUEUE_POLICIES:
            msg = "Choose default or tiered for queue_policy."
            raise ValueError(msg)
        if self.queue_policy == "tiered" and self.experiment not in (*DECODE_EXPERIMENTS, "draft"):
            msg = "Use queue_policy='tiered' with decode or full_vocab or draft."
            raise ValueError(msg)
        if self.experiment not in EXPERIMENTS:
            msg = f"Choose one of {', '.join(EXPERIMENTS)} for experiment."
            raise ValueError(msg)
        if self.replay not in REPLAY_MODES or not _token(self.seed):
            msg = "Choose continuous, fixed or invariant replay and a nonnegative 31-bit seed."
            raise ValueError(msg)
        if self.experiment in GPU_EXPERIMENTS and (
            self.engines != ("vllm",) or self.replay != "invariant"
        ):
            msg = (
                f"The {self.experiment} experiment requires engines=['vllm'] and invariant replay."
            )
            raise ValueError(msg)
        if self.experiment == "kernels" and (
            self.engines[0] != "vllm" or self.replay != "invariant"
        ):
            msg = "The kernels experiment requires vLLM first and invariant replay."
            raise ValueError(msg)

    def _validate_draft(self) -> None:
        if self.draft_head is None:
            return
        if self.experiment != "draft":
            msg = "Use draft_head only with experiment='draft'."
            raise ValueError(msg)
        path = Path(self.draft_head).expanduser().resolve(strict=True)
        if path.suffix != ".safetensors" or not path.is_file() or path.stat().st_size == 0:
            msg = "Expected a nonempty local .safetensors draft head."
            raise ValueError(msg)

    def draft_settings(self) -> dict[str, str]:
        """Pin the same local checkpoint for both trials and the independent restart."""
        if self.draft_head is None:
            return {}
        path = Path(self.draft_head).expanduser().resolve(strict=True)
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        return {"hotkernel_draft_head": str(path), "hotkernel_draft_sha256": digest}

    @property
    def sizes(self) -> list[int]:
        """Include the exact concurrency even at a non-power-of-two cap."""
        return sorted({self.concurrency, *(1 << k for k in range(self.concurrency.bit_length()))})

    @property
    def dense_sizes(self) -> list[int]:
        """Capture small decode batch sizes without rounding up to powers of two."""
        return sorted(set(self.sizes) | set(range(1, min(_MAX_SIZES, self.concurrency) + 1)))

    def trials(self, workload: Workload) -> list[Trial]:
        """Test a tuned control followed by alternatives for the observed prompt lengths."""
        dense = self.dense_sizes
        chunk = _SHORT_CHUNK if workload.longest <= _SHORT_CHUNK else 1024
        plans = {"vllm": self._vllm, "sglang": self._sglang}
        trials = []
        for name in self.engines:
            control, *tuning = plans[name](dense, chunk)
            if self.experiment == "nsight" and name == "vllm":
                control = Trial(
                    name, control.name, control.settings | {"enable_chunked_prefill": True}
                )
            if self.experiment == "scheduler":
                trials.extend(_scheduler_trials(control, chunk, workload))
                continue
            trials.append(control)
            if self.experiment == "tune":
                trials.extend(tuning)
            if (
                name == "vllm"
                and self.replay == "invariant"
                and self.experiment in ("kernels", "tune")
            ):
                trials.extend(projection_trials(control, workload))
            elif self.experiment == "prefix" and any(workload.overlap):
                settings = control.settings | (
                    {"enable_prefix_caching": True}
                    if name == "vllm"
                    else {"disable_radix_cache": False}
                )
                label = "vLLM prefix" if name == "vllm" else "SGLang prefix"
                trials.append(Trial(name, label, settings))
        return trials

    def guided_trials(
        self, control: Trial, workload: Workload, profile: dict[str, Any]
    ) -> list[Trial]:
        """Probe one change per configuration, using this engine's own warmed trace."""
        settings = control.settings
        candidates = []
        if control.engine == "vllm":
            config = settings["compilation_config"]
            if not profile["fused_qk_calls"] and any(
                s["kind"] == "norm_rope" for s in profile["fusion_candidates"]
            ):
                fusion = config | {"pass_config": {"enable_qk_norm_rope_fusion": True}}
                candidates.append(
                    Trial("vllm", "vLLM QK + RoPE", settings | {"compilation_config": fusion})
                )
            top = profile["kernels"][0]
            if (
                self.replay == "invariant"
                and kernel_category(top["name"]) == "matmul"
                and not has_outlier(top)
            ):
                candidates.append(
                    Trial("vllm", "vLLM dense CUDA", settings | {"worker_cls": DENSE_WORKER})
                )
        gaps = profile["idle_us"] >= _GAP_SHARE * profile["duration_us"]
        if (
            gaps or profile["short_calls"] * 2 >= profile["launches"]
        ) and self.dense_sizes != self.sizes:
            graphs = (
                {
                    "compilation_config": settings["compilation_config"]
                    | {"decode_cudagraph_capture_request_sizes": self.dense_sizes}
                }
                if control.engine == "vllm"
                else {"cuda_graph_bs_decode": self.dense_sizes}
            )
            label = "vLLM" if control.engine == "vllm" else "SGLang"
            candidates.append(Trial(control.engine, f"{label} decode graphs", settings | graphs))
        chunk = _SHORT_CHUNK if workload.longest <= _SHORT_CHUNK else 1024
        candidates.extend(_scheduler_trials(control, chunk, workload)[1:])
        return candidates

    def _vllm(self, dense: list[int], chunk: int) -> list[Trial]:
        control: dict[str, Any] = {
            "max_model_len": self.context,
            "max_num_seqs": self.concurrency,
            "max_num_batched_tokens": 4096,
            "enable_prefix_caching": False,
            "tensor_parallel_size": 1,
            "gpu_memory_utilization": self.fraction,
            "compilation_config": {
                "decode_cudagraph_capture_request_sizes": self.sizes,
                "prefill_cudagraph_capture_token_sizes": [1 << k for k in range(12)],
            },
        }
        if self.kv_cache_mib is not None:
            control["kv_cache_memory_bytes"] = self.kv_cache_mib * 1024**2
        shapes = [
            size
            for size in (1, 2, 4, 8, 16, 32, 64, 96, 128, 192, 256, 384, 512, 768, 1024)
            if size <= chunk
        ]
        graphs = {
            "decode_cudagraph_capture_request_sizes": dense,
            "prefill_cudagraph_capture_token_sizes": shapes,
        }
        tuned = control | {
            "max_num_batched_tokens": chunk,
            "enable_chunked_prefill": True,
            "compilation_config": graphs,
        }
        fusion = {
            "compile_sizes": [self.concurrency],
            "pass_config": {"enable_qk_norm_rope_fusion": True},
        }
        return [
            Trial("vllm", "vLLM tuned", control),
            Trial("vllm", f"vLLM chunk {chunk}", tuned),
            Trial("vllm", f"vLLM fused {chunk}", tuned | {"compilation_config": graphs | fusion}),
            Trial(
                "vllm",
                "vLLM fused 4096",
                control | {"compilation_config": control["compilation_config"] | fusion},
            ),
        ]

    def _sglang(self, dense: list[int], chunk: int) -> list[Trial]:
        control: dict[str, Any] = {
            "disable_radix_cache": True,
            "context_length": self.context,
            "max_running_requests": self.concurrency + max(8, self.concurrency // 2),
            "max_total_tokens": max(self.context, 40960),
            "mem_fraction_static": self.sglang_memory_fraction or self.fraction,
            "disable_overlap_schedule": False,
            "cuda_graph_bs_decode": self.sizes,
        }
        if self.sglang_backend != "auto":
            control["attention_backend"] = self.sglang_backend
        if self.replay == "invariant":
            control["enable_deterministic_inference"] = True
        tuned = control | {"chunked_prefill_size": chunk, "cuda_graph_bs_decode": dense}
        return [
            Trial("sglang", "SGLang tuned", control),
            Trial("sglang", f"SGLang chunk {chunk}", tuned),
            Trial("sglang", "SGLang serial schedule", tuned | {"disable_overlap_schedule": True}),
        ]


def _scheduler_trials(control: Trial, chunk: int, workload: Workload) -> list[Trial]:
    """Hold graph capture, fusion, memory and weights fixed across token budgets."""
    if control.engine == "sglang":
        settings = control.settings | {"chunked_prefill_size": chunk}
        return [control, Trial("sglang", f"SGLang chunk {chunk}", settings)]
    settings = control.settings | {"enable_chunked_prefill": True}
    initial = settings["max_num_batched_tokens"]
    budgets = [initial, chunk]
    if workload.longest * settings["max_num_seqs"] > initial:
        budgets.append(2 * initial)
    return [
        Trial("vllm", f"vLLM budget {n}", settings | {"max_num_batched_tokens": n}) for n in budgets
    ]


def projection_trials(control: Trial, workload: Workload) -> list[Trial]:
    """Compare the two changes independently, then measure their interaction."""
    settings = control.settings
    clients = settings["max_num_seqs"]
    wave = int(statistics.median(workload.lengths.values()) * clients)
    budget = min(settings["max_num_batched_tokens"], max(_SHORT_CHUNK, wave))
    chunk = 1 << (budget.bit_length() - 1)
    step = chunk // _MAX_SIZES
    sizes = sorted({*(1 << k for k in range(step.bit_length())), *range(step, chunk + 1, step)})
    scheduled = settings | {
        "enable_chunked_prefill": True,
        "max_num_batched_tokens": chunk,
        "compilation_config": settings["compilation_config"]
        | {"prefill_cudagraph_capture_token_sizes": sizes},
    }
    kernel = {"worker_cls": DENSE_WORKER}
    return [
        Trial("vllm", "vLLM dense CUDA", settings | kernel),
        Trial("vllm", f"vLLM adaptive {chunk}", scheduled),
        Trial("vllm", f"vLLM dense CUDA {chunk}", scheduled | kernel),
    ]
