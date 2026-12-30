"""Build a bounded, hardware-qualified replay plan from a measured vLLM control."""

from __future__ import annotations

import math
from typing import Any

from hotkernel.serving.acceptance import acceptance
from hotkernel.serving.measurement import best_confirmed, phase_metrics, valid_projections
from hotkernel.serving.plan import (
    DECODE_WORKER,
    DENSE_WORKER,
    HEAD_WORKER,
    HEAD_WORKERS,
    NVFP4_WORKER,
    PREFILL_WORKER,
    PROJECTION_WORKERS,
    Search,
    Trial,
    Workload,
    projection_trials,
)

Record = dict[str, Any]
_SHORTLIST = 32
_DIGEST_LENGTH = 64
_MIN_SM = 80
_FP8_SM = 89
_NVFP4_SMS = (120, 121)
_SHARED = 96 * 1024
_SHORT_ROWS = 16
_MAX_DRAFT_ROWS = 64
_SUFFIX_DEPTHS = (1, 2)
_QUEUE_TIE_RATIO = 1.01
_DECODE_SHARE = 0.5
_PACKING = "hotkernel_pack_bf16"
_LOOKAHEAD = "hotkernel_lookahead"
_ATTENTION = "hotkernel_group_attention"
_PREFETCH = "hotkernel_prefetch"
_QUEUE_POLICY = "hotkernel_queue_policy"
_PACKED_TILE_BYTES = 16 * 100  # At least 16 output columns, each with 64 BF16 weights.
_SHARED_TILE_BYTES = {"packed_pair_tiles": 64 * 98, "packed_quad_tiles": 64 * 97}


def _device(runtime: Record) -> Record:
    device = runtime.get("device")
    if (
        not isinstance(device, dict)
        or type(device.get("cuda")) is not bool
        or not all(
            type(device.get(key)) is int and device[key] > 0
            for key in ("sm", "sms", "l2_bytes", "shared_bytes")
        )
    ):
        msg = "Missing device capabilities from the serving worker."
        raise ValueError(msg)
    return device


def _dense(device: Record) -> bool:
    return bool(device["cuda"] and device["sm"] >= _MIN_SM and device["shared_bytes"] >= _SHARED)


def _priority(metrics: Record) -> str:
    return "decode" if 1 - metrics["first_share"] >= _DECODE_SHARE else "prefill"


def _valid_packed_footprint(stats: Record) -> bool:
    remaining = stats["packed_bytes"]
    shared = 0
    for key, tile_bytes in _SHARED_TILE_BYTES.items():
        count = stats.get(key, 0)
        if type(count) is not int or count < 0:
            return False
        shared += count
        remaining -= count * tile_bytes
    return bool(
        remaining >= 0
        and remaining % _PACKED_TILE_BYTES == 0
        and shared + remaining // _PACKED_TILE_BYTES >= stats["packed_layers"]
        and stats["packed_bytes"]
        >= (stats["packed_layers"] + stats["packed_shapes"] - 1) * _PACKED_TILE_BYTES
    )


def _check_extensions(settings: Record, stats: Record) -> None:
    extra = settings.get("additional_config", {})
    active = extra.get("hotkernel_fuse_swiglu", False)
    layers = stats.get("fused_swiglu_layers")
    shapes = stats.get("fused_swiglu_shapes")
    if (active is not False or layers is not None or shapes is not None) and not (
        active is True
        and extra.get(_PACKING) is True
        and type(layers) is int
        and type(shapes) is int
        and 0 < shapes <= layers <= stats.get("packed_layers", 0)
        and shapes <= stats.get("packed_shapes", 0)
    ):
        msg = "Missing or inconsistent fused SwiGLU execution evidence."
        raise ValueError(msg)
    _check_memory(extra, stats)
    path = extra.get("hotkernel_draft_head")
    digest = extra.get("hotkernel_draft_sha256")
    if (path is not None or digest is not None or "draft_sha256" in stats) and not (
        isinstance(path, str)
        and path.endswith(".safetensors")
        and isinstance(digest, str)
        and len(digest) == _DIGEST_LENGTH
        and all(c in "0123456789abcdef" for c in digest)
        and digest == stats.get("draft_sha256")
        and extra.get(_LOOKAHEAD) is True
        and extra.get(_PACKING) is True
        and settings.get("speculative_config") == _suffix(2)
    ):
        msg = "Missing or inconsistent calibrated draft head evidence."
        raise ValueError(msg)


def _check_memory(extra: Record, stats: Record) -> None:
    """Require proof that the grouped kernel and the weight reader ran when requested."""
    for flag, keys in (
        (_ATTENTION, ("grouped_attention_layers", "grouped_attention_launches")),
        (_PREFETCH, ("prefetch_passes",)),
    ):
        counts = [stats.get(key) for key in keys]
        if extra.get(flag, False) is False and counts == [None] * len(keys):
            continue
        if (
            extra.get(flag) is not True
            or extra.get(_PACKING) is not True
            or not all(type(count) is int and count > 0 for count in counts)
        ):
            msg = f"Missing or inconsistent {flag} execution evidence."
            raise ValueError(msg)
    layers = stats.get("grouped_attention_layers")
    if layers is not None and layers != stats.get("groupable_attention_layers"):
        msg = "Only some of the groupable attention layers were replaced."
        raise ValueError(msg)


def _check_packing(settings: Record, stats: Record) -> None:
    _check_extensions(settings, stats)
    enabled = settings.get("additional_config", {}).get(_PACKING, False)
    fields = ("packed_layers", "packed_shapes", "packed_bytes")
    if enabled is False and not any(k in stats for k in (*fields, *_SHARED_TILE_BYTES)):
        return
    if (
        enabled is not True
        or not all(type(stats.get(k)) is int for k in fields)
        or not 0 < stats["packed_shapes"] <= stats["launched_shapes"]
        or not stats["packed_shapes"] <= stats["packed_layers"] <= stats["eligible_layers"]
        or not _valid_packed_footprint(stats)
    ):
        msg = "Missing or inconsistent packed BF16 execution evidence."
        raise ValueError(msg)


def packing_evidence(runtime: Record) -> Record | None:
    """Return the buffer footprint and observed layouts for a verified worker."""
    stats = runtime.get("projections", {})
    if "packed_layers" not in stats:
        return None
    return {
        "layers": stats["packed_layers"],
        "shapes": stats["packed_shapes"],
        "extra_bytes": stats["packed_bytes"],
        **{
            k: stats[k]
            for k in (
                "fused_swiglu_layers",
                "fused_swiglu_shapes",
                "grouped_attention_layers",
                "draft_sha256",
            )
            if k in stats
        },
        **({"weight_prefetch": True} if "prefetch_passes" in stats else {}),
    }


def check_projection(settings: Record, runtime: Record) -> None:
    """Require execution evidence, not just a requested worker class."""
    worker = settings.get("worker_cls")
    if worker is None and "projections" not in runtime:
        _check_packing(settings, {})
        return
    if worker not in PROJECTION_WORKERS:
        msg = "Unrecognized CUDA projection worker."
        raise ValueError(msg)
    stats = runtime.get("projections", {})
    if (
        not valid_projections(stats, prefill=worker == PREFILL_WORKER)
        or (worker != NVFP4_WORKER and "nvfp4_shapes" in stats)
        or (worker != PREFILL_WORKER and "prefill_shapes" in stats)
        or (worker not in HEAD_WORKERS and ("head_shapes" in stats or "shortlist" in stats))
    ):
        msg = "Missing or invalid CUDA projection counts."
        raise ValueError(msg)
    _check_packing(settings, stats)
    if worker == NVFP4_WORKER and (
        type(stats.get("nvfp4_shapes")) is not int or stats["nvfp4_shapes"] != 1
    ):
        msg = "No active NVFP4 shortlist for the output head."
        raise ValueError(msg)
    if worker in HEAD_WORKERS and (
        type(stats.get("head_shapes")) is not int
        or stats["head_shapes"] != 1
        or type(stats.get("shortlist")) is not int
        or stats["shortlist"] != _SHORTLIST
    ):
        label = "NVFP4" if worker == NVFP4_WORKER else "FP8"
        msg = f"No active {label} shortlist for the output head."
        raise ValueError(msg)


def adaptive_trials(control: Trial, workload: Workload, baseline: Record) -> list[Trial]:
    """Isolate the scheduler, matrix kernels, compiler pass and output approximation."""
    runtime = baseline["runtime"]
    device = _device(runtime)
    if baseline["quality"]["repeatable"] != len(workload.limits):
        return []
    _, schedule, combined = projection_trials(control, workload)
    dense = _dense(device)
    anchor = combined if dense else schedule
    variants = [schedule]
    if dense:
        variants.append(combined)
    config = anchor.settings["compilation_config"]
    # When the engine does not expose its default, measure both explicit states.
    default = runtime.get("qk_rope_fusion")
    for enabled in (False, True):
        if default is enabled:
            continue
        flags = {"enable_qk_norm_rope_fusion": enabled}
        setting = anchor.settings | {"compilation_config": config | {"pass_config": flags}}
        state = "on" if enabled else "off"
        variants.append(Trial("vllm", f"vLLM QK + RoPE {state}", setting))
    if not dense:
        return variants
    probes = []
    if workload.longest > _SHORT_ROWS:
        probes.append(
            Trial("vllm", "Grouped prefill", anchor.settings | {"worker_cls": PREFILL_WORKER})
        )
    if device["sm"] >= _FP8_SM and baseline["metrics"]["intervals"]:
        probes.append(
            Trial("vllm", "FP8 head + BF16 rescore", anchor.settings | {"worker_cls": HEAD_WORKER})
        )
    if _priority(baseline["metrics"]) == "decode":
        probes.reverse()
    return [*variants, *probes]


def _prompt_settings(control: Trial, workload: Workload) -> Record:
    _, schedule, _ = projection_trials(control, workload)
    settings = schedule.settings
    cap = control.settings["max_num_batched_tokens"]
    # Leave a slot for each active decode while admitting most prompts in one step.
    width = workload.context_stats()["input_p95"] + settings["max_num_seqs"]
    budget = min(cap, max(512, math.ceil(width / 256) * 256))
    sizes = settings["compilation_config"]["prefill_cudagraph_capture_token_sizes"]
    graphs = {
        "prefill_cudagraph_capture_token_sizes": sorted({n for n in sizes if n < budget} | {budget})
    }
    return settings | {
        "max_num_batched_tokens": budget,
        "compilation_config": settings["compilation_config"] | graphs,
    }


def _bf16_decode(settings: Record) -> Trial:
    name = "Priority + full BF16 head" if "scheduling_policy" in settings else "Full BF16 head"
    return Trial("vllm", name, settings | {"worker_cls": DENSE_WORKER})


def _suffix(tokens: int) -> Record:
    return {
        "method": "suffix",
        "num_speculative_tokens": tokens,
        "suffix_decoding_max_cached_requests": 0,
        "suffix_decoding_corpus_tokens": 0,
    }


def draft_trials(
    control: Trial, workload: Workload, baseline: Record, *, search: Search
) -> list[Trial]:
    """Hold the proposal policy fixed to isolate the cost of fused gate and activation."""
    device = _device(baseline["runtime"])
    if (
        not _dense(device)
        or device["sm"] < _FP8_SM
        or not baseline["metrics"]["intervals"]
        or baseline["quality"]["repeatable"] != len(workload.limits)
        or not _suffix_fits(control.settings, 2)
    ):
        return []
    settings = _resize(_prompt_settings(control, workload), "decode")
    head = search.draft_settings()
    extra = {_PACKING: True, _LOOKAHEAD: True, **head}
    if search.queue_policy == "tiered":
        extra[_QUEUE_POLICY] = "tiered"
    settings.update(
        scheduling_policy="priority",
        worker_cls=NVFP4_WORKER if device["sm"] in _NVFP4_SMS else DECODE_WORKER,
        speculative_config=_suffix(2),
        additional_config=extra,
    )
    name = "Calibrated draft" if head else "Packed lookahead"
    fused = settings | {"additional_config": extra | {"hotkernel_fuse_swiglu": True}}
    return [Trial("vllm", name, settings), Trial("vllm", f"{name} + SwiGLU", fused)]


def decode_trials(
    control: Trial, workload: Workload, baseline: Record, *, full_vocab: bool = False
) -> list[Trial]:
    """Test request-local drafts and queue priority without changing the arrival stream."""
    device = _device(baseline["runtime"])
    if baseline["quality"]["repeatable"] != len(workload.limits):
        return []
    common = _prompt_settings(control, workload)
    priority = common | {"scheduling_policy": "priority"}
    trials = [Trial("vllm", "Short prompts first", priority)]
    generation = device["cuda"] and baseline["metrics"]["intervals"] > 0
    dense = generation and _dense(device)
    if dense and full_vocab:
        trials.extend((_bf16_decode(common), _bf16_decode(priority)))
    elif dense and device["sm"] >= _FP8_SM:
        native = {"worker_cls": DECODE_WORKER}
        trials.extend(
            [
                Trial("vllm", "Native prefill", common | native),
                Trial("vllm", "Priority + native prefill", priority | native),
                Trial("vllm", "Priority + dense CUDA", priority | {"worker_cls": HEAD_WORKER}),
            ]
        )
    elif dense:
        trials.append(_bf16_decode(priority))
    if generation:
        proposals = (
            {
                "method": "ngram_gpu",
                "num_speculative_tokens": 3,
                "prompt_lookup_min": 2,
                "prompt_lookup_max": 5,
            },
            _suffix(4),
        )
        trials.extend(
            Trial("vllm", f"Draft · {spec['method']}", priority | {"speculative_config": spec})
            for spec in proposals
        )
    return trials


def fallback_decode(trials: list[Record]) -> Trial | None:
    """Try full scoring if no shortlisted worker completed with exact outputs."""
    fallback = None
    for row in trials:
        worker = row["settings"].get("worker_cls")
        if worker == DENSE_WORKER:
            return None
        if worker not in HEAD_WORKERS:
            continue
        if row["status"] != "failed" and row["quality"]["matches"] == row["quality"]["total"]:
            return None
        if worker == HEAD_WORKER:
            fallback = _bf16_decode(row["settings"])
    return fallback


def _resize(settings: Record, phase: str) -> Record:
    current = settings["max_num_batched_tokens"]
    # Shorter chunks leave more opportunities to schedule a decode step.
    budget = current // 2 if phase == "decode" else current * 2
    config = settings["compilation_config"]
    sizes = [s for s in config["prefill_cudagraph_capture_token_sizes"] if s <= budget]
    if budget > current:
        sizes.append(budget)
    return settings | {
        "max_num_batched_tokens": budget,
        "compilation_config": config | {"prefill_cudagraph_capture_token_sizes": sizes},
    }


def _faster_queue(leader: Record, peer: Record, margin: float) -> bool:
    """Compare only the scheduler, on both the pooled sample and every paired pass."""
    if peer["status"] != "confirmed" or peer["engine"] != leader["engine"]:
        return False
    before, after = leader["settings"], peer["settings"]
    if before.get("scheduling_policy") == after.get("scheduling_policy"):
        return False
    if before | {"scheduling_policy": None} != after | {"scheduling_policy": None}:
        return False
    runs, other = leader["rounds"], peer["rounds"]
    if not runs or len(runs) != len(other):
        return False
    return all(
        b["ttft_p95_ms"] < a["ttft_p95_ms"]
        and b["requests_per_second"] * margin >= a["requests_per_second"]
        and b.get("goodput_rps", 0) >= a.get("goodput_rps", 0)
        for a, b in zip([leader["metrics"], *runs], [peer["metrics"], *other], strict=True)
    )


def refine_budget(trials: list[Record], *, ttft_margin: float | None = None) -> Trial | None:
    """Break near-ties for this probe only. Final ranking still uses measured throughput."""
    best = best_confirmed(trials)
    if best is None:
        return None
    if ttft_margin is not None:
        margin = min(ttft_margin, _QUEUE_TIE_RATIO)
        for peer in trials:
            if _faster_queue(best, peer, margin):
                best = peer
                break
    candidate = _resize(best["settings"], _priority(best["metrics"]))
    budget = candidate["max_num_batched_tokens"]
    if any(t["settings"] == candidate for t in trials):
        return None
    return Trial("vllm", f"{best['name']} · budget {budget}", candidate)


def _nvfp4(settings: Record) -> Trial:
    return Trial("vllm", "NVFP4 ranking", settings | {"worker_cls": NVFP4_WORKER})


def nvfp4_trials(control: Trial, workload: Workload, baseline: Record) -> list[Trial]:
    """Compare ranking precision with identical prompt and decode settings."""
    device = _device(baseline["runtime"])
    if (
        not _dense(device)
        or device["sm"] not in _NVFP4_SMS
        or not baseline["metrics"]["intervals"]
        or baseline["quality"]["repeatable"] != len(workload.limits)
    ):
        return []
    settings = _resize(_prompt_settings(control, workload), "decode")
    settings.update(scheduling_policy="priority", worker_cls=DECODE_WORKER)
    return [Trial("vllm", "FP8 ranking", settings), _nvfp4(settings)]


def refine_ranking(trials: list[Record]) -> Trial | None:
    """Change only the output head of a passing decode configuration."""
    best = best_confirmed(trials)
    if (
        best is None
        or best["settings"].get("worker_cls") != DECODE_WORKER
        or _device(best["runtime"])["sm"] not in _NVFP4_SMS
    ):
        return None
    return _nvfp4(best["settings"])


def refine_packing(trials: list[Record]) -> Trial | None:
    """Retest the best passing projection even if the scheduler alone ranked higher."""
    compatible = [
        row
        for row in trials
        if row["settings"].get("worker_cls") in PROJECTION_WORKERS
        and "additional_config" not in row["settings"]
        and row.get("metrics", {}).get("intervals", 0) > 0
    ]
    best = best_confirmed(compatible)
    if best is None:
        return None
    settings = best["settings"] | {"additional_config": {_PACKING: True}}
    if any(t["settings"] == settings for t in trials):
        return None
    return Trial("vllm", f"{best['name']} · packed BF16", settings)


def _exact_suffix(row: Record) -> bool:
    """Allow a slow standalone probe to establish support and exactness."""
    settings = row["settings"]
    if (
        row["status"] == "failed"
        or "worker_cls" in settings
        or settings.get("enable_prefix_caching") is not False
        or settings.get("speculative_config") != _suffix(4)
        or row["runtime"].get("speculative_config") != _suffix(4)
        or row["runtime"].get("cache_enabled") is not False
    ):
        return False
    quality = row["quality"]
    return bool(
        quality["matches"] == quality["total"] and quality["repeatable"] == quality["prompts"]
    )


def _packed_decoder(settings: Record, runtime: Record) -> bool:
    return (
        settings.get("worker_cls") in (DENSE_WORKER, DECODE_WORKER, NVFP4_WORKER)
        and settings.get("additional_config", {}).get(_PACKING) is True
        and settings.get("enable_prefix_caching") is False
        and runtime.get("cache_enabled") is False
        and packing_evidence(runtime) is not None
    )


def _suffix_fits(settings: Record, tokens: int) -> bool:
    # Each active sequence verifies the current token plus all proposed tokens in one step.
    concurrency = settings.get("max_num_seqs")
    if type(concurrency) is not int or concurrency < 1:
        return False
    rows = concurrency * (1 + tokens)
    return bool(rows <= min(_MAX_DRAFT_ROWS, settings["max_num_batched_tokens"]))


def refine_suffix(trials: list[Record], concurrency: int) -> list[Trial]:
    """Keep the leading packed worker fixed while comparing short, request-local drafts."""
    best = best_confirmed(trials)
    if best is None:
        return []
    settings = best["settings"]
    if (
        not _packed_decoder(settings, best["runtime"])
        or "speculative_config" in settings
        or settings.get("max_num_seqs") != concurrency
        or not any(_exact_suffix(row) for row in trials)
    ):
        return []
    probes = []
    for tokens in _SUFFIX_DEPTHS:
        if best["metrics"]["output_p50"] <= tokens or not _suffix_fits(settings, tokens):
            continue
        candidate = settings | {"speculative_config": _suffix(tokens)}
        if not any(t["settings"] == candidate for t in trials):
            probes.append(Trial("vllm", f"{best['name']} · suffix {tokens}", candidate))
    return probes


def refine_lookahead(trials: list[Record]) -> Trial | None:
    """Keep a passing suffix decoder fixed and fill only its unused proposal slots."""
    best = best_confirmed(trials)
    if best is None:
        return None
    settings = best["settings"]
    spec = settings.get("speculative_config", {})
    if spec.get("method") != "suffix" or settings.get("additional_config") != {_PACKING: True}:
        return None
    runtime = best["runtime"]
    if not _packed_decoder(settings, runtime) or not _supports_lookahead(runtime):
        return None
    candidate = settings | {"additional_config": {_PACKING: True, _LOOKAHEAD: True}}
    if any(t["settings"] == candidate for t in trials):
        return None
    return Trial("vllm", f"{best['name']} · lookahead", candidate)


def _extend_packed(trials: list[Record], flag: str, support: str, label: str) -> Trial | None:
    """Add one flag to the leading packed decoder when its worker reported support for it."""
    best = best_confirmed(trials)
    if best is None or not best["runtime"].get("projections", {}).get(support):
        return None
    extra = best["settings"].get("additional_config", {})
    candidate = best["settings"] | {"additional_config": extra | {flag: True}}
    if extra.get(_PACKING) is not True or any(t["settings"] == candidate for t in trials):
        return None
    return Trial("vllm", f"{best['name']} · {label}", candidate)


def refine_attention(trials: list[Record]) -> Trial | None:
    """Read each KV page once per step when the leading decoder verifies drafts."""
    return _extend_packed(trials, _ATTENTION, "groupable_attention_layers", "grouped attention")


def refine_prefetch(trials: list[Record]) -> Trial | None:
    """Load the leading decoder's packed weights ahead of use when they exceed the L2 cache."""
    return _extend_packed(trials, _PREFETCH, "prefetch_supported", "weight prefetch")


def tiered_queue(trials: list[Record]) -> Trial | None:
    """Change only the queue on the leading decoder or a stable control."""
    quality = trials[0]["quality"]
    if quality["repeatable"] != quality["prompts"]:
        return None
    anchor = best_confirmed(trials) or trials[0]
    settings = anchor["settings"]
    extra = settings.get("additional_config", {}) | {_QUEUE_POLICY: "tiered"}
    candidate = settings | {"scheduling_policy": "priority", "additional_config": extra}
    return Trial("vllm", "Tiered queue", candidate)


def _supports_lookahead(runtime: Record) -> bool:
    flag = runtime.get("projections", {}).get("lookahead_supported")
    return type(flag) is int and flag == 1


def _check_packed_draft(settings: Record, runtime: Record) -> None:
    packed = settings.get("additional_config", {}).get(_PACKING)
    lookahead = settings.get("additional_config", {}).get(_LOOKAHEAD)
    stats = runtime.get("projections", {})
    proposals = stats.get("lookahead_proposals")
    if (lookahead is not None or "lookahead_proposals" in stats) and (
        lookahead is not True
        or not packed
        or "speculative_config" not in settings
        or not _supports_lookahead(runtime)
        or type(proposals) is not int
        or proposals <= 0
    ):
        msg = "Missing or inconsistent lookahead proposals during measured passes."
        raise ValueError(msg)
    if not packed or "speculative_config" not in settings:
        return
    draft = runtime.get("speculative_config")
    tokens = draft.get("num_speculative_tokens") if isinstance(draft, dict) else None
    if (
        type(tokens) is not int
        or tokens not in _SUFFIX_DEPTHS
        or draft != _suffix(tokens)
        or not _packed_decoder(settings, runtime)
        or not _suffix_fits(settings, tokens)
    ):
        msg = "Expected a request-local suffix draft within the packed worker's row budget."
        raise ValueError(msg)


def check_device(settings: Record, runtime: Record, expected: Record | None) -> Record:
    """Verify the GPU and compiler policy on every launch, including rechecks."""
    device = _device(runtime)
    if expected is not None and device != expected:
        msg = "Serving device capabilities changed between trials."
        raise ValueError(msg)
    worker = settings.get("worker_cls")
    for key in ("scheduling_policy", "speculative_config"):
        if settings.get(key) != runtime.get(key):
            msg = f"Engine changed the requested {key}."
            raise ValueError(msg)
    policy = settings.get("additional_config", {}).get(_QUEUE_POLICY)
    if policy != runtime.get("queue_policy") or (
        policy is not None
        and (policy != "tiered" or runtime.get("scheduling_policy") != "priority")
    ):
        msg = "Missing or inconsistent request queue policy."
        raise ValueError(msg)
    _check_packed_draft(settings, runtime)
    if worker in PROJECTION_WORKERS and (
        not _dense(device)
        or (worker in HEAD_WORKERS and device["sm"] < _FP8_SM)
        or (worker == NVFP4_WORKER and device["sm"] not in _NVFP4_SMS)
    ):
        msg = "Projection worker is incompatible with the reported device."
        raise ValueError(msg)
    flags = settings["compilation_config"].get("pass_config", {})
    effective = runtime["qk_rope_fusion"]
    if (effective is not None and type(effective) is not bool) or (
        flags.get("enable_qk_norm_rope_fusion", effective) is not effective
    ):
        msg = "QK norm and RoPE fusion setting did not match the trial."
        raise ValueError(msg)
    return device


def _check_repeat(row: Record, item: Record, packing: Record | None) -> None:
    settings, runtime = row["settings"], row["runtime"]
    if "draft_counts" in runtime:
        item["draft"]["acceptance"] = acceptance(
            settings,
            runtime["draft_counts"],
            metrics=row["metrics"],
            proposals=runtime["projections"]["lookahead_proposals"],
        )
    repeat = row.get("verification")
    if repeat is not None and "error" not in repeat and repeat.get("packing") != packing:
        msg = "Packed BF16 coverage changed after restart."
        raise ValueError(msg)
    if repeat is not None and "error" not in repeat:
        if repeat.get("queue_policy") != runtime.get("queue_policy"):
            msg = "Request queue policy changed after restart."
            raise ValueError(msg)
        count = repeat.get("lookahead_proposals")
        enabled = settings.get("additional_config", {}).get(_LOOKAHEAD)
        if ("draft_counts" in runtime) != ("draft_counts" in repeat):
            msg = "Draft verification evidence changed after restart."
            raise ValueError(msg)
        if "draft_counts" in repeat:
            item["draft"]["restart_acceptance"] = acceptance(
                settings, repeat["draft_counts"], metrics=repeat["metrics"], proposals=count
            )
        if (enabled and (type(count) is not int or count <= 0)) or (
            not enabled and count is not None
        ):
            msg = "Lookahead execution changed after restart."
            raise ValueError(msg)


def _describe(row: Record, device: Record) -> Record:
    settings = row["settings"]
    worker = settings.get("worker_cls")
    item: Record = {
        "name": row["name"],
        "prefill_budget": settings["max_num_batched_tokens"],
        "projection": {
            DENSE_WORKER: "dense",
            HEAD_WORKER: "dense",
            DECODE_WORKER: "decode_only",
            NVFP4_WORKER: "decode_only",
            PREFILL_WORKER: "grouped",
        }.get(worker, "engine"),
        "head": {
            HEAD_WORKER: "fp8_shortlist_bf16_rescore",
            DECODE_WORKER: "fp8_shortlist_bf16_rescore",
            NVFP4_WORKER: "nvfp4_shortlist_bf16_rescore",
        }.get(worker, "bf16"),
        "status": row["status"],
    }
    if row["status"] == "failed":
        return item
    runtime = row["runtime"]
    check_device(settings, runtime, device)
    check_projection(settings, runtime)
    if policy := runtime.get("queue_policy"):
        item["queue_policy"] = policy
    packing = packing_evidence(runtime)
    if packing is not None:
        item["packing"] = packing
        if draft := runtime.get("speculative_config"):
            item["draft"] = {
                "method": draft["method"],
                "max_tokens": draft["num_speculative_tokens"],
                "request_local": True,
            }
            if count := runtime["projections"].get("lookahead_proposals"):
                item["draft"]["lookahead_proposals"] = count
    _check_repeat(row, item, packing)
    item.update(qk_rope_fusion=runtime["qk_rope_fusion"], phases=phase_metrics(row["metrics"]))
    return item


def architecture_report(trials: list[Record]) -> Record:
    """Report client-observed phases separately from measured kernel duration."""
    baseline = trials[0]
    device = _device(baseline["runtime"])
    return {
        "device": device,
        "priority": _priority(baseline["metrics"]),
        "dense_supported": _dense(device),
        "fp8_supported": _dense(device) and device["sm"] >= _FP8_SM,
        "trials": [_describe(row, device) for row in trials],
    }


def validate_architecture(data: Record) -> None:
    """Recreate hardware and phase facts when inspecting saved measurements."""
    winner = next((t for t in data["trials"] if t["name"] == data["selected"]), None)
    if data["experiment"] == "full_vocab" and any(
        row["settings"].get("worker_cls") not in (None, DENSE_WORKER)
        or "shortlist" in row.get("runtime", {}).get("projections", {})
        for row in data["trials"]
    ):
        msg = "Inconsistent full-vocabulary scoring."
        raise ValueError(msg)
    if (
        (winner is not None and "verification" not in winner)
        or data["replay"] != "invariant"
        or data["precision"] != "BF16"
        or any(row["engine"] != "vllm" for row in data["trials"])
        or data["architecture"] != architecture_report(data["trials"])
    ):
        msg = "Inconsistent adaptive serving metadata."
        raise ValueError(msg)
