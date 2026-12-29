"""Rank offline serving experiments using measured evidence and local guidance."""

from __future__ import annotations

from itertools import islice
from math import prod
from typing import TYPE_CHECKING, Any

from hotkernel.profiling.labels import short_kernel_name
from hotkernel.profiling.opportunities import has_outlier, kernel_experiment
from hotkernel.profiling.patterns import kernel_category
from hotkernel.profiling.pipeline import fusion_experiment
from hotkernel.serving.latency import limits_label, missed_both
from hotkernel.serving.plan import DENSE_WORKER
from hotkernel.serving.profile import fusion_time_us, trace_source

if TYPE_CHECKING:
    from collections.abc import Iterator

Row = dict[str, Any]
_MAX_ACTIONS = 5
_MIN_GRID_SHARE = 0.1
_HALF = 0.5
_DYNAMO = (
    "NVIDIA Dynamo",
    "https://docs.nvidia.com/dynamo/kubernetes/operations/performance-tuning",
)
_AIPERF = (
    "NVIDIA AIPerf",
    (
        "https://docs.nvidia.com/aiperf/latest/tutorials/metrics-analysis/"
        "benchmark-goodput-with-ai-perf"
    ),
)
_GUIDELLM = (
    "GuideLLM",
    "https://vllm-project.github.io/guidellm/latest/reference/guidellm/schemas/benchmark/goodput/",
)
_NSIGHT = ("NVIDIA Nsight", "https://docs.nvidia.com/nsight-compute/ComputeTriage/")
_TIMING = (
    "NVIDIA inference metrics",
    "https://developer.nvidia.com/blog/llm-benchmarking-fundamental-concepts",
)
_CACHE = (
    "vLLM prefix caching",
    "https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/",
)
_ENGINE = {
    "vllm": ("vLLM tuning", "https://docs.vllm.ai/en/latest/configuration/optimization/"),
    "sglang": (
        "SGLang tuning",
        "https://docs.sglang.io/docs/advanced_features/hyperparameter_tuning",
    ),
}
_REPEAT = {
    "vllm": ("vLLM batch invariance", "https://docs.vllm.ai/en/latest/features/batch_invariance/"),
    "sglang": (
        "SGLang deterministic inference",
        "https://docs.sglang.io/docs/advanced_features/deterministic_inference",
    ),
}


def shortlist_warning(trial: Row) -> str:
    """Describe the ranking kernel that actually ran, including older FP8 captures."""
    projections = trial.get("runtime", {}).get("projections", {})
    if not (size := projections.get("shortlist")):
        return ""
    precision = "NVFP4" if projections.get("nvfp4_shapes") == 1 else "FP8"
    return (
        f"Greedy only. {precision} selects {size} tokens for BF16 rescoring. "
        "The shortlist can miss the best token on new prompts."
    )


def _action(
    kind: str, title: str, evidence: str, change: str, verify: str, *sources: tuple[str, str]
) -> Row:
    return {
        "kind": kind,
        "title": title,
        "evidence": evidence,
        "change": change,
        "verify": verify,
        "sources": [{"label": label, "url": url} for label, url in sources],
    }


def _replay(data: Row, base: Row) -> Row:
    varies = data["requests"] - base["quality"]["repeatable"]
    engine = base["engine"]
    invariant = data.get("replay") == "continuous" and engine in _REPEAT
    action = _action(
        "repeat_baseline",
        "Reproduce the baseline",
        f"Replies varied for {varies}/{data['requests']} baseline prompts.",
        "Run a separate invariant control at the same load and seed on a supported backend."
        if invariant
        else "Compare one active request to the original load with the same seed and prompts.",
        "Require identical outputs across passes. Compare speeds within one replay mode.",
        _REPEAT.get(engine, _DYNAMO),
    )
    if engine in _ENGINE:
        action.update(next_tool="optimize_serving", experiment="control", engines=[engine])
        if invariant:
            action.update(replay="invariant", concurrency=data["concurrency"])
        else:
            action.update(concurrency=1)
    return action


def _agreement(q: Row) -> Row:
    changed = q["total"] - q["matches"]
    evidence = f"{changed}/{q['total']} responses differ from the baseline. "
    change = "Find the first changed token. Check tokenizer, precision, stop IDs and sampling."
    if d := q.get("divergence"):
        first = d["at_first_token"]
        evidence += (
            f"{first} differ at token 1. "
            f"Median first difference at position {d['median_position']:g}."
        )
        if first == changed:
            change = "Compare prompt tokens, chat templates and first-token scores before decoding."
        else:
            change = (
                "Replay the shared output prefix for later differences. Compare next-token "
                "scores and stop rules at the first mismatch."
            )
            if first:
                change = "Check prompt tokens for initial differences. " + change
    else:
        evidence += f"{q['repeatable']}/{q['prompts']} prompts repeat within this configuration."
    action = _action(
        "agreement",
        "Compare changed outputs",
        evidence,
        change,
        "Reproduce full-token agreement and score correctness separately on labeled tasks.",
        _DYNAMO,
    )
    if d:
        action["divergence"] = d
    return action


def _quality(trial: Row) -> Iterator[Row]:
    m = trial["metrics"]
    if m.get("empty_outputs"):
        yield _action(
            "empty_outputs",
            "Inspect empty replies",
            f"{m['empty_outputs']}/{m['total']} responses emitted only the end token.",
            "Check chat templates and stop tokens before timing another configuration.",
            "Check empty replies against labels. Keep their timing in the original result.",
            _TIMING,
        )
    if m["limit_hits"]:
        evidence = f"{m['limit_hits']}/{m['total']} replies hit the output limit."
        groups = trial.get("categories")
        if groups and all(g.get("limit_hits") is not None for g in groups):
            task = max(groups, key=lambda g: g["limit_hits"] / g["total"])
            evidence += f" Highest share in {task['label']} ({task['limit_hits']}/{task['total']})."
        yield _action(
            "output_limits",
            "Check whether replies finish",
            evidence,
            "Inspect capped replies. Test higher limits separately within the context window.",
            "Score completeness against labels. Keep original limits for speed comparisons.",
            _TIMING,
        )


def _task_delays(trial: Row) -> list[Row]:
    groups = sorted(trial.get("categories", []), key=lambda g: g["on_time"] / g["total"])
    if not groups:
        return []
    high, low = groups[0], groups[-1]
    if high["on_time"] * low["total"] == low["on_time"] * high["total"]:
        return []
    return [
        {"label": g["label"], "late": g["total"] - g["on_time"], "total": g["total"]}
        for g in (high, low)
    ]


def _latency(data: Row, trial: Row) -> Row:
    m = trial["metrics"]
    limits = data["latency_limits"]
    clients = data["concurrency"]
    counts = sorted({1, max(1, clients // 2), clients})
    evidence = f"{m['on_time']}/{m['total']} on time at {m['goodput_rps']:.2f} req/s."
    if len(limits) > 1:
        evidence += (
            f" {m['ttft_misses']} late first tokens, {m['response_misses']} late replies,"
            f" {missed_both(m)} missed both."
        )
    else:
        evidence += " Limit · " + limits_label(limits)
    change = (
        "Replay at "
        + ", ".join(map(str, counts))
        + " active requests, keeping prompts, engine and token budgets fixed."
        if clients > 1
        else "Compare input and output lengths for late and on-time requests."
    )
    comparison = _task_delays(trial)
    if comparison:
        high, low = comparison
        change += (
            f" Compare late replies in {high['label']} ({high['late']}/{high['total']}) "
            f"and {low['label']} ({low['late']}/{low['total']})."
        )
    return {
        **_action(
            "goodput",
            "Check on-time throughput",
            evidence,
            change,
            "Compare the on-time fraction and rate at each load under the same limits.",
            _AIPERF,
            _GUIDELLM,
            _DYNAMO,
        ),
        **({"task_delays": comparison} if comparison else {}),
        "concurrency_sweep": counts,
        "latency_limits": limits,
    }


def _stage(data: Row, trial: Row) -> Row:
    m = trial["metrics"]
    first = m["first_share"]
    before = first >= _HALF
    share = first if before else 1 - first
    phase = "before" if before else "after"
    title = "Separate queueing from prompt processing" if before else "Profile token generation"
    change = (
        "Compare queue time and prompt processing by input length at fixed concurrency."
        if before
        else "Trace a warmed generation interval. Separate host launch gaps, copies and GPU work."
    )
    evidence = f"{share:.1%} of user wait {phase} the first token ({share * m['mean_ms']:.1f} ms)."
    if any(mark in data["gpu"].lower() for mark in ("nvidia", "geforce", "rtx", "tesla")):
        if data["status"] != "observed" and trial["engine"] in _ENGINE:
            return {
                **_action(
                    "first_token" if before else "decode",
                    title,
                    evidence,
                    "Trace a warmed control pass with Nsight Systems. Test scheduling and "
                    "supported kernel changes on the same requests.",
                    "Compare unprofiled throughput, exact responses and p95 after warmup.",
                    _NSIGHT,
                    _TIMING,
                ),
                "next_tool": "optimize_serving",
                "experiment": "nsight",
                "engines": [trial["engine"]],
                "replay": data["replay"],
                "concurrency": data["concurrency"],
            }
        return {
            **_action(
                "first_token" if before else "decode",
                title,
                evidence,
                change
                + " Start with Nsight Systems. Use Nsight Compute on a recurring expensive kernel.",
                "Confirm the cause, then retime identical outputs without profiling.",
                _NSIGHT,
                _TIMING,
            ),
            "next_tool": "inspect_nsight",
            "views": ["timeline", "gaps", "pipeline"],
        }
    return _action(
        "first_token" if before else "decode",
        title,
        evidence,
        change,
        "Compare runtime traces, then retime matching replies without profiling.",
        _TIMING,
    )


def _cache(data: Row, trial: Row | None) -> Row:
    budget = data["prefix"]
    size = trial.get("runtime", {}).get("block_size") if trial is not None else None
    block = next((b for b in budget["blocks"] if b["size"] == size), budget["blocks"][0])
    amount = block["tokens"]
    aligned = size == block["size"]
    scope = f" with {size}-token blocks" if aligned else " before block alignment"
    skip = amount == 0
    return _action(
        "skip_cache" if skip else "prefix",
        "Skip a cold prefix cache trial" if skip else "Check prefix reuse",
        f"At most {amount:,}/{budget['input_tokens']:,} tokens reusable{scope} per cold pass.",
        "Revisit caching if the prefixes, block size or cache lifetime change."
        if skip
        else "If full blocks repeat, test caching on and off from a cold start per pass.",
        "Check cached tokens and first-token latency. Reuse saves prompt processing.",
        _CACHE,
        _DYNAMO,
    )


def _scheduler(trial: Row) -> Row:
    engine = trial["engine"]
    m = trial["metrics"]
    if engine == "vllm":
        change = (
            "Try a higher max_num_batched_tokens to reduce first-token delay."
            if m.get("ttft_misses", 0) > m.get("response_misses", 0)
            or m.get("first_share", 0) >= _HALF
            else "Try a lower max_num_batched_tokens to shorten pauses during generation."
        )
    else:
        change = (
            "Inspect queue depth and token usage. Vary chunked_prefill_size "
            "with graph and memory settings fixed."
        )
    return _action(
        "scheduler",
        "Isolate the scheduler",
        f"First token p95 {m['ttft_p95_ms']:.1f} ms · Response p95 {m['p95_ms']:.1f} ms.",
        change,
        "Compare memory use, first-token p95, token gaps and rate at the same load.",
        _ENGINE[engine],
        _DYNAMO,
    )


def _tested(data: Row, source: Row, kind: str) -> Row:
    """Link supported probes to their unprofiled verdict against the search baseline."""
    if source["engine"] != "vllm":
        return {}
    for row in data["trials"]:
        if row["engine"] != source["engine"]:
            continue
        settings = row["settings"]
        passes = settings.get("compilation_config", {}).get("pass_config", {})
        if (kind == "norm_rope" and passes.get("enable_qk_norm_rope_fusion")) or (
            kind == "matmul" and settings.get("worker_cls") == DENSE_WORKER
        ):
            outcome = {
                "configuration": row["name"],
                "baseline": data["trials"][0]["name"],
                "status": row["status"],
                "reason": row["reason"],
            }
            if row["status"] != "failed":
                q = row["quality"]
                outcome.update(speedup=row["speedup"], matches=q["matches"], total=q["total"])
            return {"tested": outcome}
    return {}


def small_grid_target(profile: Row) -> tuple[Row, str] | None:
    """Rank repeated small grids by their share of all kernel time, including unmeasured grids."""
    candidates = (
        k
        for k in profile["kernels"]
        if (g := k.get("geometry"))
        and g["small_grid_calls"] > 1
        and kernel_category(k["name"]) != "communication"
        and not has_outlier(k)
    )
    kernel = max(candidates, key=lambda k: k["geometry"]["small_grid_ns"], default=None)
    if kernel is None:
        return None
    geometry = kernel["geometry"]
    share = geometry["small_grid_ns"] / profile["total_gpu_time_ns"]
    if share < _MIN_GRID_SHARE:
        return None
    target = geometry.get("hottest_small_grid", geometry["hottest"])
    return kernel, (
        f"{kernel['symbol']} · {geometry['small_grid_calls']:,}/{geometry['measured_calls']:,} "
        f"measured launches had fewer blocks than the GPU's {geometry['sm_count']} SMs "
        f"({share:.1%} of summed kernel time). "
        f"Start with {prod(target['grid'])} blocks of {prod(target['block'])} threads "
        f"({target['total_ns'] / 1e6:.2f} ms summed)."
    )


def _kernel_check(data: Row, source: Row) -> Row:
    profile = source["nsight"]
    if target := small_grid_target(profile):
        kernel, evidence = target
        return {
            **_action(
                "cuda_kernels",
                "Test smaller output tiles",
                f"{source['name']} · {evidence}",
                "Split independent output tiles across more blocks. Preserve reduction order.",
                "Measure occupancy in Nsight Compute. Rerun unprofiled and compare every token, "
                "throughput and p95.",
                _NSIGHT,
            ),
            "profiled_configuration": source["name"],
            "kernel": kernel,
        }
    top = profile["kernels"][0]
    label = short_kernel_name(top["name"])
    evidence = (
        f"{source['name']} · {label} · {top['calls']:,} calls · "
        f"{top['total_ns'] / 1e6:.2f} ms · {top['time_pct']:.1f}% of summed kernel time."
    )
    return {
        **_action(
            "cuda_kernels",
            "Inspect the costliest CUDA kernels",
            evidence,
            kernel_experiment(top | {"label": label}, {}).change,
            "Rerun without profiling. Check every token, throughput and p95.",
            _NSIGHT,
        ),
        "profiled_configuration": source["name"],
        "kernel": top,
        **_tested(data, source, kernel_category(top["name"])),
    }


def _cuda(data: Row, source: Row) -> Iterator[Row]:
    profile = source["nsight"]
    yield _kernel_check(data, source)
    if chains := profile["fusion_candidates"]:
        seq = max(chains, key=fusion_time_us)
        proposal = fusion_experiment(seq, truncated=profile["sequence_limit_reached"])
        share = 100_000 * fusion_time_us(seq) / profile["total_gpu_time_ns"]
        evidence = f"{source['name']} · {proposal.evidence}"
        if share:
            scope = "Epilogue" if seq["kind"] == "epilogue" else "Chain"
            evidence += f" {scope} · {share:.2f}% of summed kernel time."
        yield {
            **_action(
                "fusion",
                proposal.title,
                evidence,
                proposal.change,
                proposal.verify,
                _NSIGHT,
            ),
            "profiled_configuration": source["name"],
            "chain": seq,
            "operations": list(proposal.operations),
            **_tested(data, source, seq["kind"]),
        }


def _decision_checks(data: Row, trial: Row) -> Iterator[Row]:
    base = data["trials"][0]
    if not data["diagnosis"]["baseline_repeatable"]:
        yield _replay(data, base)
    elif data.get("selected") == trial["name"]:
        q = trial["quality"]
        warning = shortlist_warning(trial)
        yield _action(
            "validate_candidate",
            "Validate task accuracy",
            f"{q['matches']}/{q['total']} token sequences matched. Task accuracy is unknown.",
            (
                f"{warning} Compare replies with the full BF16 head on unseen labeled tasks."
                if warning
                else "Score this configuration and the baseline on the same held-out labeled tasks."
            ),
            "Check for regressions in each task before deployment.",
            _DYNAMO,
        )
    elif data["diagnosis"]["action"] == "inspect_failures":
        failed = data["trials"][1]
        yield _action(
            "inspect_failures",
            "Inspect failed configurations",
            f"{failed['name']} · {failed['reason']}",
            "Check engine support and memory headroom in the recorded logs before retrying.",
            "Require a complete measurement for every pass.",
            _DYNAMO,
        )
    elif trial["status"] == "rejected" and trial["quality"]["matches"] == trial["quality"]["total"]:
        yield _action(
            "review_checks",
            "Inspect failed checks",
            trial["reason"],
            "Compare each pass against the matching baseline and its recheck, if present.",
            "Require the target on every pass and no p95 regression.",
            _DYNAMO,
        )
    if trial["quality"]["matches"] < trial["quality"]["total"]:
        yield _agreement(trial["quality"])


def _experiments(data: Row, trial: Row) -> Iterator[Row]:
    yield from _decision_checks(data, trial)
    source = trace_source(data, trial)
    if "nsight" in source:
        yield from _cuda(data, source)
    yield from _quality(trial)
    if "latency_limits" in data:
        yield _latency(data, trial)
    if "prefix" in data and "nsight" not in source:
        yield _stage(data, trial)
    if trial["engine"] in _ENGINE and data.get("experiment") not in ("scheduler", "nsight"):
        yield _scheduler(trial)
    if "prefix" in data and not trial["metrics"].get("cached_tokens"):
        yield _cache(data, trial)
    yield _action(
        "control",
        "Check performance drift",
        f"{data['repeats']} passes at up to {data['concurrency']} active requests.",
        "Repeat the original baseline after the candidate in an isolated environment.",
        "Compare paired rates, p95 latency and exact outputs with both baseline runs.",
        _DYNAMO,
    )


def recommendations(data: Row, trial: Row | None) -> list[Row]:
    """Return a bounded set of experiments, without dispatching any workloads."""
    if trial is None:
        return [_cache(data, None)]
    actions = list(islice(_experiments(data, trial), _MAX_ACTIONS))
    for action in actions:
        if action["kind"] in ("scheduler", "prefix") and trial["engine"] in _ENGINE:
            action.update(
                next_tool="optimize_serving", experiment=action["kind"], engines=[trial["engine"]]
            )
    return actions


def serving_advice(data: Row, variant: str, configuration: str | None, limit: int) -> Row:
    """Select a measured serving configuration, preserving the original run decision."""
    facts = data["diagnosis"]
    if variant == "compile" or (configuration is not None and variant != "auto"):
        return {"error": "Use a configuration name alone, or auto, baseline or candidate."}
    name = (
        configuration
        if configuration is not None
        else {
            "candidate": facts.get("comparison", {}).get("name"),
            "baseline": facts.get("baseline"),
            "auto": facts["reviewed_configuration"],
        }[variant]
    )
    trial = next((t for t in data["trials"] if t["name"] == name and t["status"] != "failed"), None)
    if trial is None and (name is not None or variant != "auto"):
        return {"error": "Choose a completed serving configuration from explain_result."}
    actions = recommendations(data, trial)[:limit]
    heading = facts.get("headline", "Prompt reuse estimate")
    if trial is None:
        scope = f"{data['requests']} prompts · cold prefix estimate"
    else:
        scope = (
            f"{name} · {data['requests']} prompts \N{MULTIPLICATION SIGN} {data['repeats']} passes"
        )
        if name != facts["reviewed_configuration"]:
            rate = trial["metrics"]["requests_per_second"]
            heading = f"{trial['status'].capitalize()} · {rate:.2f} req/s"
    warnings = []
    if data["status"] == "observed":
        warnings.append("Offline evidence only. No configuration selected.")
    if trial is not None:
        warnings.append("Task accuracy requires labeled answers.")
    lines = [heading, scope]
    if limits := data.get("latency_limits"):
        lines.append("Latency limits · " + limits_label(limits))
    for i, action in enumerate(actions, 1):
        lines.extend(
            [
                "",
                f"{i}. {action['title']}",
                action["evidence"],
                action["change"],
                f"Verify  {action['verify']}",
            ]
        )
        if tested := action.get("tested"):
            rate = (
                f" · {tested['speedup']:.3f}\N{MULTIPLICATION SIGN} vs {tested['baseline']}"
                if "speedup" in tested
                else ""
            )
            lines.append(
                f"Tested  {tested['configuration']}{rate} · {tested['status']} · {tested['reason']}"
            )
    return {
        "headline": heading,
        "scope": scope,
        "configuration": name,
        "actions": actions,
        "status": data["status"],
        "selected": data.get("selected"),
        "action": facts["action"],
        "next_step": actions[0]["change"],
        "limitations": warnings,
        "summary": "\n".join([*lines, *warnings]),
    }
