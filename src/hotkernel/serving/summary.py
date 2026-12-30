"""Build the serving decision once for MCP, the terminal and offline reports."""

from __future__ import annotations

from typing import Any

from hotkernel.profiling.labels import nsight_label, short_kernel_name
from hotkernel.serving.advice import recommendations, shortlist_warning, small_grid_target
from hotkernel.serving.latency import below_goodput_passes, limits_label, missed_both
from hotkernel.serving.measurement import below_target_passes, failed_checks
from hotkernel.serving.plan import DECODE_EXPERIMENTS
from hotkernel.serving.profile import fusion_time_us, kernel_comparison

Result = dict[str, Any]
_HALF = 0.5


def _rate(row: Result) -> str:
    return f"{row['metrics']['requests_per_second']:,.2f} req/s"


def _model_label(model: str) -> str:
    parts = model.replace("\\", "/").rstrip("/").split("/")
    match parts:
        case [*_, repo, "snapshots", _] if repo.startswith("models--"):
            return repo.removeprefix("models--").replace("--", "/")
        case _:
            return parts[-1]


def _failures(result: Result, trial: Result, base: Result) -> dict[str, str]:
    return failed_checks(
        trial,
        base,
        result["min_speedup"],
        require_faster_ttft=result.get("require_faster_ttft", False),
    )


def _paired_passes(base: Result, trial: Result) -> Result:
    """Pair each restart with its own control, preserving the alternating request order."""
    controls = base["rounds"] + base["recheck"]["rounds"]
    attempts = trial["rounds"] + trial["verification"]["rounds"]
    pairs = list(zip(controls, attempts, strict=True))
    summary: Result = {
        "passes": len(pairs),
        "faster_ttft_passes": sum(
            after["ttft_p95_ms"] < before["ttft_p95_ms"] for before, after in pairs
        ),
        "minimum_speedup": min(
            after["requests_per_second"] / before["requests_per_second"] for before, after in pairs
        ),
        "speedup": sum(row["wall_s"] for row in controls) / sum(row["wall_s"] for row in attempts),
    }
    if tail := base.get("long_prompts"):
        key = "ttft_p95_by_pass_ms"
        before = tail[key] + base["recheck"]["long_prompts"][key]
        after = trial["long_prompts"][key] + trial["verification"]["long_prompts"][key]
        changes = [b - a for a, b in zip(before, after, strict=True)]
        summary["long_prompts"] = {
            "input_min": tail["input_min"],
            "prompts": tail["prompts"],
            "faster_ttft_passes": sum(delta < 0 for delta in changes),
            "worst_delta_ms": max(changes),
        }
    return summary


def _comparison(result: Result, trial: Result) -> Result:
    base = result["trials"][0]
    q = trial["quality"]
    comparison = {
        "name": trial["name"],
        "status": trial["status"],
        "requests_per_second": trial["metrics"]["requests_per_second"],
        "speedup": trial["speedup"],
        "ttft_p95_ms": trial["metrics"]["ttft_p95_ms"],
        "ttft_p95_delta_ms": trial["metrics"]["ttft_p95_ms"] - base["metrics"]["ttft_p95_ms"],
        "p95_delta_ms": trial["metrics"]["p95_ms"] - base["metrics"]["p95_ms"],
        "matches": q["matches"],
        "total": q["total"],
        "repeatable": q["repeatable"],
        "limit_hits": trial["metrics"]["limit_hits"],
    }
    if "divergence" in q:
        comparison["divergence"] = q["divergence"]
    if trial["name"] == result.get("selected") and "verification" in trial:
        check = trial["verification"]
        metrics, quality = check["metrics"], check["quality"]
        count = q["total"] + quality["total"]
        duration = trial["metrics"]["wall_s"] + metrics["wall_s"]
        comparison["paired"] = _paired_passes(base, trial)
        comparison["restart"] = {
            "requests_per_second": metrics["requests_per_second"],
            "p95_ms": metrics["p95_ms"],
            "ttft_p95_ms": metrics["ttft_p95_ms"],
            "matches": quality["matches"],
            "total": quality["total"],
        }
        comparison["combined"] = {
            "requests_per_second": count / duration,
            "matches": q["matches"] + quality["matches"],
            "total": count,
        }
    if "latency_limits" in result:
        comparison["latency"] = _attainment(trial)
    groups = trial.get("categories")
    if groups and "context" in result and comparison["limit_hits"]:
        group = max(groups, key=lambda g: g["limit_hits"] / g["total"])
        comparison["most_limited_task"] = {k: group[k] for k in ("label", "limit_hits", "total")}
    if result["status"] == "observed":
        return comparison
    minimum = result["min_speedup"]
    checks = _failures(result, trial, base)
    comparison["failed_checks"] = list(checks)
    comparison["below_target_passes"] = below_target_passes(trial, base, minimum)
    if "recheck_throughput" in checks:
        comparison["below_recheck_passes"] = below_target_passes(trial, base["recheck"], minimum)
    if "goodput" in checks:
        comparison["below_goodput_passes"] = below_goodput_passes(trial, base, minimum)
    if "recheck_goodput" in checks:
        comparison["below_goodput_recheck_passes"] = below_goodput_passes(
            trial, base["recheck"], minimum
        )
    return comparison


def _attainment(trial: Result) -> Result:
    m = trial["metrics"]
    return {
        "goodput_rps": m["goodput_rps"],
        "on_time": m["on_time"],
        "total": m["total"],
        "fraction": m["on_time"] / m["total"],
        "ttft_misses": m["ttft_misses"],
        "response_misses": m["response_misses"],
        "missed_both": missed_both(m),
    }


def _observed(base: Result, trial: Result, comparison: Result) -> tuple[str, str]:
    if trial["speedup"] <= 1:
        title = f"No trace exceeded {_rate(base)}"
    else:
        q = trial["quality"]
        changed = q["total"] - q["matches"]
        title = (
            f"{_rate(trial)} with {changed:,} of {q['total']:,} outputs changed"
            if changed
            else f"{_rate(trial)} with {q['total']:,} exact matches"
        )
    if task := comparison.get("most_limited_task"):
        return title, (
            f"Review the {task['limit_hits']:,} of {task['total']:,} replies "
            f"in {task['label']} that reached the output limit."
        )
    return title, "Compare task accuracy on labeled examples before choosing a configuration."


def _decision(result: Result, facts: Result, focus: Result | None) -> tuple[str, str, str]:
    base = result["trials"][0]
    q = base["quality"]
    if not facts["baseline_repeatable"]:
        count = q["prompts"] - q["repeatable"]
        title = f"Replies varied for {count:,} of {q['prompts']:,} prompts"
        step = (
            "Repeat the baseline with batch invariance before comparing speed."
            if result.get("replay") == "continuous" and base["engine"] in ("vllm", "sglang")
            else "Replay one request at a time to isolate the source of variation."
        )
        return "repeat_baseline", title, step
    if result.get("selected"):
        return (
            "validate_candidate",
            f"Use {result['selected']} for validation",
            "Check task accuracy on a separate workload before deployment.",
        )
    if focus is not None and result["status"] == "observed":
        return "observe_only", *_observed(base, focus, facts["comparison"])
    if focus is not None:
        checks = facts["comparison"]["failed_checks"]
        step = _retry(checks, facts["comparison"])
        return "keep_baseline", f"Keep {base['name']}", step
    if len(result["trials"]) > 1:
        return "inspect_failures", "No candidate finished", "Check the failed runs before retrying."
    title = f"All {q['prompts']:,} prompts produced consistent replies"
    action = "observe_only" if result["status"] == "observed" else "baseline_only"
    return action, title, "Test a second configuration with the same prompts and limits."


def _retry(checks: list[str], comparison: Result) -> str:
    if "recheck_goodput" in checks:
        return "Check which latency limit was missed against the repeated baseline."
    if "goodput" in checks and "outputs" not in checks:
        passes = ", ".join(map(str, comparison["below_goodput_passes"]))
        return f"Check why the on-time request rate missed its target in passes {passes}."
    if "recheck_throughput" in checks:
        passes = ", ".join(map(str, comparison["below_recheck_passes"]))
        return f"Check the passes below target against the repeated baseline ({passes})."
    if "throughput" in checks and "outputs" not in checks:
        passes = ", ".join(map(str, comparison["below_target_passes"]))
        return f"Check the passes below the throughput target ({passes})."
    steps = {
        "restart": "Inspect the independent engine restart before selecting this configuration.",
        "recheck_failed": "Resolve the failed baseline run before repeating the comparison.",
        "recheck_changed": "Check why the baseline outputs changed on the final run.",
        "recheck_latency": "Inspect slow requests against the repeated baseline.",
        "recheck_ttft": "Compare first-token p95 with the repeated baseline.",
        "long_ttft": "Check how long the largest prompts waited under tiered priority.",
        "ttft": "Inspect queueing and prompt processing before the first token.",
        "outputs": "Inspect the changed replies before testing further speed improvements.",
        "latency": "Inspect slow requests before increasing throughput.",
        "cache_hits": "Verify cache resets and observed prefix hits on every pass.",
    }
    return next((steps[k] for k in checks if k in steps), "Repeat the baseline check.")


def _baseline_details(facts: Result, result: Result) -> None:
    base = result["trials"][0]
    m = base["metrics"]
    if limits := result.get("latency_limits"):
        facts["latency_limits"] = limits
        facts["baseline_latency"] = _attainment(base)
    first = m.get("first_share") if "prefix" in result else None
    if first is not None:
        facts.update(
            first_share=first,
            longer_stage="first_token" if first >= _HALF else "after_first_token",
            mean_to_first_ms=m["mean_ms"] * first,
            mean_after_first_ms=m["mean_ms"] * (1 - first),
        )
    categories = base.get("categories")
    if categories and "context" in result:
        group = max(categories, key=lambda g: g["p95_ms"])
        facts["slowest_task"] = {"label": group["label"], "p95_ms": group["p95_ms"]}
    if categories and not facts["baseline_repeatable"]:
        ordered = sorted(categories, key=lambda g: g["repeatable"] / g["prompts"])
        low, high = ordered[0], ordered[-1]
        if low["repeatable"] * high["prompts"] < high["repeatable"] * low["prompts"]:
            facts["repeatability_range"] = [
                {k: g[k] for k in ("label", "repeatable", "prompts")} for g in (low, high)
            ]
            facts["variation"] = (
                f"Repeatability ranged from {low['repeatable']}/{low['prompts']} "
                f"({low['label']}) to {high['repeatable']}/{high['prompts']} ({high['label']})."
            )


def _focus(result: Result, measured: list[Result]) -> Result | None:
    """Prefer a finalist over a faster run that failed the initial checks."""
    base = measured[0]
    chosen = next((t for t in measured if t["name"] == result.get("selected")), None)
    if chosen is not None:
        return chosen
    candidates = measured[1:]
    if "recheck" in base and result["status"] != "observed":
        initial = {k: v for k, v in base.items() if k != "recheck"}
        qualified = [t for t in candidates if not _failures(result, t, initial)]
        candidates = qualified or candidates
    return max(candidates, key=lambda t: t["speedup"], default=None)


def diagnosis(result: Result) -> Result:
    """Report a descriptive comparison separately from a confirmed selection."""
    facts: Result = {}
    trials = result["trials"]
    if budget := result.get("prefix"):
        shared = budget["blocks"][0]["tokens"]
        facts.update(
            prompt_reuse_upper_bound=shared / budget["input_tokens"],
            scope="Within one pass, cold at entry, same scope, unlimited capacity.",
        )
        if not trials:
            step = (
                "Check the engine block size before testing prefix caching."
                if shared
                else "No shared prompt prefix. Skip the cache trial."
            )
            return {**facts, "action": "estimate_only", "next_step": step}
        block = trials[0].get("runtime", {}).get("block_size")
        facts["baseline_block_size"] = block
        facts["baseline_reusable_tokens_upper_bound"] = next(
            (b["tokens"] for b in budget["blocks"] if b["size"] == block), None
        )
    base = trials[0]
    q = base["quality"]
    rates = [r["requests_per_second"] for r in base["rounds"]]
    measured = [t for t in trials if t["status"] != "failed"]
    fastest = max(measured, key=lambda t: t["metrics"]["requests_per_second"])
    focus = _focus(result, measured)
    facts.update(
        model_label=_model_label(result["model"]),
        baseline=base["name"],
        fastest=fastest["name"],
        baseline_requests_per_second=base["metrics"]["requests_per_second"],
        baseline_p95_ms=base["metrics"]["p95_ms"],
        baseline_ttft_p95_ms=base["metrics"]["ttft_p95_ms"],
        baseline_limit_hits=base["metrics"]["limit_hits"],
        baseline_repeatable=q["repeatable"] == q["prompts"],
        baseline_variable_prompts=q["prompts"] - q["repeatable"],
        min_requests_per_second=min(rates),
        max_requests_per_second=max(rates),
        task_accuracy="not_measured",
    )
    _baseline_details(facts, result)
    if focus is not None:
        facts["comparison"] = _comparison(result, focus)
        if "nsight" in focus:
            control = next(t for t in measured if t["engine"] == focus["engine"])
            if (
                control is not focus
                and control["nsight"]["output_sha256"] == focus["nsight"]["output_sha256"]
            ):
                facts["kernel_comparison"] = kernel_comparison(control, focus)
    if result["status"] == "observed":
        lowest = min(measured, key=lambda t: t["quality"]["matches"])
        if lowest is not focus and lowest["quality"]["matches"] < q["total"]:
            facts["lowest_agreement"] = _comparison(result, lowest)
    if fastest is not focus and fastest["status"] == "rejected":
        facts["rejected_fastest"] = _comparison(result, fastest)
    facts["action"], facts["headline"], facts["next_step"] = _decision(result, facts, focus)
    return facts


def _trial(row: Result) -> str:
    m, q = row["metrics"], row["quality"]
    exact = f" · {q['matches']}/{q['total']} exact" if row["status"] != "baseline" else ""
    if d := q.get("divergence"):
        exact += f" · first difference at token {d['median_position']:g} (median)"
    timely = (
        f" · {m['goodput_rps']:.2f} req/s on time ({m['on_time']}/{m['total']})"
        if "goodput_rps" in m
        else ""
    )
    return (
        f"{row['name']} · {_rate(row)}{timely} · p95 {m['p95_ms']:.1f} ms"
        f" · {q['repeatable']}/{q['prompts']} repeatable{exact}"
        f" · {m['limit_hits']}/{m['total']} at output limit"
    )


def _evidence(row: Result) -> list[str]:
    lines: list[str] = [_trial(row)]
    if row["status"] == "rejected":
        lines.append(row["reason"])
    m = row["metrics"]
    if m.get("empty_outputs"):
        lines.append(f"{m['empty_outputs']}/{m['total']} empty responses counted in the timing.")
    return lines


def _context(result: Result, facts: Result) -> str:
    context = [
        facts["model_label"],
        result.get("precision"),
        result["gpu"],
        f"{result['requests']} prompts \N{MULTIPLICATION SIGN} {result['repeats']} passes",
        f"up to {result['concurrency']} active",
        result.get("replay"),
    ]
    label = " · ".join(str(item) for item in context if item is not None)
    if limits := result.get("latency_limits"):
        label += "\nLatency limits · " + limits_label(limits)
    return label


def _comparisons(trials: list[Result], facts: Result) -> list[str]:
    lines: list[str] = []
    if comparison := facts.get("comparison"):
        focus = next(t for t in trials if t["name"] == comparison["name"])
        lines.extend(_evidence(focus))
        lines.append(
            f"{focus['speedup']:.3f}\N{MULTIPLICATION SIGN} baseline throughput · "
            f"p95 change {comparison['p95_delta_ms']:+.1f} ms · {focus['status']}"
        )
    if fastest := facts.get("rejected_fastest"):
        row = next(t for t in trials if t["name"] == fastest["name"])
        lines.append(f"Faster but rejected · {row['name']} · {_rate(row)} · {row['reason']}")
    if lowest := facts.get("lowest_agreement"):
        row = next(t for t in trials if t["name"] == lowest["name"])
        lines.append(f"Lowest agreement · {_trial(row)}")
    return lines


def _execution(trials: list[Result], selected: str | None) -> list[str]:
    lines: list[str] = []
    for trial in trials:
        if profile := trial.get("nsight"):
            first = profile["kernels"][0]
            lines.append(
                f"Nsight · {trial['name']} · {short_kernel_name(first['name'])} · "
                f"{first['time_pct']:.1f}% of summed kernel time · {first['calls']:,} calls"
            )
            if target := small_grid_target(profile):
                lines.append(f"Test smaller output tiles · {target[1]}")
            if chains := profile["fusion_candidates"]:
                seq = max(chains, key=fusion_time_us)
                chain = " → ".join(map(nsight_label, seq["kernels"]))
                bound = "at least " if profile["sequence_limit_reached"] else ""
                lines.append(f"Check fusion · {chain} · {bound}{seq['repeats']:,} repetitions")
    projections = {
        (stats["eligible_layers"], stats["launched_shapes"])
        for row in trials
        if selected is None or row["name"] == selected
        if (stats := row.get("runtime", {}).get("projections"))
    }
    for layers, shapes in sorted(projections):
        lines.append(
            f"CUDA projections · {layers} eligible layers · {shapes} weight shapes executed"
        )
    if failed := [r for r in trials if r["status"] == "failed"]:
        lines.append(f"{len(failed)} failed · {failed[0]['name']} · {failed[0]['reason']}")
    return lines


def _packed_summary(row: Result) -> list[str]:
    lines = []
    projections = row["runtime"].get("projections", {})
    if layers := projections.get("packed_layers"):
        lines.append(
            f"Packed BF16 · {layers} layers · "
            f"{projections['packed_bytes'] / 2**20:.1f} MiB additional GPU memory"
        )
        if fused := projections.get("fused_swiglu_layers"):
            lines.append(f"Fused SwiGLU · {fused} packed projections with activation")
        if grouped := projections.get("grouped_attention_layers"):
            lines.append(f"Grouped attention · {grouped} layers read each KV page once")
        if projections.get("prefetch_passes"):
            lines.append("Weight prefetch · a second CUDA stream loads the next layers into L2")
        if digest := projections.get("draft_sha256"):
            lines.append(f"Calibrated draft · SHA-256 {digest[:12]} · target verifies each token")
        if draft := row["runtime"].get("speculative_config"):
            depth = draft["num_speculative_tokens"]
            cap = "1 token" if depth == 1 else f"{depth} tokens"
            if not projections.get("draft_sha256"):
                lines.append(f"Suffix draft · up to {cap} from this request's history")
            if count := projections.get("lookahead_proposals"):
                again = row["verification"]["lookahead_proposals"]
                lines.append(
                    f"Lookahead · {count:,} proposals · {again:,} after restart · "
                    "acceptance requires target verification"
                )
                if measured := row["runtime"].get("draft_counts"):
                    restart = row["verification"]["draft_counts"]
                    steps = measured["steps"] + restart["steps"]
                    accepted = measured["accepted"] + restart["accepted"]
                    pairs = measured["accepted_pairs"] + restart["accepted_pairs"]
                    lines.append(
                        f"Target accepted {accepted:,} draft tokens over {steps:,} steps · "
                        f"{accepted / steps:.3f} per step · {pairs:,} pairs · "
                        "both launches before output limits"
                    )
    return lines


def _adaptive(result: Result, facts: Result) -> list[str]:
    arch = result.get("architecture")
    if not arch:
        return []
    device = arch["device"]
    strategy = (
        "FP8 vs NVFP4 · same priority and token budget"
        if result.get("experiment") == "nvfp4"
        else f"{arch['priority']} first based on client latency"
    )
    lines = [f"sm_{device['sm']} · {device['sms']} SMs · {strategy}"]
    for row in result["trials"]:
        if row["name"] == result["selected"]:
            check = row["verification"]
            quality = check["quality"]
            combined = facts["comparison"]["combined"]
            pairs = facts["comparison"]["paired"]
            lines.append(
                f"Fresh engine · {_rate(check)} · {quality['matches']}/{quality['total']} exact"
            )
            lines.append(
                f"Both launches · {combined['requests_per_second']:.2f} req/s · "
                f"{combined['matches']}/{combined['total']} exact · "
                f"{pairs['speedup']:.3f}\N{MULTIPLICATION SIGN} baseline throughput"
            )
            lines.append(
                f"Paired passes · {pairs['minimum_speedup']:.3f}\N{MULTIPLICATION SIGN} minimum · "
                f"lower first-token p95 in {pairs['faster_ttft_passes']}/{pairs['passes']}"
            )
            if tail := pairs.get("long_prompts"):
                lines.append(
                    f"Long inputs · {tail['prompts']:,} prompts ≥ {tail['input_min']:,} tokens · "
                    f"lower first-token p95 in {tail['faster_ttft_passes']}/{pairs['passes']} · "
                    f"worst change {tail['worst_delta_ms']:+.1f} ms"
                )
            if result.get("experiment") in (*DECODE_EXPERIMENTS, "draft"):
                policy = row["settings"].get("scheduling_policy")
                order = "short prompts first" if policy == "priority" else "arrival order"
                if row["runtime"].get("queue_policy") == "tiered":
                    order = "tiered by prompt cost and submission order"
                budget = row["settings"]["max_num_batched_tokens"]
                lines.append(f"Queue · {order} · up to {budget:,} tokens per step")
            if result.get("experiment") == "full_vocab":
                lines.append("Full vocabulary · BF16 scoring for every token")
            if (delta := facts["comparison"]["ttft_p95_delta_ms"]) > 0:
                lines.append(
                    f"First token p95 · +{delta:.1f} ms vs baseline in the initial launch. "
                    "Set max_ttft_ms to compare requests meeting your latency target."
                )
            if warning := shortlist_warning(row):
                lines.append(warning)
            lines.extend(_packed_summary(row))
    return lines


def _first_token(result: Result, facts: Result) -> list[str]:
    if not result.get("require_faster_ttft"):
        return []
    trials = result["trials"]
    base = trials[0]
    timings = {"baseline": base}
    if "metrics" in base.get("recheck", {}):
        timings["recheck"] = base["recheck"]
    if comparison := facts.get("comparison"):
        trial = next(t for t in trials if t["name"] == comparison["name"])
        timings["candidate"] = trial
        if "metrics" in trial.get("verification", {}):
            timings["restart"] = trial["verification"]
    values = [f"{name} {t['metrics']['ttft_p95_ms']:.2f} ms" for name, t in timings.items()]
    return ["Lower first-token p95 required · " + " · ".join(values)]


def _summary(result: Result, facts: Result) -> str:
    trials = result["trials"]
    if not trials:
        budget = result["prefix"]
        return (
            f"Prompt reuse estimate · {result['requests']} prompts · "
            f"{budget['input_tokens']} input tokens\n"
            f"Up to {facts['prompt_reuse_upper_bound']:.2%} shared before block alignment.\n"
            f"{facts['next_step']}"
        )
    base = trials[0]
    lines = [facts["headline"], _context(result, facts), *_evidence(base)]
    if result["status"] == "observed":
        scope = "Offline trace comparison" if len(trials) > 1 else "Offline trace"
        lines.insert(0, f"{scope} · No selection")
    if "variation" in facts:
        lines.append(facts["variation"])
    lines.extend(_comparisons(trials, facts))
    lines.extend(_first_token(result, facts))
    lines.extend(_adaptive(result, facts))
    lines.extend(_execution(trials, result.get("selected")))
    if delta := facts.get("kernel_comparison"):
        lines.append(
            f"CUDA launches · {delta['control']} {delta['launches_before']:,} → "
            f"{delta['candidate']} {delta['launches_after']:,}"
        )
        if delta["fused_qk_calls_before"] or delta["fused_qk_calls_after"]:
            lines.append(
                f"Named QK + RoPE launches · {delta['fused_qk_calls_before']:,} → "
                f"{delta['fused_qk_calls_after']:,}"
            )
    if "nsight" in base:
        lines.append("Rates exclude profiling. Kernel order alone cannot establish data flow.")
    if "first_share" in facts:
        lines.append(
            f"Baseline wait · {facts['first_share']:.1%} to first token · "
            f"{1 - facts['first_share']:.1%} after first token"
        )
    if task := facts.get("slowest_task"):
        lines.append(f"Highest baseline p95 · {task['label']} · {task['p95_ms']:.1f} ms")
    if replay := base.get("recheck"):
        lines.append(
            "Baseline recheck failed."
            if "error" in replay
            else f"Baseline recheck · {_rate(replay)} · "
            f"{replay['quality']['matches']}/{replay['quality']['total']} exact"
        )
    lines.extend(["Token agreement only. Task accuracy was not measured.", facts["next_step"]])
    return "\n".join(lines)


def describe_serving(result: Result) -> Result:
    """Rebuild all presentation fields from the same trusted measurements."""
    facts = diagnosis(result)
    review = {**result, "diagnosis": facts, "summary": _summary(result, facts)}
    name = facts.get("comparison", {}).get("name") if facts.get("baseline_repeatable") else None
    focus = next(
        (t for t in result["trials"] if t["name"] == (name or facts.get("baseline"))), None
    )
    facts["reviewed_configuration"] = focus["name"] if focus is not None else None
    facts["actions"] = recommendations(review, focus)
    return review
