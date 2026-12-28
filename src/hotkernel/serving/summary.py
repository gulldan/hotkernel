"""Describe what was observed without treating a cache estimate as a timing result."""

from __future__ import annotations

from typing import Any

Result = dict[str, Any]
_HALF = 0.5


def diagnosis(result: Result) -> Result:
    """Choose an experiment from the measured bottleneck and prefix opportunities."""
    budget = result["prefix"]
    shared = budget["blocks"][0]["tokens"]
    findings: Result = {
        "prompt_reuse_upper_bound": shared / budget["input_tokens"],
        "scope": "Within one pass, cold at entry, same scope, unlimited capacity.",
        "next_step": (
            "Check the engine block size. Only test caching if whole blocks repeat."
            if shared
            else "No shared prompt prefix. Skip the cache trial."
        ),
    }
    if not result["trials"]:
        return findings
    base = result["trials"][0]
    q = base["quality"]
    first = base["metrics"]["first_share"]
    rates = [r["requests_per_second"] for r in base["rounds"]]
    block = base.get("runtime", {}).get("block_size")
    available = next((b["tokens"] for b in budget["blocks"] if b["size"] == block), None)
    findings.update(
        baseline_block_size=block,
        baseline_reusable_tokens_upper_bound=available,
        baseline_repeatable=q["repeatable"] == q["prompts"],
        min_requests_per_second=min(rates),
        max_requests_per_second=max(rates),
        first_share=first,
        longer_stage="first_token" if first >= _HALF else "after_first_token",
    )
    if result.get("selected"):
        findings["next_step"] = "Validate on a fresh workload before deployment."
    elif not findings["baseline_repeatable"]:
        findings["next_step"] = (
            "Recheck with fixed groups or batch-invariant kernels before accepting a speedup."
            if result.get("replay") == "continuous"
            else "Outputs still vary. Compare one request at a time and score task accuracy."
        )
    elif result["experiment"] == "analysis" and any(
        r["quality"]["matches"] != r["quality"]["total"] for r in result["trials"][1:]
    ):
        findings["next_step"] = "Outputs differ. Score task accuracy before comparing utility."
    elif first < _HALF:
        findings["next_step"] = "Focus on token generation. Check output limits and streaming gaps."
    elif result["experiment"] == "prefix":
        findings["next_step"] = (
            "Check observed hits and first-token latency against each uncached control."
        )
    elif not shared or available == 0:
        findings["next_step"] = (
            "Inspect queueing and prompt processing. No whole prefix blocks repeat."
        )
    return findings


def _headline(result: Result) -> str:
    if result.get("experiment") == "analysis":
        return "Offline trace comparison" if result["trials"] else "Prompt reuse estimate"
    selected = result["selected"]
    return f"Use {selected}" if selected else f"Keep {result['trials'][0]['name']}"


def _trial(row: Result) -> list[str]:
    if row["status"] == "failed":
        return [f"{row['name']}  failed  {row['reason']}"]
    m = row["metrics"]
    q = row["quality"]
    agreement = f"{q['matches']}/{q['total']} exact  " if row["status"] != "baseline" else ""
    lines: list[str] = [
        (
            f"{row['name']}  {row['status']}  {m['requests_per_second']:.2f} requests/s  "
            f"{m['tokens_per_second']:.1f} tokens/s  {row['speedup']:.3f}\N{MULTIPLICATION SIGN}"
        ),
        (
            f"  p95 {m['p95_ms']:.1f} ms  {agreement}"
            f"{q['repeatable']}/{q['prompts']} repeatable  "
            f"{m['limit_hits']}/{m['total']} at token limit"
        ),
    ]
    projections = row.get("runtime", {}).get("projections")
    if projections:
        lines.append(
            f"  CUDA projections  {projections['eligible_layers']} eligible layers  "
            f"{projections['launched_shapes']} weight shapes executed"
        )
    if m.get("empty_outputs"):
        lines.append(
            f"  {m['empty_outputs']}/{m['total']} empty responses counted in the timing. "
            "Check task accuracy."
        )
    if "cached_tokens" in m:
        gap = m["gap_p99_ms"]
        hits = m["cached_tokens"]
        gap_label = f"{gap:.2f} ms" if gap is not None else "unknown"
        cache = f"{hits}/{m['input_tokens']}" if hits is not None else "unknown"
        lines.append(
            f"  First token p95 {m['ttft_p95_ms']:.1f} ms  gap p99 {gap_label}  cached {cache}"
        )
    if row["status"] != "baseline" and q.get("stable_prompts") and q["matches"] != q["total"]:
        lines.append(
            f"  {q['stable_matches']}/{q['stable_prompts']} stable prompts matched every pass"
        )
    if row["status"] == "rejected":
        lines.append(row["reason"])
    return lines


def _context_summary(control: Result) -> list[str]:
    lines = []
    if "max_used" in control["metrics"]:
        metrics = control["metrics"]
        lines.append(f"Longest observed sequence  {metrics['max_used']} tokens including any EOS")
    if control.get("categories") and "p95_ms" in control["categories"][0]:
        longest = max(control["categories"], key=lambda g: g["p95_ms"])
        first = max(control["categories"], key=lambda g: g["ttft_p95_ms"])
        lines.append(
            f"Highest baseline p95  first token {first['label']} {first['ttft_p95_ms']:.1f} ms  "
            f"response {longest['label']} {longest['p95_ms']:.1f} ms"
        )
    return lines


def serving_summary(result: Result) -> str:
    """Render a local decision from the measurements, ignoring saved display text."""
    lines = [_headline(result)]
    if context := result.get("context"):
        lines.append(
            f"Input tokens  median {context['input_p50']:g}  p95 {context['input_p95']:g}  "
            f"max {context['input_max']}  largest input + output budget {context['max_requested']}"
        )
    if "prefix" in result:
        budget = result["prefix"]
        lines.append(
            f"{result['requests']} prompts  {budget['input_tokens']} input tokens  "
            f"{budget['max_shared_tokens']} longest shared prefix"
        )
        grid = ", ".join(f"{b['size']} → {b['tokens']}" for b in budget["blocks"])
        lines.append(f"Estimated upper bounds (block size → reusable tokens)  {grid}")
        facts = diagnosis(result)
        if result["trials"]:
            lines.append(
                f"Baseline request time  {facts['first_share']:.2%} to first token  "
                f"{1 - facts['first_share']:.2%} after first token"
            )
        lines.append(facts["next_step"])
    if not result["trials"]:
        return "\n".join(lines)
    lines.append(
        f"{result['repeats']} passes · up to {result['concurrency']} in flight · "
        f"{result.get('replay', 'continuous')} · "
        f"{result.get('precision', 'BF16')} · {result['gpu']}"
    )
    for row in result["trials"]:
        lines.extend(_trial(row))
    control = result["trials"][0]
    lines.extend(_context_summary(control))
    if control["quality"]["repeatable"] < result["requests"]:
        lines.append("Baseline outputs varied. Check task accuracy before switching.")
    if "recheck" in control:
        replay = control["recheck"]
        if "error" in replay:
            lines.append(f"Baseline recheck failed. {replay['error']}")
        else:
            m = replay["metrics"]
            lines.append(
                f"Baseline recheck  {m['requests_per_second']:.2f} requests/s  "
                f"p95 {m['p95_ms']:.1f} ms"
            )
    lines.append("Exact matches cover generated tokens up to the limit. No deployment changes.")
    return "\n".join(lines)
