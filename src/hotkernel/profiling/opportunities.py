"""Choose experiments from observed GPU activity without promising a speedup."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from hotkernel.profiling.compute_advice import compute_experiments
from hotkernel.profiling.experiment import Experiment
from hotkernel.profiling.patterns import kernel_category
from hotkernel.profiling.pipeline import pipeline_experiments

Result = dict[str, Any]
_SHORT_SHARE = 0.5
_MATERIAL_SHARE = 0.1
_MIN_REPEATS = 3
_MIN_SAMPLES = 3
_OUTLIER_FACTOR = 3
_HALF = 0.5
_FULL = 100
_MILLISECOND = 1000


@dataclass(frozen=True)
class Analysis:
    """Use one ranking for the measured headline and the suggested experiments."""

    kernel: Result | None
    focus: str
    choices: list[Experiment]
    pipeline: list[Experiment]

    def opportunities(self) -> list[Result]:
        """Return up to three non-additive experiments, highest priority first."""
        return [choice.public() for choice in self.choices[:3]]


def _scenario(experiment: Result, window_us: float, reduction_pct: float) -> Result | None:
    """Model shorter serial intervals with all remaining work fixed."""
    target = experiment.get("target_us")
    if not target or not 0 < target <= window_us:
        return None
    saved = target * reduction_pct / 100
    return {
        "target": experiment["target"],
        "target_us": target,
        "window_us": window_us,
        "reduction_pct": reduction_pct,
        "saved_us": round(saved, 6),
        "projected_us": round(window_us - saved, 6),
        "window_reduction_pct": round(100 * saved / window_us, 3),
        "assumption": "Only this interval shrinks. All other work stays fixed. This is a scenario.",
    }


def _duration(us: float) -> str:
    return f"{us / 1000:,.3f} ms" if us >= _MILLISECOND else f"{us:,.2f} µs"


def _gap(t: Result) -> Experiment:
    gaps = t.get("gaps") or []
    gap = gaps[0] if gaps else t.get("longest_gap") or {}
    sync, api = gap.get("sync"), gap.get("api")
    duration = gap.get("duration_us", 0)
    cost = f"{_duration(t['idle_us'])} without recorded GPU work."
    title, kind = "Trace the next launch", "gaps"
    change = "Check the CPU work and dependencies immediately before the next GPU event."
    if api and api["end_us"] <= gap["start_us"]:
        title = "Check stream dependencies"
        cost = f"The next launch was submitted before the {_duration(duration)} gap."
        change = "Inspect event waits and other GPU users before changing the launch loop."
    elif sync and sync["overlap_us"] >= duration * _HALF:
        title, kind = "Check the host synchronization", "synchronization"
        cost = f"{sync['name']} overlaps {_duration(sync['overlap_us'])} of the longest gap."
        change = (
            "Move the wait to the first consumer that needs the result, preserving dependencies."
        )
    elif api and api["start_us"] > gap["start_us"] + duration * _HALF:
        title, kind = "Submit work earlier", "late_launch"
        delay = _duration(api["start_us"] - gap["start_us"])
        cost = f"The CPU entered {api['name']} {delay} into the longest gap."
        change = "Prepare the next batch in parallel and move host reads out of the launch loop."
    return Experiment(
        kind, title, cost, change, "gaps", target_us=t["idle_us"], target="recorded gaps"
    )


def has_outlier(row: Result) -> bool:
    """Require enough samples and an unusually slow call that dominates the total."""
    maximum = row.get("max_ns") or 0
    return bool(
        row["calls"] >= _MIN_SAMPLES
        and bool(row.get("med_ns"))
        and maximum >= _OUTLIER_FACTOR * row["med_ns"]
        and maximum > row["total_ns"] * _HALF
    )


def _kernel_time(row: Result, t: Result) -> float:
    """Use wall time covered by the kernel when comparing it with elapsed gaps."""
    summed = row["total_ns"] / 1000
    return float(row.get("active_us", min(summed, t.get("kernel_us", summed))))


def _kernel_change(top: Result) -> str:
    category = kernel_category(top["name"])
    if category == "matmul":
        if "gemv" in top["name"].lower():
            return (
                "Group independent matrix-vector calls by shape. Test batching "
                "so one matrix multiply can reuse the weights."
            )
        return (
            "Group calls by matrix shape. Compare tile sizes at the same precision "
            "and check for a separate bias or activation pass."
        )
    if (
        category == "attention"
        or "attn" in top["name"].lower()
        or "attention" in top["name"].lower()
    ):
        return (
            "Compare attention backends at the same head size, cache layout and sequence lengths."
        )
    return {
        "normalization": "Test one reduction pass. Keep the same precision and epsilon.",
        "pointwise": "Check consumers before combining pointwise passes into a single write.",
    }.get(category, "Compare memory traffic and compute use for this symbol in Nsight Compute.")


def kernel_experiment(row: Result, t: Result) -> Experiment:
    """Choose a test from the observed symbol, duration distribution and optional timeline."""
    label = row["label"]
    total = row["total_ns"] / 1000
    streams = t.get("patterns", {}).get("streams", [])
    budget = (
        total
        if len(streams) == 1 and total <= t.get("kernel_us", 0) and total == _kernel_time(row, t)
        else None
    )
    if kernel_category(row["name"]) == "communication":
        return Experiment(
            "communication",
            "Measure communication overlap",
            f"{label} accounts for {row['time_pct']:.1f}% of summed kernel time.",
            "Use a Systems timeline to identify collectives running outside computation.",
            "kernels",
        )
    if has_outlier(row):
        return Experiment(
            "outlier",
            "Isolate the long launch",
            f"One {label} call took {_duration(row['max_ns'] / 1000)} "
            f"against a median of {_duration(row['med_ns'] / 1000)}.",
            "Repeat on an idle GPU and compare the same launch before rewriting this kernel.",
            "kernels",
            "Check whether the outlier recurs at the same input shape.",
        )
    return Experiment(
        "kernel",
        f"Target {label}",
        f"{label} accounts for {row['time_pct']:.1f}% of summed kernel time.",
        _kernel_change(row),
        "kernels",
        target_us=budget,
        target=label if budget else None,
    )


def _replay(t: Result, patterns: Result) -> Experiment | None:
    short = patterns.get("short_kernels", {})
    sequences = patterns.get("repeated_sequences", [])
    seq = next((s for s in sequences if s["repeats"] >= _MIN_REPEATS), None)
    if (
        seq is None
        or short.get("calls", 0) < t["event_count"] * _SHORT_SHARE
        or seq["total_us"] < _MATERIAL_SHARE * short["total_us"]
    ):
        return None
    evidence = (
        f"A sequence of {len(seq['kernels'])} short kernels repeats "
        f"{'at least ' if patterns.get('sequence_limit_reached') else ''}{seq['repeats']} times."
    )
    if seq.get("graph_nodes"):
        return None
    return Experiment(
        "replay",
        "Test CUDA Graph replay",
        evidence,
        "Capture the repeated step once and replay it with fixed shapes and stable buffers.",
        "patterns",
        "Check outputs on changing inputs and time eager versus replay without profiling.",
        target_us=t["idle_us"] or None,
        target="recorded gaps" if t["idle_us"] else None,
    )


def _systems(data: Result, t: Result) -> Analysis:
    span = t["end_us"] - t["start_us"]
    patterns = t.get("patterns", {})
    options: list[tuple[float, Experiment]] = []
    rows = data["kernels"]
    if "exposed_communication_us" in patterns:
        rows = (r for r in rows if kernel_category(r["name"]) != "communication")
    first = max(rows, key=lambda r: _kernel_time(r, t), default=None)
    cost = _kernel_time(first, t) if first else 0
    threshold = min(cost, span * _MATERIAL_SHARE)
    if first:
        options.append((cost, kernel_experiment(first, t)))
    if t["idle_us"] > 0 and t["idle_us"] >= threshold:
        options.append((t["idle_us"], _gap(t)))
    for key, title, change in (
        (
            "copy",
            "Overlap transfers with compute",
            "Check which copies are independent of the next kernel before changing streams.",
        ),
        (
            "communication",
            "Overlap communication with compute",
            "Start independent collectives earlier and test a second bucket size.",
        ),
    ):
        exposed = patterns.get(f"exposed_{key}_us", 0)
        if exposed and exposed >= threshold:
            options.append(
                (
                    exposed,
                    Experiment(
                        key,
                        title,
                        f"{_duration(exposed)} of {key} activity did not overlap computation.",
                        change,
                        "patterns",
                        target_us=exposed,
                        target=key.capitalize() + " without compute",
                    ),
                )
            )
    pipeline = pipeline_experiments(data)
    _prioritize_transfers(options, pipeline, span)
    options.sort(key=lambda item: -item[0])
    ranked = [experiment for _, experiment in options]
    focus = "kernel"
    if ranked and ranked[0].view == "gaps":
        focus = "gap"
    elif ranked and ranked[0].view == "patterns":
        focus = ranked[0].kind
    ranked = _with_replay(ranked, t)
    _rank_fusion(ranked, first, t, pipeline)
    return Analysis(first, focus, ranked, pipeline)


def _prioritize_transfers(
    options: list[tuple[float, Experiment]], pipeline: list[Experiment], span: float
) -> None:
    """Rank transfer directions by measured coverage. Only model their exclusive time."""
    copies = [item for item in pipeline if item.kind in ("preprocess", "postprocess")]
    if not copies:
        return
    best = max(copies, key=lambda x: (x.measurements or {}).get("exposed_us", 0))
    us = (best.measurements or {}).get("exposed_us", 0)
    exclusive = (best.measurements or {}).get("exclusive_us")
    for i, (cost, work) in enumerate(options):
        if work.kind != "copy" or not cost * _HALF < us <= cost:
            continue
        options[i] = (
            us,
            replace(
                best,
                kind="copy",
                view="patterns",
                target_us=exclusive or None,
                target="isolated " + " → ".join(best.operations) + " transfers"
                if exclusive
                else None,
            ),
        )
        for other in copies:
            outside = (other.measurements or {}).get("exclusive_us", 0)
            if other is not best and outside >= span * _MATERIAL_SHARE:
                options.append((outside, other))
        return


def _rank_fusion(
    ranked: list[Experiment], first: Result | None, t: Result, pipeline: list[Experiment]
) -> None:
    fusion = next((item for item in pipeline if item.kind == "fusion"), None)
    if not fusion:
        return
    if not ranked:
        ranked.append(fusion)
        return
    seq = t["patterns"]["fusion_candidates"][0]
    # A long matmul is not time spent running its activation.
    if seq.get("epilogue_us", seq["total_us"]) < _MATERIAL_SHARE * t["duration_us"]:
        ranked.append(fusion)
        return
    leading = bool(first and ranked[0].kind == "kernel" and first["name"] in seq["kernels"])
    short_gaps = (
        ranked[0].kind == "gaps"
        and seq.get("graph_nodes")
        and (t.get("longest_gap") or {}).get("duration_us", 0) < t["duration_us"] * _MATERIAL_SHARE
    )
    ranked.insert(0 if leading or short_gaps else 1, fusion)


def _with_replay(ranked: list[Experiment], t: Result) -> list[Experiment]:
    patterns = t.get("patterns", {})
    graph = _replay(t, patterns)
    if graph is None:
        return ranked
    span = t["end_us"] - t["start_us"]
    long_gap = (t.get("longest_gap") or {}).get("duration_us", 0) >= span * _MATERIAL_SHARE
    prefer = (
        not long_gap
        and (not ranked or ranked[0].kind in ("kernel", "gaps"))
        and patterns["short_kernels"]["time_pct"] >= 100 * _SHORT_SHARE
    )
    if any(item.view == "gaps" for item in ranked):
        if prefer:
            ranked = [item for item in ranked if item.view != "gaps"]
        else:
            graph = replace(graph, target_us=None, target=None)
    ranked.insert(0 if prefer else 1, graph)
    return ranked


def analyze(data: Result) -> Analysis:
    """Rank comparable GPU intervals when present, otherwise use the timing table."""
    if t := data.get("timeline"):
        return _systems(data, t)
    first = data["kernels"][0]
    choices = (
        compute_experiments(data["kernels"])
        if data["tool"] == "ncu"
        else [kernel_experiment(first, {})]
    )
    return Analysis(first, "kernel", choices, [])


def analysis_page(data: Result, view: str, offset: int, limit: int, reduction_pct: float) -> Result:
    """Return bounded evidence for a selected experiment, gap or pattern."""
    timeline = data.get("timeline", {})
    result = {"tool": data["tool"], "source": data["source"], "view": view, "offset": offset}
    if view == "pipeline":
        if not timeline or not timeline.get("patterns"):
            msg = "Pipeline analysis needs a Systems SQLite or native trace."
            raise ValueError(msg)
        rows = [item.public() for item in pipeline_experiments(data)]
    elif view == "opportunities":
        if type(reduction_pct) not in (int, float) or not 0 <= reduction_pct <= _FULL:
            msg = "Choose a finite reduction_pct between 0 and 100."
            raise ValueError(msg)
        rows = analyze(data).opportunities()
        window = timeline.get("duration_us", 0)
        for row in rows:
            if (projection := _scenario(row, window, reduction_pct)) is not None:
                row["scenario"] = projection
    elif not timeline:
        msg = "Gap and pattern analysis require a Systems SQLite or native trace."
        raise ValueError(msg)
    elif view == "gaps":
        rows = timeline.get("gaps", [])
        result["host"] = timeline.get("host", {})
        result["idle_us"] = timeline["idle_us"]
    else:
        p = timeline.get("patterns")
        if not p:
            msg = "Use a Systems SQLite or native trace to analyze repeated sequences."
            raise ValueError(msg)
        rows = p["repeated_sequences"]
        result["breakdown"] = {
            k: v for k, v in p.items() if k not in ("repeated_sequences", "streams")
        }
        result["breakdown"]["stream_count"] = len(p["streams"])
        result["breakdown"]["streams"] = p["streams"][:10]
    end = offset + limit
    result.update(matched=len(rows), next_offset=end if end < len(rows) else None)
    result[view] = rows[offset:end]
    return result
