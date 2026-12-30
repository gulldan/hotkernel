"""Check target-side draft decisions separately from proposed or client-visible tokens."""

from typing import Any

_FIELDS = {"steps", "sampled_rows", "verified_slots", "accepted", "accepted_pairs"}
_PAIR = 2


def _limits(settings: dict[str, Any]) -> tuple[int, int]:
    extra = settings.get("additional_config")
    if not isinstance(extra, dict) or extra.get("hotkernel_lookahead") is not True:
        msg = "Unexpected draft counters without lookahead."
        raise ValueError(msg)
    spec = settings.get("speculative_config")
    depth = spec.get("num_speculative_tokens") if isinstance(spec, dict) else None
    concurrency = settings.get("max_num_seqs")
    if (
        type(depth) is not int
        or depth not in (1, _PAIR)
        or type(concurrency) is not int
        or concurrency < 1
    ):
        msg = "Invalid draft verification counters for configured depth or concurrency."
        raise ValueError(msg)
    return depth, concurrency


def _checked(counts: object, depth: int, concurrency: int) -> dict[str, int]:
    if (
        not isinstance(counts, dict)
        or counts.keys() != _FIELDS
        or any(type(n) is not int or n < 0 for n in counts.values())
    ):
        msg = "Invalid draft verification counters."
        raise ValueError(msg)
    rows = counts["sampled_rows"]
    accepted = counts["accepted"]
    pairs = counts["accepted_pairs"]
    if (
        not 0 < rows <= counts["steps"] * concurrency
        or not accepted <= counts["verified_slots"] <= depth * rows
        or accepted - pairs > rows
        or pairs * _PAIR > accepted
        or (depth < _PAIR and pairs)
    ):
        msg = "Draft decisions exceed the verified positions or active request budget."
        raise ValueError(msg)
    return {key: int(counts[key]) for key in counts}


def check_passes(raw: dict[str, Any], settings: dict[str, Any]) -> None:
    """Require totals over timed passes, excluding warmup and counter snapshots."""
    runtime = raw["runtime"]
    runs = raw["runs"]
    if "draft_counts" not in runtime and not any("draft_counts" in run for run in runs):
        return
    depth, concurrency = _limits(settings)
    totals = _checked(runtime.get("draft_counts"), depth, concurrency)
    parts = [_checked(run.get("draft_counts"), depth, concurrency) for run in runs]
    for run, part in zip(runs, parts, strict=True):
        lengths = [len(sample["ids"]) for sample in run["samples"]]
        _check_coverage(part, depth, run.get("lookahead_proposals"), len(lengths), sum(lengths))
        if max(lengths, default=0) > (depth + 1) * part["steps"]:
            msg = "Draft evidence cannot account for all emitted tokens in one response."
            raise ValueError(msg)
    proposals = runtime.get("projections", {}).get("lookahead_proposals")
    if (
        not parts
        or type(proposals) is not int
        or sum(run["lookahead_proposals"] for run in runs) != proposals
        or totals != {k: sum(p[k] for p in parts) for k in _FIELDS}
    ):
        msg = "Inconsistent draft counters across timed passes."
        raise ValueError(msg)


def _check_coverage(
    part: dict[str, int], depth: int, proposals: object, requests: int, emitted: int
) -> None:
    if type(proposals) is not int or not 0 <= proposals <= depth * part["sampled_rows"]:
        msg = "Inconsistent number of lookahead proposals."
        raise ValueError(msg)
    if requests > part["sampled_rows"] or part["accepted"] + part["sampled_rows"] < emitted:
        msg = "Draft evidence cannot account for all emitted tokens."
        raise ValueError(msg)


def acceptance(
    settings: dict[str, Any],
    counts: object,
    *,
    metrics: dict[str, Any] | None = None,
    proposals: object = None,
) -> dict[str, int | float]:
    """Return prefix counts before client-side stops and the mean across GPU steps."""
    depth, concurrency = _limits(settings)
    values = _checked(counts, depth, concurrency)
    if metrics is not None:
        # Saved output lengths omit the end token on responses that stopped early.
        emitted = metrics["output_tokens"] + metrics["total"] - metrics["limit_hits"]
        _check_coverage(values, depth, proposals, metrics["total"], emitted)
    return {
        **values,
        "accepted_first": values["accepted"] - values["accepted_pairs"],
        "accepted_per_step": values["accepted"] / values["steps"],
    }
