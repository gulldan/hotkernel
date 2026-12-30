"""Check measured target decisions independently of the CUDA worker."""

from typing import Any

import pytest

from hotkernel.serving.acceptance import acceptance, check_passes

Record = dict[str, Any]
_COUNTS = {
    "steps": 3,
    "sampled_rows": 5,
    "verified_slots": 6,
    "accepted": 3,
    "accepted_pairs": 1,
}


def _settings(depth: int = 2) -> Record:
    return {
        "max_num_seqs": 2,
        "additional_config": {"hotkernel_lookahead": True},
        "speculative_config": {"num_speculative_tokens": depth},
    }


def _launch() -> Record:
    return {
        "runtime": {
            "projections": {"lookahead_proposals": 2},
            "draft_counts": {k: 2 * n for k, n in _COUNTS.items()},
        },
        "runs": [
            {
                "draft_counts": _COUNTS.copy(),
                "lookahead_proposals": offered,
                "samples": [{"ids": [1, 2, 3, 4]}, {"ids": [5, 6, 7, 8]}],
            }
            for offered in (0, 2)
        ],
    }


@pytest.mark.parametrize("depth", [1, 2])
def test_full_acceptance_at_the_active_row_limit(depth: int) -> None:
    counts = _COUNTS | {
        "sampled_rows": 6,
        "verified_slots": 6 * depth,
        "accepted": 6 * depth,
        "accepted_pairs": 6 if depth == 2 else 0,
    }
    assert acceptance(_settings(depth), counts) == counts | {
        "accepted_first": 6,
        "accepted_per_step": 2 * depth,
    }


def test_mean_includes_prefill_steps_and_rejected_drafts() -> None:
    counts = _COUNTS | {"steps": 7, "verified_slots": 9}
    assert acceptance(_settings(), counts) == counts | {
        "accepted_first": 2,
        "accepted_per_step": 3 / 7,
    }
    rejected = counts | {"accepted": 0, "accepted_pairs": 0}
    assert acceptance(_settings(), rejected)["accepted_per_step"] == 0


@pytest.mark.parametrize(
    "counts",
    [
        None,
        {},
        _COUNTS | {"invalid": 0},
        _COUNTS | {"sampled_rows": -1},
        _COUNTS | {"accepted_pairs": True},
        _COUNTS | {"steps": 3.0},
        _COUNTS | {"verified_slots": "6"},
    ],
)
def test_reject_invalid_counter_layout_or_type(counts: object) -> None:
    with pytest.raises(ValueError, match="Invalid draft verification counters"):
        acceptance(_settings(), counts)


@pytest.mark.parametrize("bad", [True, 2.0, 0, -1, 3])
def test_reject_unsupported_decoder_depth(bad: object) -> None:
    settings = _settings()
    settings["speculative_config"]["num_speculative_tokens"] = bad
    with pytest.raises(ValueError, match="Invalid draft verification counters"):
        acceptance(settings, _COUNTS)


@pytest.mark.parametrize("bad", [True, 2.0, 0, -1])
def test_reject_invalid_concurrency(bad: object) -> None:
    with pytest.raises(ValueError, match="Invalid draft verification counters"):
        acceptance(_settings() | {"max_num_seqs": bad}, _COUNTS)


@pytest.mark.parametrize("key", ["max_num_seqs", "speculative_config", "num_speculative_tokens"])
def test_missing_draft_limits_fail_validation(key: str) -> None:
    settings = _settings()
    if key == "num_speculative_tokens":
        del settings["speculative_config"][key]
    else:
        del settings[key]
    with pytest.raises(ValueError, match="Invalid draft"):
        acceptance(settings, _COUNTS)
    with pytest.raises(ValueError, match="Invalid draft"):
        check_passes(_launch(), settings)


def test_saved_totals_include_stop_tokens_but_allow_truncated_prefixes() -> None:
    metrics = {"total": 2, "output_tokens": 7, "limit_hits": 1}
    acceptance(_settings(), _COUNTS, metrics=metrics, proposals=10)
    acceptance(_settings(), _COUNTS, metrics=metrics | {"output_tokens": 6}, proposals=1)
    with pytest.raises(ValueError, match="emitted tokens"):
        acceptance(_settings(), _COUNTS, metrics=metrics | {"limit_hits": 0}, proposals=1)
    too_many = {"total": 6, "output_tokens": 1, "limit_hits": 0}
    with pytest.raises(ValueError, match="emitted tokens"):
        acceptance(_settings(), _COUNTS, metrics=too_many, proposals=1)
    with pytest.raises(ValueError, match="lookahead proposals"):
        acceptance(_settings(), _COUNTS, metrics=metrics, proposals=11)


@pytest.mark.parametrize(
    ("depth", "changes"),
    [
        (2, {"steps": 0}),
        (2, {"sampled_rows": 0, "verified_slots": 0, "accepted": 0, "accepted_pairs": 0}),
        (2, {"sampled_rows": 7}),
        (2, {"verified_slots": 11}),
        (2, {"verified_slots": 2}),
        (2, {"accepted": 6, "accepted_pairs": 0}),
        (2, {"accepted_pairs": 2}),
        (1, {"verified_slots": 5}),
    ],
)
def test_reject_impossible_draft_decisions(depth: int, changes: dict[str, int]) -> None:
    with pytest.raises(ValueError, match="Draft decisions"):
        acceptance(_settings(depth), _COUNTS | changes)


def test_optional_counters_must_be_complete_and_require_lookahead() -> None:
    check_passes({"runs": [{}], "runtime": {}}, {})
    with pytest.raises(ValueError, match="without lookahead"):
        check_passes(_launch(), {})
    raw = _launch()
    del raw["runs"][1]["draft_counts"]
    with pytest.raises(ValueError, match="Invalid draft"):
        check_passes(raw, _settings())
    del raw["runtime"]["draft_counts"]
    with pytest.raises(ValueError, match="Invalid draft"):
        check_passes(raw, _settings())


def test_validate_emission_per_pass_before_pooling() -> None:
    raw = _launch()
    # The scheduler can stop before returning the entire verified prefix.
    raw["runs"][0]["samples"][0]["ids"].pop()
    check_passes(raw, _settings())
    raw["runs"][1]["samples"][0]["ids"].append(9)
    with pytest.raises(ValueError, match="emitted tokens"):
        check_passes(raw, _settings())


def test_reject_more_responses_than_sampled_rows() -> None:
    raw = _launch()
    raw["runs"][0]["samples"] = [{"ids": [1]} for _ in range(6)]
    with pytest.raises(ValueError, match="emitted tokens"):
        check_passes(raw, _settings())


def test_reject_one_response_longer_than_the_step_budget() -> None:
    raw = _launch()
    for part in (raw["runs"][0], raw["runtime"]):
        part["draft_counts"]["accepted"] += 2
    raw["runs"][0]["samples"] = [{"ids": [1] * 10}]
    with pytest.raises(ValueError, match="emitted tokens"):
        check_passes(raw, _settings())


@pytest.mark.parametrize("key", sorted(_COUNTS))
def test_reject_warmup_in_any_launch_counter(key: str) -> None:
    raw = _launch()
    raw["runtime"]["draft_counts"][key] += 1
    with pytest.raises(ValueError, match="Inconsistent draft counters"):
        check_passes(raw, _settings())


@pytest.mark.parametrize("bad", [None, False, -1, 0.0])
def test_reject_invalid_proposal_deltas(bad: object) -> None:
    raw = _launch()
    raw["runs"][0]["lookahead_proposals"] = bad
    with pytest.raises(ValueError, match="number of lookahead proposals"):
        check_passes(raw, _settings())


def test_check_proposal_budget_for_each_pass_even_if_the_total_matches() -> None:
    raw = _launch()
    raw["runs"][0]["lookahead_proposals"] = 11
    raw["runtime"]["projections"]["lookahead_proposals"] = 13
    with pytest.raises(ValueError, match="number of lookahead proposals"):
        check_passes(raw, _settings())


@pytest.mark.parametrize("bad", [True, 1.0, 2])
def test_reject_mistyped_or_wrong_proposal_totals(bad: object) -> None:
    raw = _launch()
    raw["runs"][1]["lookahead_proposals"] = 1
    raw["runtime"]["projections"]["lookahead_proposals"] = bad
    with pytest.raises(ValueError, match="Inconsistent draft counters"):
        check_passes(raw, _settings())
