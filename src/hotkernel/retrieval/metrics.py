"""Rank only tuning results and compare the locked policies on unseen questions."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from statistics import mean, median, quantiles
from typing import TYPE_CHECKING, Any

from hotkernel.retrieval.context import Policy, words

if TYPE_CHECKING:
    from hotkernel.retrieval.context import Question

Result = dict[str, Any]


@dataclass
class Evaluation:
    """Preserve paired exact-match outcomes privately until reporting aggregate changes."""

    stats: Result
    correct: list[bool]
    answers: list[str] = field(default_factory=list)
    evidence: list[list[str]] = field(default_factory=list)
    delays: list[float] = field(default_factory=list)
    seconds: float = 0

    @property
    def policy(self) -> Policy:
        """Recover the input bounds, never the observed median lengths."""
        return Policy(**self.stats["policy"])


def _contains(texts: list[str], answers: list[str]) -> bool:
    candidates = [" " + " ".join(words(t)) + " " for t in texts]
    return any(" " + " ".join(words(a)) + " " in t for a in answers for t in candidates)


def evaluate(  # noqa: PLR0913 -- inputs are paired by question order
    policy: Policy,
    cases: list[Question],
    answers: list[list[str]],
    evidence: list[list[str]],
    tokens: list[int],
    *,
    latency: list[float],
    seconds: float,
    stable: bool,
    limits: int = 0,
) -> Evaluation:
    """Count each question once. Repeats measure variability, not sample size."""
    scores = [case.score(text) for case, text in zip(cases, answers[0], strict=True)]
    correct = [ok for ok, _ in scores]
    stats = {
        "policy": asdict(policy),
        "questions": len(cases),
        "exact": sum(correct),
        "f1": mean(f for _, f in scores),
        "covered": sum(
            _contains(parts, case.answers) for parts, case in zip(evidence, cases, strict=True)
        ),
        "tokens_p50": median(tokens),
        "fragments_p50": median(map(len, evidence)),
        "p50_ms": median(latency),
        "p95_ms": quantiles(latency, n=20, method="inclusive")[-1],
        "requests_per_second": len(latency) / seconds,
        "stable": stable and all(row == answers[0] for row in answers),
        "incomplete": limits + sum(not s.strip() for row in answers for s in row),
    }
    return Evaluation(stats, correct)


def objections(row: Result, base: Result) -> list[str]:
    """Reject regressions independently for answer quality, speed and repeatability."""
    issues = []
    if not row["stable"] or not base["stable"]:
        issues.append("Responses varied")
    if row["incomplete"]:
        issues.append("Empty or truncated answers")
    if row["exact"] < base["exact"] or row["f1"] < base["f1"]:
        issues.append("Lower answer quality")
    if row["p50_ms"] > base["p50_ms"] or row["p95_ms"] > base["p95_ms"]:
        issues.append("Higher median or P95 latency")
    if row["requests_per_second"] < base["requests_per_second"]:
        issues.append("Lower throughput")
    if row["exact"] == base["exact"] and row["requests_per_second"] == base["requests_per_second"]:
        issues.append("No measured gain")
    return issues


def rank(result: Evaluation) -> tuple[int, float, float]:
    """Use the same objective for policy selection and the overall finalist."""
    stats = result.stats
    return int(stats["exact"]), float(stats["f1"]), float(stats["requests_per_second"])


def choose(rows: list[Evaluation], references: list[Evaluation]) -> Evaluation:
    """Select once per backend, preferring quality before throughput."""
    valid = [r for r in rows if r.stats["stable"] and not r.stats["incomplete"]]
    eligible = [r for r in valid if all(not objections(r.stats, ref.stats) for ref in references)]
    return max(eligible or valid or rows, key=rank)


def compare(candidate: Evaluation, baseline: Evaluation) -> Result:
    """Show both corrected and newly missed answers."""
    pairs = list(zip(baseline.correct, candidate.correct, strict=True))
    return {
        "gained": pairs.count((False, True)),
        "lost": pairs.count((True, False)),
        "issues": objections(candidate.stats, baseline.stats),
    }
