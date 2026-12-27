"""Shared optimization experiments for Systems and Compute profiles."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

Result = dict[str, Any]
_DEFAULT_CHECK = "Check identical outputs and compare paired step times without profiling."


@dataclass(frozen=True)
class Experiment:
    """A measured observation, a proposed change and a way to test it."""

    kind: str
    title: str
    evidence: str
    change: str
    view: str
    verify: str = _DEFAULT_CHECK
    target_us: float | None = None
    target: str | None = None
    operations: tuple[str, ...] = ()
    measurements: Result | None = None

    def public(self) -> Result:
        """Retain the original experiment schema when no pipeline evidence is present."""
        row = asdict(self)
        if self.operations:
            row["operations"] = list(self.operations)
        else:
            del row["operations"]
        if self.measurements is None:
            del row["measurements"]
        return row
