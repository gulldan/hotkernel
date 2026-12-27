"""A bounded, deterministic search over command arguments, without a shell."""

from __future__ import annotations

import re
import shlex
from itertools import product
from math import prod

_NAME = re.compile(r"[a-zA-Z_][a-zA-Z_0-9]*")
_FIELD = re.compile(r"\{([a-zA-Z_][a-zA-Z_0-9]*)\}")
_MAX_PARAMETERS = 16
_MAX_SIZE = 4096


def _text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip()) and "\0" not in value


def _choices(name: str, values: list[str]) -> list[str]:
    if not _text(name) or name == "case" or not _NAME.fullmatch(name):
        msg = f"invalid parameter name {name!r} ('case' is reserved)"
        raise ValueError(msg)
    if not isinstance(values, list) or not values or not all(map(_text, values)):
        msg = f"{name} needs a list of non-empty strings"
        raise ValueError(msg)
    if len(set(values)) != len(values):
        msg = f"duplicate options for {name}"
        raise ValueError(msg)
    return values.copy()


def _template(command: str, names: set[str]) -> list[str]:
    if not _text(command):
        msg = "expected a non-empty command"
        raise ValueError(msg)
    argv = shlex.split(command)
    fields = set()
    for arg in argv:
        rest = _FIELD.sub("", arg)
        if "{" in rest or "}" in rest:
            msg = "only simple {name} fields are allowed"
            raise ValueError(msg)
        keys = set(_FIELD.findall(arg))
        if "case" in keys and len(keys) > 1:
            msg = "keep {case} separate from tunable arguments"
            raise ValueError(msg)
        fields.update(keys)
    if not argv[0] or fields != names | {"case"}:
        msg = "command must use {case} and every declared parameter, with no other fields"
        raise ValueError(msg)
    return argv


class Space:
    """Search one-parameter changes, then fall back to the remaining Cartesian product.

    The first option of each parameter forms the baseline. Options, including numeric
    values, are strings. Declare the most promising parameter first to break ties.
    """

    def __init__(self, command: str, parameters: dict[str, list[str]]) -> None:
        """Check every combination maps to a distinct command before starting any work."""
        if not isinstance(parameters, dict) or not 1 <= len(parameters) <= _MAX_PARAMETERS:
            msg = f"expected between 1 and {_MAX_PARAMETERS} parameters"
            raise ValueError(msg)
        self._options = {name: _choices(name, values) for name, values in parameters.items()}
        self.size = prod(map(len, self._options.values()))
        if not 1 < self.size <= _MAX_SIZE:
            msg = f"expected between 2 and {_MAX_SIZE} combinations including the baseline"
            raise ValueError(msg)
        self._argv = _template(command, set(self._options))
        self._grid = [
            dict(zip(self._options, values, strict=True))
            for values in product(*self._options.values())
        ]
        if len({self.render(point, "check") for point in self._grid}) != self.size:
            msg = "different settings produce identical commands"
            raise ValueError(msg)

    @property
    def baseline(self) -> dict[str, str]:
        """Return a fresh copy of the baseline settings."""
        return self._grid[0].copy()

    def render(self, params: dict[str, str], case: str) -> str:
        """Insert literal values into already separated arguments and quote the result."""
        if (
            not _text(case)
            or params.keys() != self._options.keys()
            or any(value not in self._options[key] for key, value in params.items())
        ):
            msg = "expected a non-empty case and one declared option for every parameter"
            raise ValueError(msg)
        values = {**params, "case": case}
        return shlex.join(_FIELD.sub(lambda m: values[m[1]], arg) for arg in self._argv)

    def next(self, history: list[tuple[dict[str, str], float | None]]) -> dict[str, str] | None:
        """Prefer untried neighbors of the fastest improvement, including the baseline.

        History contains measured baseline/candidate ratios, or None for failed trials.
        Failures count as visits but never seed neighbors. Return None on exhaustion.
        """
        baseline = self.baseline
        visited = {frozenset(point.items()) for point, _ in history}
        visited.add(frozenset(baseline.items()))
        if len(visited) == self.size:
            return None
        wins = [(speed, point) for point, speed in history if speed is not None and speed > 1]
        wins.sort(key=lambda item: item[0], reverse=True)
        for _, parent in [*wins, (1.0, baseline)]:
            for key, choices in self._options.items():
                for value in choices:
                    child = {**parent, key: value}
                    if frozenset(child.items()) not in visited:
                        return child
        return next((p.copy() for p in self._grid if frozenset(p.items()) not in visited), None)
