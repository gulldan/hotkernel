"""Parameter expansion and adaptive CPU trial selection."""

from __future__ import annotations

import shlex
from itertools import product

import pytest

from hotkernel.cpu.space import Space


def test_quoted_fields_and_binary_list() -> None:
    binaries = ["stock", "semi; colon {case}", "c'andidate"]
    space = Space("./bin/{mode} --input={case}", {"mode": binaries})
    binaries.clear()
    params = space.baseline
    assert params == {"mode": "stock"}
    assert space.size == 3
    first = space.next([])
    assert first == {"mode": "semi; colon {case}"}
    case = "real file '\n$HOME *"
    assert shlex.split(space.render(first, case)) == ["./bin/semi; colon {case}", "--input=" + case]
    assert space.next([(first, None)]) == {"mode": "c'andidate"}
    params.clear()
    assert space.baseline == {"mode": "stock"}


def test_adaptive_neighbors() -> None:
    space = Space("bench -t{t} {impl} {case}", {"t": ["2", "4"], "impl": ["x", "y"]})
    first = space.next([])
    assert first == {"t": "4", "impl": "x"}
    assert space.next([(first, 1.1)]) == {"t": "4", "impl": "y"}
    for score in (None, 0.85, 1.0):
        assert space.next([(first, score)]) == {"t": "2", "impl": "y"}


def test_failure_fallback_visits_cartesian_product_once() -> None:
    options = {"a": ["A", "B", "C"], "b": ["2", "3"], "c": ["4", "5"]}
    space = Space("run {a}-{b} {c} {case}", options)
    history: list[tuple[dict[str, str], float | None]] = []
    while (point := space.next(history)) is not None:
        assert point != space.baseline
        assert point not in [visited for visited, _ in history]
        history.append((point, None))
    points = [space.baseline, *(point for point, _ in history)]
    assert {tuple(point.values()) for point in points} == set(product(*options.values()))
    assert len(points) == space.size


@pytest.mark.parametrize(
    "command",
    [
        "",
        "'' {mode} {case}",
        "run {case}",
        "run {mode}",
        "run {mode} {oops} {case}",
        "run {mode} {mode.foo} {case}",
        "run {mode} {mode[0]} {case}",
        "run {mode} {mode!r} {case}",
        "run {mode} {mode:100} {case}",
        "run {mode}{case}",
        "run {{mode}} {case}",
        "run {mode} {case} '",
        "run {mode} {case}\0",
    ],
)
def test_bad_template(command: str) -> None:
    with pytest.raises(ValueError, match=r"command|field|case|quotation"):
        Space(command, {"mode": ["a", "b"]})


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"mode": []},
        {"mode": ["a"]},
        {"mode": ["a", "a"]},
        {"mode": ["a", " "]},
        {"mode": ["a", "b\0"]},
        {"case": ["a", "b"]},
        {"bad.key": ["a", "b"]},
        {"mode": list(map(str, range(4097)))},
    ],
)
def test_bad_options(options: dict[str, list[str]]) -> None:
    with pytest.raises(ValueError, match=r"parameter|option|combination|strings"):
        Space("run {mode} {case}", options)


def test_reject_ambiguous_combinations() -> None:
    with pytest.raises(ValueError, match="identical"):
        Space("run {a}{b} {case}", {"a": ["x", "xy"], "b": ["yz", "z"]})


def test_reject_unregistered_values() -> None:
    space = Space("run {a} {case}", {"a": ["x", "y"]})
    for params in ({"a": "z"}, {"a": "y", "case": "other"}):
        with pytest.raises(ValueError, match="declared option"):
            space.render(params, "example")
    with pytest.raises(ValueError, match="declared option"):
        space.render(space.baseline, "")
