"""Bound prefix reuse before loading a model. No tokenizer or device assumptions."""

from __future__ import annotations

from itertools import pairwise
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from hotkernel.serving.plan import Workload

DEFAULT_BLOCKS = (1, 16, 32, 64, 128, 256, 512, 1024)
MAX_BLOCKS = 32


def _common(left: list[int], right: list[int]) -> int:
    for i, (a, b) in enumerate(zip(left, right, strict=False)):
        if a != b:
            return i
    return min(len(left), len(right))


def overlaps(queries: list[dict[str, Any]]) -> tuple[int, ...]:
    """Count each distinct prefix once per scope without building a token trie.

    Equal prefixes are contiguous in lexicographic order. A prefix shared by n
    queries contributes exactly n-1 adjacent matches, regardless of arrival order.
    """
    ordered = sorted((q.get("scope", ""), q["prompt"]) for q in queries)
    return tuple(_common(left, right) for (a, left), (b, right) in pairwise(ordered) if a == b)


def prefix_budget(
    data: Workload, sizes: list[int] | None = None, reported: tuple[int, ...] = ()
) -> dict[str, Any]:
    """Count whole prompt blocks available under ideal cold-start, no-eviction reuse."""
    grid = list(DEFAULT_BLOCKS) if sizes is None else sizes
    if (
        not isinstance(grid, list)
        or not 1 <= len(grid) <= MAX_BLOCKS
        or any(type(b) is not int or b <= 0 for b in (*grid, *reported))
    ):
        msg = "Use 1-32 positive integer block sizes in tokens."
        raise ValueError(msg)
    sizes_to_measure = sorted({1, *grid, *reported})
    return {
        "input_tokens": sum(data.lengths.values()),
        "max_shared_tokens": max(data.overlap, default=0),
        "scopes": data.scopes,
        "blocks": [
            {"size": size, "tokens": sum(n // size * size for n in data.overlap)}
            for size in sizes_to_measure
        ],
    }
