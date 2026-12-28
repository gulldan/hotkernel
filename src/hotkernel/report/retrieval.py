"""Check saved retrieval decisions before displaying recommendations."""

from __future__ import annotations

from typing import Any

from hotkernel.results import nonnegative
from hotkernel.retrieval.metrics import objections
from hotkernel.serving.plan import ENGINES

Result = dict[str, Any]


def _require(ok: bool) -> None:  # noqa: FBT001 -- predicate assertion
    if not ok:
        msg = "Inconsistent optimize_retrieval result. Re-export the complete measurement."
        raise ValueError(msg)


def _count(n: object) -> bool:
    return type(n) is int and n >= 0


def _row(row: Result, size: int, repeats: int) -> None:
    _require(_count(size) and size > 0 and row["questions"] == size)
    for key in ("exact", "covered"):
        _require(_count(row[key]) and row[key] <= size)
    _require(nonnegative(row["f1"]) and row["exact"] / size <= row["f1"] <= 1)
    _require(isinstance(row["stable"], bool) and _count(row["incomplete"]))
    for key in ("context", "fragments"):
        _require(_count(row["policy"][key]) and row["policy"][key] > 0)
    for key in ("p50_ms", "p95_ms", "requests_per_second"):
        _require(nonnegative(row[key]) and row[key] > 0)
    _require(row["p95_ms"] >= row["p50_ms"])
    _require(len(row["pass_rates"]) == repeats)
    _require(all(nonnegative(v) and v > 0 for v in row["pass_rates"]))
    for key in ("fragments_p50", "tokens_p50"):
        _require(nonnegative(row[key]))
    for key in ("prepare_ms", "ttft_ms", "gpu_ms"):
        _require(row[key] is None or nonnegative(row[key]))


def _paired(data: Result, name: str, engine: str) -> None:
    pair = data["comparisons"][name][engine]
    base, row = data["check"][engine], data["check"][name]
    _require(pair["issues"] == objections(row, base))
    _require(_count(pair["gained"]) and _count(pair["lost"]))
    _require(pair["gained"] <= base["questions"] - base["exact"])
    _require(pair["lost"] <= base["exact"])
    _require(pair["gained"] - pair["lost"] == row["exact"] - base["exact"])


def validate_retrieval(data: Result) -> None:
    """Only show a confirmation supported by both stages and every named control."""
    _require(isinstance(data["model"], str) and bool(data["model"]))
    _require(data["reader"] is None or isinstance(data["reader"], str))
    if data.get("reader_margin") is not None:
        _require(bool(data["reader"]) and nonnegative(data["reader_margin"]))
    versions = data["versions"]
    _require(isinstance(versions, dict) and bool(versions) and set(versions) <= set(ENGINES))
    _require(all(isinstance(v, str) for v in versions.values()))
    _require(_count(data["concurrency"]) and data["concurrency"] > 0)
    _require(_count(data["repeats"]) and data["repeats"] > 1)
    names = set(versions) | {e + "_tuned" for e in versions}
    if data["reader"]:
        names |= {"reader", *(e + "_guided" for e in versions)}
    for stage in ("tune", "check"):
        _require(set(data[stage]) == names and nonnegative(data["index_ms"][stage]))
        size = data[stage][next(iter(versions))]["questions"]
        for row in data[stage].values():
            _row(row, size, data["repeats"])
    for engine in set(versions) | ({"reader"} if data["reader"] else set()):
        rows = data["trials"][engine]
        method = engine if engine == "reader" else engine + "_tuned"
        _require(data["tune"][method] in rows)
        for item in rows:
            _row(item, data["tune"][method]["questions"], data["repeats"])
    _check_pairs(data, set(versions), names)
    winner = data["finalist"]
    _require(winner is None or winner in names - set(versions))
    if winner:
        _require(all(not objections(data["tune"][winner], data["tune"][e]) for e in versions))
    passed = winner is not None and all(
        not data["comparisons"][winner][engine]["issues"] for engine in versions
    )
    _require(data["selected"] == (winner if passed else None))
    _require(data["status"] == ("confirmed" if passed else "keep_baseline"))


def _check_pairs(data: Result, versions: set[str], names: set[str]) -> None:
    for engine in versions:
        base = data["tune"][engine]["policy"]
        _require(base == {"context": data["max_model_len"], "fragments": 3})
        _require(base == data["check"][engine]["policy"])
    for name in names - versions:
        _require(data["check"][name]["policy"] == data["tune"][name]["policy"])
        for engine in versions:
            _paired(data, name, engine)
