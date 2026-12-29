"""Exercise the offline contract independently of the two bundled GPU engines."""

from __future__ import annotations

import hashlib
import itertools
import json
import sys
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock

import anyio
import pytest
from mcp import types

from hotkernel import cli, server
from hotkernel.explain import explain_result
from hotkernel.report import report_results
from hotkernel.runtime import process
from hotkernel.serving import analyze_serving
from hotkernel.serving.prefix import overlaps
from hotkernel.suggestions import suggest_optimizations

if TYPE_CHECKING:
    from pathlib import Path

Record = dict[str, Any]


def _write(path: Path, data: Record) -> str:
    path.write_text(json.dumps(data), encoding="utf-8")
    return str(path)


@pytest.fixture
def workload(tmp_path: Path) -> Path:
    """Two token sequences diverge and later meet again."""
    file = tmp_path / "workload.json"
    _write(
        file,
        {
            "eos": 7,
            "queries": [
                {"id": "private-A", "prompt": [1, 2, 3, 4, 5], "limit": 2},
                {"id": "private-B", "prompt": [1, 2, 3, 6, 5], "limit": 2},
            ],
        },
    )
    return file


def _capture(workload: Path, name: str) -> Record:
    return {
        "name": name,
        "engine": "cpu-backend",
        "version": "3.1",
        "gpu": "ARM CPU",
        "runtime": {"block_size": 3, "cache_enabled": True, "private": "omit"},
        "protocol": {
            "model": "local@rev",
            "precision": "int4",
            "order": "recorded",
            "replay": "fifo",
            "seed": 1,
            "concurrency": 2,
            "workload_sha256": hashlib.sha256(workload.read_bytes()).hexdigest(),
        },
        "runs": [
            {
                "wall": 0.1,
                "samples": [
                    {
                        "id": "private-A",
                        "ids": [1, 7],
                        "first": 10,
                        "elapsed": 50,
                        "gaps_ms": [40],
                        "cached_tokens": 0,
                    },
                    {
                        "id": "private-B",
                        "ids": [2, 3],
                        "first": 20,
                        "elapsed": 100,
                        "gaps_ms": [80],
                        "cached_tokens": 3,
                    },
                ],
            }
            for _ in range(2)
        ],
    }


def test_matches_distinct_prefix_counts_in_every_order() -> None:
    rows = [
        {"prompt": [1, 2, 3, 4]},
        {"prompt": [1, 2]},
        {"prompt": [1, 2, 3, 4]},
        {"prompt": [1, 2, 3, 4], "scope": "B"},
        {"prompt": [1, 2, 9, 4]},
    ]
    for order in itertools.permutations(rows):
        lengths = overlaps(list(order))
        for block in range(1, 6):
            keys = [
                (q.get("scope", ""), tuple(q["prompt"][:i]))
                for q in order
                for i in range(block, len(q["prompt"]) + 1, block)
            ]
            assert sum(n // block for n in lengths) == len(keys) - len(set(keys))


def test_preflight_is_private_and_never_launches_engine(
    workload: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker = Mock(side_effect=AssertionError)
    monkeypatch.setattr(process, "run", worker)
    data = json.loads(workload.read_bytes())
    data["queries"].append(data["queries"][0] | {"id": "private-C", "scope": "secret"})
    data["queries"].append(data["queries"][0] | {"id": "private-D"})
    data["warm"] = [data["queries"][0]]
    _write(workload, data)
    args = {"workload": str(workload), "block_sizes": [4, 3, 4, 6]}
    response = anyio.run(server._mcp_server(offline=True).call_tool, "analyze_serving", args)
    assert isinstance(response, types.CallToolResult)
    assert not response.is_error
    result = response.structured_content
    assert result is not None
    assert result["selected"] is None
    assert result["trials"] == []
    assert result["prefix"] == {
        "input_tokens": 20,
        "max_shared_tokens": 5,
        "scopes": 2,
        "blocks": [
            {"size": 1, "tokens": 8},
            {"size": 3, "tokens": 6},
            {"size": 4, "tokens": 4},
            {"size": 6, "tokens": 0},
        ],
    }
    assert result["diagnosis"]["prompt_reuse_upper_bound"] == 0.4
    assert result["diagnosis"]["action"] == "estimate_only"
    assert "baseline" not in result["diagnosis"]
    assert "private" not in json.dumps(result)
    assert "secret" not in json.dumps(result)
    worker.assert_not_called()


@pytest.mark.parametrize("sizes", [[], [True], [1.2], [0], [-1], list(range(1, 34))])
def test_bad_granularity(workload: Path, sizes: list[int]) -> None:
    assert "error" in analyze_serving(str(workload), block_sizes=sizes)


def test_empty_cache_opportunity(workload: Path) -> None:
    data = json.loads(workload.read_bytes())
    data["queries"][1]["scope"] = "another"
    result = analyze_serving(_write(workload, data))
    assert not result["prefix"]["max_shared_tokens"]
    assert "Skip" in result["diagnosis"]["next_step"]
    assert result["diagnosis"]["actions"][0]["kind"] == "skip_cache"
    assert "error" in analyze_serving(str(workload), max_ttft_ms=10)


def _check_observation(result: Record) -> None:
    first = result["trials"][0]
    facts = result["diagnosis"]
    assert facts["action"] == "observe_only"
    assert facts["mean_to_first_ms"] + facts["mean_after_first_ms"] == pytest.approx(
        first["metrics"]["mean_ms"]
    )
    comparison = facts["comparison"]
    assert comparison["repeatable"] == 2
    assert comparison["matches"] == 2
    assert comparison["total"] == 4
    assert "failed_checks" not in comparison
    assert "below_target_passes" not in comparison


def test_portable_cli_trace_comparison(
    workload: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    a = _capture(workload, "control")
    b = _capture(workload, "other")
    b["runs"][0]["samples"].reverse()
    for run in b["runs"]:
        sample = next(q for q in run["samples"] if q["id"] == "private-A")
        sample["ids"] = [3, 7]
    b["runs"][1]["samples"][1].update(gaps_ms=None, cached_tokens=None)
    inputs = [_write(tmp_path / (d["name"] + ".json"), d) for d in (a, b)]
    html = tmp_path / "report.html"
    file = tmp_path / "result.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "hotkernel",
            "--offline",
            "analyze-serving",
            str(workload),
            "--captures",
            *inputs,
            "--max-ttft-ms",
            "20",
            "--summary",
            "--save",
            str(file),
            "--html",
            str(html),
        ],
    )
    with pytest.raises(SystemExit) as stopped:
        cli.main()
    assert stopped.value.code == 0
    assert "Offline trace comparison" in capsys.readouterr().out
    assert "private-A" not in html.read_text(encoding="utf-8")
    result = json.loads(file.read_bytes())
    assert result["status"] == "observed"
    assert result["selected"] is None
    assert {"size": 3, "tokens": 3} in result["prefix"]["blocks"]
    first, second = result["trials"]
    assert "private" not in first["runtime"]
    assert first["metrics"]["tokens_per_second"] == 30
    assert first["metrics"]["on_time"] == 4
    assert first["metrics"]["goodput_rps"] == 20
    assert first["metrics"]["gap_p99_ms"] == 80
    assert first["metrics"]["cached_tokens"] == 6
    assert first["metrics"]["first_share"] == 0.2
    assert second["metrics"]["gap_p99_ms"] is None
    assert second["metrics"]["cached_tokens"] is None
    assert second["quality"]["repeatable"] == 2
    assert second["quality"]["stable_matches"] == 1
    assert second["quality"]["matches"] == 2
    assert second["status"] == "observed"
    _check_observation(result)
    reference = first["quality"]["output_sha256"]
    alternate = second["quality"]["output_sha256"]
    assert len(set(reference)) == len(set(alternate)) == 1
    assert reference != alternate
    assert reference[0] == hashlib.sha256(b'{"private-A":[1,7],"private-B":[2,3]}').hexdigest()
    recovered = explain_result(_write(file, result | {"summary": "unsafe", "diagnosis": {}}))
    assert recovered == result
    for key, value in (
        ("cached_tokens", 0),
        ("first_share", 0.5),
        ("wall_s", 10),
        ("tokens_per_second", 1),
    ):
        before = first["metrics"][key]
        first["metrics"][key] = value
        assert "error" in explain_result(_write(file, result))
        first["metrics"][key] = before
    alternate[0] = reference[0]
    assert "error" in explain_result(_write(file, result))


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("seed", 2),
        ("concurrency", 1),
        ("model", "different"),
        ("order", "shuffle"),
        ("precision", "fp16"),
        ("temperature", 1.0),
        ("replay", "closed"),
        ("workload_sha256", "0" * 64),
    ],
)
def test_mismatched_protocol(workload: Path, tmp_path: Path, key: str, value: object) -> None:
    a = _capture(workload, "control")
    b = _capture(workload, "candidate")
    b["protocol"][key] = value
    paths = [_write(tmp_path / (d["name"] + ".json"), d) for d in (a, b)]
    assert "error" in analyze_serving(str(workload), captures=paths)


@pytest.mark.parametrize(
    "change",
    [
        {"cached_tokens": True},
        {"cached_tokens": 6},
        {"gaps_ms": [41]},
        {"gaps_ms": []},
        {"gaps_ms": [-1]},
        {"ids": [2]},
        {"id": "private-B"},
    ],
)
def test_invalid_trace_fields(workload: Path, tmp_path: Path, change: Record) -> None:
    raw = _capture(workload, "control")
    raw["runs"][0]["samples"][0].update(change)
    assert "error" in analyze_serving(str(workload), captures=[_write(tmp_path / "raw.json", raw)])


def test_capture_set_rejects_drift(workload: Path, tmp_path: Path) -> None:
    a = _capture(workload, "control")
    first = _write(tmp_path / "a.json", a)
    b = _capture(workload, "candidate")
    for change in (
        {"gpu": "other"},
        {"runs": b["runs"] * 2},
        {"name": "control"},
        {"runtime": {"block_size": 0}},
    ):
        second = _write(tmp_path / "b.json", b | change)
        assert "error" in analyze_serving(str(workload), captures=[first, second])
    workload.write_bytes(workload.read_bytes() + b"\n")
    assert "error" in analyze_serving(str(workload), captures=[first])


def test_category_breakdown_requires_opt_in(workload: Path, tmp_path: Path) -> None:
    raw = _capture(workload, "base")
    file = _write(tmp_path / "raw.json", raw)
    assert "error" in analyze_serving(str(workload), captures=[file], by_category=True)
    inputs = json.loads(workload.read_bytes())
    for q, label in zip(inputs["queries"], ["code", "private-name"], strict=True):
        q["category"] = label
    _write(workload, inputs)
    a = _capture(workload, "base")
    b = _capture(workload, "alternative")
    b["runs"][1]["samples"][0]["ids"] = [4, 7]
    traces = [_write(tmp_path / (r["name"] + ".json"), r) for r in (a, b)]
    assert "private-name" not in json.dumps(analyze_serving(str(workload), captures=traces))
    assert "error" in analyze_serving(str(workload), by_category=True)
    result = analyze_serving(str(workload), captures=traces, by_category=True)
    code, other = result["trials"][1]["categories"]
    assert code["matches"] == 1
    assert code["stable_matches"] == 0
    assert other["label"] == "private-name"
    assert other["stable_matches"] == 1
    assert result["diagnosis"]["comparison"]["most_limited_task"] == {
        "label": "private-name",
        "limit_hits": 2,
        "total": 2,
    }
    assert "private-A" not in json.dumps(result)
    assert explain_result(_write(tmp_path / "check.json", result)) == result
    code["matches"] = 0
    assert "error" in explain_result(_write(tmp_path / "check.json", result))


def test_observed_summary_surfaces_disagreement_outside_focus(
    workload: Path, tmp_path: Path
) -> None:
    traces = [_capture(workload, name) for name in ("base", "fast", "different")]
    for row in traces[2]["runs"]:
        row["samples"][0]["ids"] = [4, 7]
        row["wall"] = 0.2
    paths = [_write(tmp_path / (r["name"] + ".json"), r) for r in traces]
    result = analyze_serving(str(workload), captures=paths)
    assert result["diagnosis"]["comparison"]["name"] == "fast"
    assert result["diagnosis"]["lowest_agreement"]["matches"] == 2
    assert "Lowest agreement · different" in result["summary"]


def test_baseline_variation_by_task(workload: Path, tmp_path: Path) -> None:
    data = json.loads(workload.read_bytes())
    data["queries"][0]["category"] = "Discussion"
    data["queries"][1]["category"] = "Tools"
    _write(workload, data)
    raw = _capture(workload, "base")
    raw["runs"][1]["samples"][0]["ids"] = [4, 7]
    path = _write(tmp_path / "raw.json", raw)
    result = analyze_serving(str(workload), captures=[path], by_category=True)
    facts = result["diagnosis"]
    assert facts["action"] == "repeat_baseline"
    assert facts["repeatability_range"] == [
        {"label": "Discussion", "repeatable": 0, "prompts": 1},
        {"label": "Tools", "repeatable": 1, "prompts": 1},
    ]
    assert "0/1 (Discussion) to 1/1 (Tools)" in result["summary"]
    assert "comparison" not in facts
    ungrouped = analyze_serving(str(workload), captures=[path])
    assert "repeatability_range" not in ungrouped["diagnosis"]
    assert "Discussion" not in ungrouped["summary"]


def test_context_budget_excludes_warmup_and_distinguishes_input_from_limit(workload: Path) -> None:
    data = json.loads(workload.read_bytes())
    data["warm"] = [{"id": "warm", "prompt": [2] * 50000, "limit": 1}]
    a, b = data["queries"]
    a.update(prompt=[1] * 32704, limit=64)
    b.update(prompt=[2] * 2048, limit=512)
    result = analyze_serving(_write(workload, data))
    ctx = result["context"]
    assert ctx["input_min"] == 2048
    assert ctx["input_max"] == 32704
    assert ctx["input_p50"] == 17376
    assert ctx["input_p95"] == pytest.approx(31171.2)
    assert ctx["max_requested"] == 32768
    data["queries"] = [a]
    ctx = analyze_serving(_write(workload, data))["context"]
    assert ctx["input_p95"] == ctx["input_max"] == 32704


@pytest.mark.parametrize(
    "field", ["input_tokens", "output_tokens", "max_used", "ttft_p95_ms", "limit_hits"]
)
def test_task_report_rejects_inconsistent_totals(
    workload: Path, tmp_path: Path, field: str
) -> None:
    data = json.loads(workload.read_bytes())
    for q in data["queries"]:
        q["category"] = "Dialogue"
    _write(workload, data)
    trace = _write(tmp_path / "capture.json", _capture(workload, "base"))
    result = analyze_serving(str(workload), captures=[trace], by_category=True)
    row = result["trials"][0]["categories"][0]
    assert row["prompts"] == 2
    assert row["limit_hits"] == 2
    row[field] = 99999
    assert "error" in explain_result(_write(tmp_path / "edited.json", result))


def test_empty_replies_count_separately_from_output_limits(workload: Path, tmp_path: Path) -> None:
    data = json.loads(workload.read_bytes())
    for q in data["queries"]:
        q["category"] = "Reading"
    _write(workload, data)
    capture = _capture(workload, "base")
    for run in capture["runs"]:
        run["samples"][0].update(ids=[7], gaps_ms=[])
    trace = _write(tmp_path / "capture.json", capture)
    result = analyze_serving(str(workload), captures=[trace], by_category=True)
    t = result["trials"][0]
    assert t["metrics"]["empty_outputs"] == 2
    assert t["metrics"]["limit_hits"] == 2
    assert t["categories"][0]["empty_outputs"] == 2
    assert t["rounds"][0]["empty_outputs"] == 1
    assert "2/4 empty responses" in result["summary"]
    assert explain_result(_write(tmp_path / "saved.json", result)) == result
    t["categories"][0]["empty_outputs"] = 0
    assert "error" in explain_result(_write(tmp_path / "edited.json", result))


def test_on_time_rate_uses_joint_limits_and_total_wall_time(workload: Path, tmp_path: Path) -> None:
    inputs = json.loads(workload.read_bytes())
    for q, label in zip(inputs["queries"], ["code", "chat"], strict=True):
        q["category"] = label
    _write(workload, inputs)
    raw = _capture(workload, "base")
    raw["runs"][1]["wall"] = 0.2
    file = _write(tmp_path / "raw.json", raw)
    result = analyze_serving(
        str(workload), captures=[file], max_ttft_ms=10, max_response_ms=50, by_category=True
    )
    trial = result["trials"][0]
    facts = result["diagnosis"]
    assert facts["baseline_latency"] == {
        "goodput_rps": pytest.approx(2 / 0.3),
        "on_time": 2,
        "total": 4,
        "fraction": 0.5,
        "ttft_misses": 2,
        "response_misses": 2,
        "missed_both": 2,
    }
    assert [r["goodput_rps"] for r in trial["rounds"]] == [10, 5]
    assert [g["on_time"] for g in trial["categories"]] == [2, 0]
    assert all("goodput_rps" not in g for g in trial["categories"])
    suggestion = next(a for a in facts["actions"] if a["kind"] == "goodput")
    assert suggestion["task_delays"] == [
        {"label": "chat", "late": 2, "total": 2},
        {"label": "code", "late": 0, "total": 2},
    ]
    assert all("next_tool" not in a for a in facts["actions"])
    assert "6.67 req/s on time" in result["summary"]
    path = tmp_path / "saved.json"
    assert explain_result(_write(path, result)) == result
    for row, key, value in (
        (trial["metrics"], "goodput_rps", 7.5),
        (trial["rounds"][0], "on_time", 2),
        (trial["categories"][1], "ttft_misses", 1),
        (trial["metrics"], "response_misses", True),
        (result["latency_limits"], "ttft_ms", 0),
        (result, "latency_limits", {"response_ms": 50}),
    ):
        original = row[key]
        row[key] = value
        assert "error" in explain_result(_write(path, result))
        row[key] = original
    del result["latency_limits"]
    assert "error" in report_results([_write(path, result)], str(tmp_path / "invalid.html"))


def test_latency_limits_are_optional_and_independent(workload: Path, tmp_path: Path) -> None:
    raw = _capture(workload, "base")
    for run in raw["runs"]:
        run["samples"][0].update(first=30, gaps_ms=[20])
    paths = [_write(tmp_path / "timings.json", raw)]
    default = analyze_serving(str(workload), captures=paths)
    assert "latency_limits" not in default
    assert "on_time" not in default["trials"][0]["metrics"]
    for first, full, expected in ((20, None, 2), (None, 50, 2), (20, 50, 0)):
        result = analyze_serving(
            str(workload), captures=paths, max_ttft_ms=first, max_response_ms=full
        )
        latency = result["diagnosis"]["baseline_latency"]
        assert latency["on_time"] == expected
        assert latency["missed_both"] == 0
        assert explain_result(_write(tmp_path / "saved.json", result)) == result


def test_named_serving_advice_via_mcp(workload: Path, tmp_path: Path) -> None:
    rows = [_capture(workload, name) for name in ("ref", "same", "diff")]
    for row in rows:
        row.update(engine="sglang", gpu="NVIDIA RTX")
    for run in rows[-1]["runs"]:
        run["samples"][0]["ids"] = [4, 7]
    files = [_write(tmp_path / (r["name"] + ".json"), r) for r in rows]
    data = analyze_serving(str(workload), captures=files)
    data["diagnosis"]["actions"] = [{"sources": [{"url": "javascript:broken"}]}]
    path = _write(tmp_path / "report.json", data)
    request = {"result_file": path, "configuration": "diff", "limit": 5}
    response = anyio.run(
        server._mcp_server(offline=True).call_tool, "suggest_optimizations", request
    )
    assert isinstance(response, types.CallToolResult)
    assert not response.is_error
    result = response.structured_content
    assert result is not None
    assert result["status"] == "observed"
    assert result["selected"] is None
    assert result["configuration"] == "diff"
    actions = result["actions"]
    assert actions[0]["kind"] == "agreement"
    assert "2/4 responses differ" in actions[0]["evidence"]
    assert result["next_step"] == actions[0]["change"]
    assert actions[0]["divergence"] == {"at_first_token": 2, "median_position": 1}
    assert all(ref["url"].startswith("https://") for a in actions for ref in a["sources"])
    by_kind = {a["kind"]: a for a in actions}
    assert by_kind["decode"]["next_tool"] == "inspect_nsight"
    assert by_kind["scheduler"]["experiment"] == "scheduler"
    assert by_kind["scheduler"]["engines"] == ["sglang"]
    assert "private" not in json.dumps(result)
    html = tmp_path / "report.html"
    assert "report" in report_results([path], str(html))
    rendered = html.read_text(encoding="utf-8")
    assert "javascript:broken" not in rendered
    plans = json.loads(rendered.split("const servingTests = ", 1)[1].split(";\n", 1)[0])
    assert plans[0][2] == actions
    assert suggest_optimizations(path, variant="candidate")["configuration"] == "same"
    assert suggest_optimizations(path, variant="baseline")["configuration"] == "ref"
    assert "error" in suggest_optimizations(path, variant="compile")
    assert "error" in suggest_optimizations(path, configuration="unknown")
    assert "error" in suggest_optimizations(path, configuration="same", variant="candidate")


def test_first_difference_includes_stop_token_and_only_changed_replies(
    workload: Path, tmp_path: Path
) -> None:
    control, test = (_capture(workload, label) for label in ("a", "b"))
    test["runs"][0]["samples"][0]["ids"] = [1, 5]
    test["runs"][1]["samples"][1]["ids"] = [6, 3]
    paths = [_write(tmp_path / (r["name"] + ".json"), r) for r in (control, test)]
    data = analyze_serving(str(workload), captures=paths)
    assert "divergence" not in data["trials"][0]["quality"]
    assert data["diagnosis"]["comparison"]["divergence"] == {
        "at_first_token": 1,
        "median_position": 1.5,
    }
    path = tmp_path / "saved.json"
    assert explain_result(_write(path, data)) == data
    counts = data["trials"][1]["quality"]["divergence"]
    for first, pos in ((3, 1), (0, 1.5), (1, 1), (2, 2), (0, 10)):
        counts.update(at_first_token=first, median_position=pos)
        assert "error" in explain_result(_write(path, data))
