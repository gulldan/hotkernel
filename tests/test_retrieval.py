"""Exercise the offline MCP path, pairing, token budget and answer boundary."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import anyio
import pytest
from mcp import types

from hotkernel import cli, retrieval, server
from hotkernel.explain import explain_result
from hotkernel.report import render_report
from hotkernel.retrieval.context import Library, Policy, Question, grid, prompt, questions
from hotkernel.retrieval.metrics import Evaluation, choose, objections
from hotkernel.retrieval.reader import Reader, _Span, best_span
from hotkernel.runtime import process
from hotkernel.workers import serving

Result = dict[str, Any]


def test_corpus_and_score_boundaries() -> None:
    case = Question(
        "What lies north of the lake?",
        ["North of the lake is the secret town."],
        ["The Secret Town", "township"],
    )
    assert case.score("SECRET town.") == (True, 1.0)
    assert case.score("town") == (False, 2 / 3)
    assert case.score("the") == (False, 0.0)
    library = Library(["North lake.", "North lake!", "Rare word."])
    try:
        assert library.search('north" OR lake*', 2) == ["North lake.", "North lake!"]
        assert library.search("missing", 1) == []
    finally:
        library.close()
    rows = [{"question": case.question, "documents": case.documents, "answers": case.answers}]
    with pytest.raises(ValueError, match="distinct"):
        questions(
            {"tune": rows, "check": [rows[0] | {"question": "WHAT lies north of the lake!"}]}, 1
        )
    with pytest.raises(ValueError, match="nonempty"):
        questions({"tune": [rows[0] | {"answers": ["the"]}], "check": rows}, 1)


@pytest.mark.parametrize(
    ("sizes", "counts"),
    [
        ([], [1]),
        ([256, 256], [2]),
        ([64], [1]),
        ([257], [1]),
        ([128], [0]),
        ([128], [True]),
        ([128], [33]),
        (list(range(100, 125)), [1]),
    ],
)
def test_bounds(sizes: list[int], counts: list[int]) -> None:
    with pytest.raises(ValueError, match="combinations"):
        grid(sizes, counts, 256, 64)


def test_span_pairing_ignores_question_and_disjoint_or_long_spans() -> None:
    assert best_span([None, 0, 1, 1, 1, None], [0, 100, 3, 2, 9, 99], [0, 100, 8, 2, 1, 99]) == (
        11,
        2,
        2,
    )
    assert best_span([None, 1, None, 1], [0, 5, 0, 1], [0, 1, 0, 7]) == (8, 3, 3)
    assert best_span([None] + [1] * 33, [0, 5] + [0] * 32, [0] * 33 + [8]) == (8, 2, 33)
    with pytest.raises(ValueError, match="Nonfinite"):
        best_span([None, 1], [0, float("nan")], [0, 0])


def _tokenizer() -> Mock:
    tok = Mock(eos_token_id=7)
    tok.apply_chat_template.side_effect = lambda rows, **_: rows[0]["content"] + "!"
    tok.encode.side_effect = lambda text, **_: list(map(ord, text))
    tok.decode.side_effect = lambda ids, **_: "Town" if ids[0] == 8 else "No"
    return tok


def test_chat_budget_preserves_question_and_response() -> None:
    tok = _tokenizer()
    q = "Where?"
    ids, parts = prompt(tok, q, ["x" * 900, "extra"], 195)
    assert len(ids) == 195
    assert "".join(map(chr, ids)).endswith(q + "!")
    assert len(parts) == 1
    assert "extra" not in parts
    with pytest.raises(ValueError, match="smallest"):
        prompt(tok, "Where?" * 60, ["xyz"], 150)


def test_grouped_streams_keep_passes_separate() -> None:
    data = {"warm": [{"id": "w"}], "queries": [{"id": k} for k in "abc"]}
    plan = {"batches": [["a", "b"], ["b", "c"]], "timeout_s": 1, "repeats": 2, "concurrency": 1}
    calls = []

    async def query(item: Result, rid: str) -> Result:
        calls.append(rid)
        return item

    runs = asyncio.run(serving._replay(plan, data, query))
    assert [run["batch"] for run in runs] == [0, 1, 1, 0]
    assert [[s["id"] for s in run["samples"]] for run in runs] == [
        ["a", "b"],
        ["b", "c"],
        ["c", "b"],
        ["b", "a"],
    ]
    assert len(set(calls)) == 13


@pytest.fixture
def options(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Result:
    """Prepare question-disjoint data with a private label never present in model inputs."""
    path = tmp_path / "model"
    path.mkdir()
    (path / "config.json").write_text('{"vocab_size":1024}', encoding="utf-8")
    data = {}
    for split in ("tune", "check"):
        data[split] = [
            {
                "question": f"Where is the {split} library {i}?",
                "documents": [f"The {split} library is in Town.", "The library has many books."],
                "answers": ["Town", "private-label"],
            }
            for i in range(2)
        ]
    workload = tmp_path / "library.json"
    workload.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(retrieval, "local_tokenizer", lambda _: _tokenizer())
    monkeypatch.setenv("HOTKERNEL_VLLM_PYTHON", "vllm")
    monkeypatch.setenv("HOTKERNEL_SGLANG_PYTHON", "sglang")
    return {
        "model": str(path),
        "workload": str(workload),
        "context_sizes": [256, 320],
        "fragment_counts": [1, 2],
        "repeats": 2,
        "output_tokens": 8,
        "concurrency": 2,
        "save": str(tmp_path / "metrics.json"),
        "evidence_dir": str(tmp_path / "evidence"),
    }


def _worker(cmd: list[str], *, timeout: int, env: Result) -> Result:
    plan = json.loads(Path(cmd[-2]).read_bytes())
    run = Path(cmd[-1]).parent
    frozen = run.parent / "selection.json"
    assert (run.name == "check") == frozen.exists()
    assert timeout
    assert env["HF_HUB_OFFLINE"] == "1"
    queries = json.loads(Path(plan["workload"]).read_bytes())["queries"]
    text = ["".join(map(chr, q["prompt"])) for q in queries]
    assert all("private-label" not in t and run.name in t for t in text)
    assert len(text) == len(set(text))
    runs = []
    for batch, ids in enumerate(plan["batches"]):
        fast = batch > 0
        elapsed = 50 if fast else 100
        samples = [
            {"id": k, "ids": [8 if fast else 9, 7], "first": 10, "elapsed": elapsed} for k in ids
        ]
        runs.extend(
            {
                "batch": batch,
                "samples": samples[::-1],
                "wall": elapsed / 1000,
                "peak": min(plan["concurrency"], len(samples)),
            }
            for _ in range(plan["repeats"])
        )
    protocol = {k: plan[k] for k in ("model", "concurrency", "workload_sha256", "replay", "seed")}
    protocol.update(order="alternating", precision="BF16")
    data = {
        "runs": runs,
        "engine": plan["engine"],
        "name": plan["name"],
        "version": "test",
        "torch": "test",
        "protocol": protocol,
        "gpu": "GPU",
    }
    Path(cmd[-1]).write_text(json.dumps(data), encoding="utf-8")
    return {"stdout": "", "stderr": "", "returncode": 0}


def test_offline_tool_selects_then_checks_without_leaking_labels(
    options: Result, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker = Mock(side_effect=_worker)
    monkeypatch.setattr(process, "run", worker)
    service = server._mcp_server(offline=True)
    response = anyio.run(service.call_tool, "optimize_retrieval", options)
    assert isinstance(response, types.CallToolResult)
    data = response.structured_content
    assert data
    assert not response.is_error
    assert worker.call_count == 4
    assert data["status"] == "confirmed"
    assert data["selected"].endswith("_tuned")
    assert len(data["trials"]["vllm"]) == 4
    assert data["comparisons"]["vllm_tuned"]["sglang"] == {"gained": 2, "lost": 0, "issues": []}
    assert "private-label" not in json.dumps(data)
    assert "books" not in json.dumps(data)
    assert explain_result(options["save"]) == data
    assert "report" in render_report([data], str(tmp_path / "report.html"))
    data["check"]["vllm_tuned"]["exact"] = 0
    assert "error" in render_report([data], str(tmp_path / "forged.html"))
    assert "error" in retrieval.optimize_retrieval(**options)


def test_unstable_reference_explains_rejection(
    options: Result, monkeypatch: pytest.MonkeyPatch
) -> None:
    def changed(cmd: list[str], *, timeout: int, env: Result) -> Result:
        result = _worker(cmd, timeout=timeout, env=env)
        output = Path(cmd[-1])
        data = json.loads(output.read_bytes())
        if data["engine"] == "vllm" and output.parent.name == "tune":
            data["runs"][0]["samples"][0]["ids"][0] = 8
            output.write_text(json.dumps(data), encoding="utf-8")
        return result

    monkeypatch.setattr(process, "run", changed)
    data = retrieval.optimize_retrieval(**options)
    assert data["status"] == "keep_baseline"
    assert data["finalist"] is None
    text = retrieval.summary(data)
    assert "Tuning baseline answers varied between passes on vLLM." in text
    assert "Held-out baseline answers varied" not in text


def test_held_out_failure_never_reselects(options: Result, monkeypatch: pytest.MonkeyPatch) -> None:
    def changed(cmd: list[str], *, timeout: int, env: Result) -> Result:
        result = _worker(cmd, timeout=timeout, env=env)
        output = Path(cmd[-1])
        if output.parent.name == "check":
            data = json.loads(output.read_bytes())
            for r in data["runs"]:
                if r["batch"]:
                    r["samples"][0]["elapsed"] = 160
                    r["wall"] = 0.17
            output.write_text(json.dumps(data), encoding="utf-8")
        return result

    monkeypatch.setattr(process, "run", changed)
    data = retrieval.optimize_retrieval(**options)
    assert data["status"] == "keep_baseline"
    assert data["finalist"]
    assert data["selected"] is None


def test_optional_reader_reports_a_separate_route(
    options: Result, monkeypatch: pytest.MonkeyPatch
) -> None:
    def reader(
        _path: Path, x: retrieval.Experiment, policies: list[Policy], _margin: float | None
    ) -> dict[Policy, retrieval.Evaluation]:
        fake = Mock()
        fake.extract.side_effect = lambda requests, _: [("Town", 10, ["Town"]) for _ in requests]
        row = x.extract(fake, policies[0])
        return {policies[0]: row}

    monkeypatch.setattr(retrieval, "_read", reader)
    monkeypatch.setattr(process, "run", _worker)
    data = retrieval.optimize_retrieval(**options, reader=options["model"])
    assert data["selected"] == "reader"
    assert data["check"]["reader"]["exact"] == 2
    assert "vllm_guided" in data["check"]
    assert data["check"]["reader"]["gpu_ms"] is None


def test_unstable_or_incomplete_trials_are_rejected() -> None:
    fast = {
        "stable": True,
        "exact": 2,
        "f1": 1,
        "p50_ms": 1,
        "p95_ms": 2,
        "requests_per_second": 5,
        "incomplete": 0,
    }
    baseline = fast | {"requests_per_second": 4}
    assert not objections(fast, baseline)
    for change in ({"stable": False}, {"incomplete": 1}, {"p95_ms": 3}, {"f1": 0.8}, {"exact": 1}):
        assert objections(fast | change, baseline)


def test_reader_uses_the_most_accurate_policy_within_latency_budget() -> None:
    control = Evaluation(
        {
            "stable": True,
            "incomplete": 0,
            "exact": 20,
            "f1": 0.6,
            "p50_ms": 50,
            "p95_ms": 100,
            "requests_per_second": 150,
        },
        [],
    )
    slow = Evaluation(control.stats | {"exact": 40, "f1": 0.94, "p50_ms": 61}, [])
    fast = Evaluation(control.stats | {"exact": 38, "f1": 0.91, "p50_ms": 30}, [])
    assert choose([slow, fast], []) == slow
    assert choose([slow, fast], [control]) == fast


def test_early_exit_only_reads_unresolved_questions(monkeypatch: pytest.MonkeyPatch) -> None:
    reader = object.__new__(Reader)
    reader.margin = 5.0
    first = _Span("first", 5, 4, ["first source"])
    second = _Span("bad", 2, 3, ["bad source"])
    alternate = _Span("second", 9, 6, ["second source"])
    batch = Mock(side_effect=[[first, second], [alternate]])
    monkeypatch.setattr(reader, "_batch", batch)
    cases = [("q", ["first source", "skipped"]), ("s", ["bad source", "second source"])]
    assert reader.extract(cases, 512) == [
        ("first", 4, ["first source"]),
        ("second", 9, ["second source", "bad source"]),
    ]
    assert batch.call_args.args == ([("s", ["second source"])], 512)


def test_margin_requires_trained_reader(options: Result) -> None:
    assert "reader_margin" in retrieval.optimize_retrieval(**options, reader_margin=2)["error"]
    assert (
        "reader_margin"
        in retrieval.optimize_retrieval(**options, reader=options["model"], reader_margin=-1)[
            "error"
        ]
    )


def test_cli_writes_html_with_independent_engine_limits(
    options: Result,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    report = tmp_path / "qa.html"
    monkeypatch.setattr(process, "run", _worker)
    argv = [
        "hotkernel",
        "optimize-retrieval",
        options["model"],
        options["workload"],
        "--concurrency",
        "2",
        "--context-sizes",
        "320",
        "--fragment-counts",
        "1",
        "2",
        "--replay",
        "fixed",
        "--memory-fraction",
        "0.15",
        "--sglang-memory-fraction",
        "0.46",
        "--evidence-dir",
        options["evidence_dir"],
        "--summary",
        "--html",
        str(report),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 0
    assert "Confirmed" in capsys.readouterr().out
    assert "showRetrieval" in report.read_text(encoding="utf-8")
    check = Path(options["evidence_dir"]) / "check"
    assert json.loads((check / "00-vllm.plan.json").read_bytes())["replay"] == "fixed"
    assert (
        json.loads((check / "00-vllm.plan.json").read_bytes())["settings"]["gpu_memory_utilization"]
        == 0.15
    )
    assert (
        json.loads((check / "01-sglang.plan.json").read_bytes())["settings"]["mem_fraction_static"]
        == 0.46
    )
    assert "error" in retrieval.optimize_retrieval(**options, sglang_memory_fraction=1)
