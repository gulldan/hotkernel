"""Offline question answering with separate policy selection and confirmation."""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from collections.abc import Callable  # noqa: TC003 -- MCP resolves progress annotations
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

from hotkernel.results import INPUT_ERRORS, read_json
from hotkernel.retrieval.context import Policy, grid, questions
from hotkernel.retrieval.experiment import Experiment
from hotkernel.retrieval.metrics import Evaluation, Result, choose, compare, objections, rank
from hotkernel.retrieval.reader import Reader, local_tokenizer
from hotkernel.runtime import process
from hotkernel.serving import _target
from hotkernel.serving.plan import ENGINES, Search

if TYPE_CHECKING:
    from hotkernel.retrieval.context import Question


def _read(
    path: Path, experiment: Experiment, policies: list[Policy], margin: float | None
) -> dict[Policy, Evaluation]:
    import torch  # noqa: PLC0415

    reader = Reader(path, margin=margin)
    supported = [p for p in policies if p.context <= reader.window]
    if not supported:
        msg = "Include at least one context that fits the local reader."
        raise ValueError(msg)
    reader.extract([("Where is the library?", ["The library is in Oslo."])], supported[0].context)
    rows = {p: experiment.extract(reader, p) for p in supported}
    del reader
    torch.cuda.empty_cache()
    return rows


def _label(policy: Policy) -> str:
    return f"{policy.context}/{policy.fragments}"


@dataclass
class Study:
    """Freeze the per-engine settings before constructing any check prompts."""

    tokenizer: Any
    model: Path
    vocab: int
    search: Search
    limit: int
    reader: Path | None
    directory: Path
    reader_margin: float | None = None
    progress: Callable[[str], None] | None = None

    def run(
        self,
        cases: list[Question],
        policies: list[Policy],
        *,
        locked: dict[str, Policy] | None = None,
    ) -> tuple[Result, dict[str, Policy], dict[str, Evaluation]]:
        """Measure each backend on one split with a shared question order."""
        stage = "check" if locked is not None else "tune"
        if self.progress:
            self.progress(f"{stage} · {len(cases)} questions, {len(policies)} generation policies")
        selected: dict[str, Policy] = {}
        rows: dict[str, Evaluation] = {}
        trials = {}
        readers: dict[Policy, Evaluation] = {}
        with Experiment(
            self.tokenizer, self.model, self.vocab, self.search, self.limit, cases
        ) as x:
            inputs = {"baseline": x.prepare(Policy(self.search.context, 3))}
            for policy in policies:
                inputs[_label(policy)] = x.prepare(policy)
            if self.reader:
                if self.progress:
                    self.progress(f"{stage} · measuring local span extraction")
                windows = policies if locked is None else sorted({locked["reader"], locked["hint"]})
                readers = _read(self.reader, x, windows, self.reader_margin)
                hint = (
                    choose(list(readers.values()), [])
                    if locked is None
                    else readers[locked["hint"]]
                )
                selected["hint"] = hint.policy
                inputs["guided"] = x.guided(hint)
            gpu, versions, results = x.generate(self.directory / stage, inputs, self.progress)
        controls = [measured["baseline"] for measured in results.values()]
        if readers:
            direct = (
                choose(list(readers.values()), controls)
                if locked is None
                else readers[locked["reader"]]
            )
            rows["reader"] = direct
            selected["reader"] = direct.policy
            trials["reader"] = [item.stats for item in readers.values()]
        for engine, measured in results.items():
            base = measured["baseline"]
            rows[engine] = base
            choices = [measured[_label(p)] for p in policies]
            best = (
                measured[_label(locked[engine])]
                if locked is not None
                else choose(choices, controls)
            )
            selected[engine] = best.policy
            rows[engine + "_tuned"] = best
            trials[engine] = [r.stats for r in choices]
            if readers:
                guided = measured["guided"]
                guided.stats["stable"] &= readers[selected["hint"]].stats["stable"]
                rows[engine + "_guided"] = guided
        info = {
            "gpu": gpu,
            "versions": versions,
            "index_ms": x.index_ms,
            "trials": trials,
            "rows": {name: item.stats for name, item in rows.items()},
        }
        return info, selected, rows

    def compare(
        self, tune: list[Question], check: list[Question], policies: list[Policy]
    ) -> Result:
        """Commit the selection to local evidence before the confirmation run."""
        first, locked, before = self.run(tune, policies)
        engines = self.search.engines
        contenders = [key for key in before if key not in engines]
        eligible = [
            key
            for key in contenders
            if all(not objections(before[key].stats, before[e].stats) for e in engines)
        ]
        finalist = max(eligible, key=lambda k: rank(before[k]), default=None)
        frozen = {k: asdict(p) for k, p in locked.items()}
        (self.directory / "selection.json").write_text(
            json.dumps({"policies": frozen, "finalist": finalist}), encoding="utf-8"
        )
        replay = sorted({locked[key] for key in engines})
        second, _, after = self.run(check, replay, locked=locked)
        if any(first[k] != second[k] for k in ("gpu", "versions")):
            msg = "GPU or engine version changed between tuning and confirmation."
            raise ValueError(msg)
        comparisons = {
            key: {e: compare(after[key], after[e]) for e in engines} for key in contenders
        }
        confirmed = finalist is not None and all(
            not comparison["issues"] for comparison in comparisons[finalist].values()
        )
        return {
            "kind": "retrieval",
            "status": "confirmed" if confirmed else "keep_baseline",
            "gpu": first["gpu"],
            "versions": first["versions"],
            "model": str(self.model),
            "reader": str(self.reader) if self.reader else None,
            "reader_margin": self.reader_margin,
            "concurrency": self.search.concurrency,
            "replay": self.search.replay,
            "sglang_backend": self.search.sglang_backend,
            "repeats": self.search.repeats,
            "output_tokens": self.limit,
            "max_model_len": self.search.context,
            "tune": first["rows"],
            "trials": first["trials"],
            "check": second["rows"],
            "index_ms": {"tune": first["index_ms"], "check": second["index_ms"]},
            "finalist": finalist,
            "selected": finalist if confirmed else None,
            "comparisons": comparisons,
        }


def _title(name: str) -> str:
    engine, _, method = name.partition("_")
    label = {"reader": "Extractive reader", "vllm": "vLLM", "sglang": "SGLang"}[engine]
    return label + {"": "", "tuned": " tuned", "guided": " with hint"}[method]


def summary(data: Result) -> str:
    """Report the model boundary and scope of each comparison."""
    selected = data["selected"]
    lines = [
        "Keep the baseline."
        if not selected
        else f"Confirmed on held-out questions · {_title(selected)}"
    ]
    for stage, label in (("tune", "Tuning"), ("check", "Held-out")):
        varied = [_title(e) for e in data["versions"] if not data[stage][e]["stable"]]
        if varied:
            lines.append(
                f"{label} baseline answers varied between passes on {' and '.join(varied)}."
            )
    for name, row in data["check"].items():
        p = row["policy"]
        warning = "" if row["stable"] else "  ·  Answers varied"
        lines.append(
            f"{_title(name)}  {row['exact']}/{row['questions']} exact  F1 {row['f1']:.1%}"
            f"  {p['context']} tokens  top {p['fragments']}{warning}"
        )
        lines.append(
            f"  {row['p50_ms']:.1f} ms median  {row['p95_ms']:.1f} ms P95"
            f"  {row['requests_per_second']:.1f} req/s"
        )
    if selected:
        for engine, pair in data["comparisons"][selected].items():
            lines.append(
                f"Against {_title(engine)} · {pair['gained']} gained, {pair['lost']} lost."
            )
    elif data["finalist"]:
        failed = data["comparisons"][data["finalist"]].values()
        lines.extend(sorted({reason for pair in failed for reason in pair["issues"]}))
    else:
        lines.append("No candidate passed all checks during tuning.")
    lines.append(
        "Generation estimates include measured preparation. Index construction is separate."
    )
    if data.get("reader_margin") is not None:
        lines.append(f"Early exit at a first-passage logit margin of {data['reader_margin']:g}.")
    if data["reader"]:
        lines.append("Reader extracts a phrase without generation. Guided runs also use the LLM.")
        lines.append("Reader limits apply per question and passage. Chat limits include output.")
    return "\n".join(lines)


def optimize_retrieval(  # noqa: PLR0913 -- explicit MCP arguments
    model: str,
    workload: str,
    *,
    engines: list[str] | None = None,
    context_sizes: list[int] | None = None,
    fragment_counts: list[int] | None = None,
    reader: str | None = None,
    reader_margin: float | None = None,
    output_tokens: int = 64,
    replay: str = "invariant",
    concurrency: int = 1,
    repeats: int = 3,
    max_model_len: int = 4096,
    sglang_backend: str = "auto",
    memory_fraction: float = 0.23,
    sglang_memory_fraction: float | None = None,
    kv_cache_mib: int | None = 1024,
    timeout: int = 1200,
    save: str | None = None,
    evidence_dir: str | None = None,
    progress: Callable[[str], None] | None = None,
) -> Result:
    """Tune local BM25 passage counts and token caps for English extractive QA.

    Use trusted local checkpoints. JSON requires disjoint tune and check arrays of
    question, documents (strings) and answers (reference strings). Install transformers
    and jinja2 in the MCP environment. Optional reader is a separate local PyTorch
    extractive QA checkpoint, also tested as a hint to each LLM. For a reader with
    a no-answer logit at token zero, set reader_margin to skip further passages when
    the first span beats that baseline by this logit margin. Generation caps include
    output_tokens. Override SGLang static memory with sglang_memory_fraction.
    For lower memory use replay=fixed to submit repeatable waves. All modes check
    actual token stability. Reader caps apply to each question-passage pair. Compare vLLM and
    SGLang with the same three-passage reference. Require stable responses, no lower
    exact match, token F1 or throughput and no higher median or P95. Use only selected
    when status is confirmed. No deployment. Save aggregate JSON for report_results.
    An unused evidence_dir retains private token IDs, engine plans and logs.
    """
    try:
        search = Search(
            tuple(ENGINES if engines is None else engines),
            concurrency,
            repeats,
            max_model_len,
            memory_fraction,
            1.03,
            timeout,
            kv_cache_mib,
            "control",
            replay,
            42,
            sglang_backend,
            sglang_memory_fraction,
        )
        policies = grid(
            [256, 512, 1024] if context_sizes is None else context_sizes,
            [1, 3, 5] if fragment_counts is None else fragment_counts,
            max_model_len,
            output_tokens,
        )
        if reader_margin is not None and (
            reader is None or not math.isfinite(reader_margin) or reader_margin < 0
        ):
            return {"error": "reader_margin needs a reader and a finite nonnegative margin."}
        raw = Path(workload).expanduser().read_bytes()
        tune, check = questions(json.loads(raw), concurrency)
        path = Path(model).expanduser().resolve(strict=True)
        config = read_json(path / "config.json")
        vocab = (config.get("text_config") or config)["vocab_size"]
        qa = Path(reader).expanduser().resolve(strict=True) if reader is not None else None
        output = _target(save)
        folder = Path(evidence_dir).expanduser().absolute() if evidence_dir is not None else None
        if folder is not None:
            folder.mkdir(mode=0o700, parents=True)
        with (
            nullcontext(str(folder)) if folder is not None else TemporaryDirectory() as directory,
            process.gpu_lock(),
        ):
            study = Study(
                local_tokenizer(path),
                path,
                vocab,
                search,
                output_tokens,
                qa,
                Path(directory),
                reader_margin,
                progress,
            )
            result = study.compare(tune, check, policies)
        result["workload_sha256"] = hashlib.sha256(raw).hexdigest()
        result["summary"] = summary(result)
        if output:
            with output.open("x", encoding="utf-8") as f:
                json.dump(result, f, allow_nan=False, indent=2)
    except ImportError:
        return {"error": "MCP needs transformers and jinja2. The optional reader also needs torch."}
    except (*INPUT_ERRORS, sqlite3.Error, RuntimeError) as exc:
        return {"error": f"Retrieval search failed. {exc}"}
    else:
        return result
