"""Warm an offline index, replay homogeneous batches, then score complete responses."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from statistics import median
from time import perf_counter
from typing import TYPE_CHECKING, Any, Self

from hotkernel.retrieval.context import Library, Policy, Question, prompt
from hotkernel.retrieval.metrics import Evaluation, Result, evaluate
from hotkernel.serving.measurement import measure
from hotkernel.serving.plan import Search, Workload, read_workload
from hotkernel.serving.runner import Runner

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from hotkernel.retrieval.reader import Reader


@dataclass
class Inputs:
    """Keep prepared prompts and host work separate from engine timings."""

    policy: Policy
    evidence: list[list[str]] = field(default_factory=list)
    prompts: list[list[int]] = field(default_factory=list)
    delays: list[float] = field(default_factory=list)
    seconds: float = 0.0


@dataclass
class Experiment:
    """Run the same policies for every selected engine on one fixed split."""

    tokenizer: Any
    model: Path
    vocab: int
    search: Search
    limit: int
    cases: list[Question]
    libraries: list[Library] = field(default_factory=list)
    index_ms: float = 0.0

    def __enter__(self) -> Self:
        """Measure one-time index building separately."""
        start = perf_counter()
        try:
            for case in self.cases:
                self.libraries.append(Library(case.documents))
        except BaseException:
            self.close()
            raise
        self.index_ms = (perf_counter() - start) * 1000
        return self

    def close(self) -> None:
        """Discard private documents."""
        for library in self.libraries:
            library.close()
        self.libraries.clear()

    def __exit__(self, *_: object) -> None:
        """Close indexes on success and on worker or tokenizer failure."""
        self.close()

    def prepare(self, policy: Policy) -> Inputs:
        """Time retrieval and chat tokenization with a warm index."""
        inputs = Inputs(policy)
        for case, library in zip(self.cases, self.libraries, strict=True):
            times = []
            ids: list[int] = []
            used: list[str] = []
            for _ in range(self.search.repeats):
                start = perf_counter()
                passages = library.search(case.question, policy.fragments)
                ids, used = prompt(
                    self.tokenizer, case.question, passages, policy.context - self.limit
                )
                times.append(perf_counter() - start)
            inputs.prompts.append(ids)
            inputs.evidence.append(used)
            inputs.delays.append(median(times) * 1000)
        inputs.seconds = sum(inputs.delays) / 1000
        return inputs

    def extract(self, reader: Reader, policy: Policy) -> Evaluation:
        """Time complete batches including lookup, device transfers and span selection."""
        width = self.search.concurrency
        latency, totals, answers = [], [], []
        tokens, evidence = [], []
        for repeat in range(self.search.repeats):
            replies = []
            start = perf_counter()
            for offset in range(0, len(self.cases), width):
                batch = range(offset, min(offset + width, len(self.cases)))
                begin = perf_counter()
                requests = []
                for i in batch:
                    query = self.cases[i].question
                    requests.append((query, self.libraries[i].search(query, policy.fragments)))
                rows = reader.extract(requests, policy.context)
                delay = (perf_counter() - begin) * 1000
                for text, n, parts in rows:
                    latency.append(delay)
                    replies.append(text)
                    if repeat == 0:
                        tokens.append(n)
                        evidence.append(parts)
            totals.append(perf_counter() - start)
            answers.append(replies)
        result = evaluate(
            policy,
            self.cases,
            answers,
            evidence,
            tokens,
            latency=latency,
            seconds=sum(totals),
            stable=True,
        )
        result.stats["pass_rates"] = [len(self.cases) / t for t in totals]
        result.stats["gpu_ms"] = None
        result.stats["prepare_ms"] = None
        result.stats["ttft_ms"] = None
        result.answers = answers[0]
        result.evidence = evidence
        result.delays = [median(latency[i :: len(self.cases)]) for i in range(len(self.cases))]
        result.seconds = median(totals)
        return result

    def guided(self, extraction: Evaluation) -> Inputs:
        """Measure the additional prompt work after the independently timed reader."""
        inputs = Inputs(extraction.policy, seconds=extraction.seconds)
        for i, case in enumerate(self.cases):
            start = perf_counter()
            answer = extraction.answers[i]
            doc = next((d for d in extraction.evidence[i] if answer in d), "")
            offset = doc.find(answer)
            left = doc.rfind(". ", 0, offset)
            right = doc.find(". ", offset + len(answer))
            text = doc[left + 2 if left >= 0 else 0 : right + 1 if right >= 0 else None]
            message = (
                "Check the answer using the evidence. Give only the shortest correct answer."
                f"\nEvidence: {text}\nQuestion: {case.question}\nProposed answer: {answer}"
            )
            rendered = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": message}], tokenize=False, add_generation_prompt=True
            )
            ids = self.tokenizer.encode(rendered, add_special_tokens=False)
            elapsed = perf_counter() - start
            inputs.seconds += elapsed
            inputs.delays.append(extraction.delays[i] + elapsed * 1000)
            inputs.prompts.append(ids)
            inputs.evidence.append([text])
        return inputs

    def _workload(self, rows: list[Result], warm: list[int]) -> Workload:
        data = {
            "queries": rows,
            "warm": [{"id": "warm", "prompt": warm, "limit": self.limit}],
            "eos": self.tokenizer.eos_token_id,
        }
        return read_workload(
            json.dumps(data).encode(),
            self.search.context,
            self.search.concurrency,
            vocab_size=self.vocab,
        )

    def generate(
        self,
        directory: Path,
        inputs: dict[str, Inputs],
        progress: Callable[[str], None] | None = None,
    ) -> tuple[str, dict[str, str], dict[str, dict[str, Evaluation]]]:
        """Reuse the engine process, never cached responses, across disjoint timed passes."""
        warm, _ = prompt(
            self.tokenizer,
            "Who opened the library?",
            ["Mira opened the library."],
            self.search.context - self.limit,
        )
        rows: dict[tuple[int, ...], Result] = {}
        groups = {}
        for name, prepared in inputs.items():
            batch = []
            for tokens in prepared.prompts:
                row = rows.setdefault(
                    tuple(tokens), {"id": str(len(rows)), "prompt": tokens, "limit": self.limit}
                )
                batch.append(row)
            groups[name] = self._workload(batch, warm)
        dataset = self._workload(list(rows.values()), warm)
        directory.mkdir(mode=0o700)
        (directory / "workload.json").write_bytes(dataset.raw)
        runner = Runner(self.model, dataset, self.search, directory)
        batches = [list(group.limits) for group in groups.values()]
        results = {}
        for index, trial in enumerate(self.search.trials(dataset)):
            if progress:
                progress(f"{directory.name} · {trial.name} · {len(batches)} timed groups")
            raw = runner.capture(trial, index, batches=batches)
            runner.gpu = str(raw["gpu"])
            runs = raw["runs"]
            if len(runs) != len(groups) * self.search.repeats:
                msg = "Incomplete grouped capture."
                raise ValueError(msg)
            results[trial.engine] = {
                name: self._score(
                    inputs[name], workload, [run for run in runs if run["batch"] == j]
                )
                for j, (name, workload) in enumerate(groups.items())
            }
        return runner.gpu, {k: v[0] for k, v in runner.versions.items()}, results

    def _score(self, prepared: Inputs, group: Workload, runs: list[Result]) -> Evaluation:
        summary, responses = measure(
            {"runs": runs},
            group,
            None,
            repeats=self.search.repeats,
            concurrency=self.search.concurrency,
        )
        metrics = summary["metrics"]
        delays = dict(zip(group.limits, prepared.delays, strict=True))
        samples = [s for run in runs for s in run["samples"]]
        latency = [s["elapsed"] + delays[s["id"]] for s in samples]
        predictions = [
            [self.tokenizer.decode(row[k], skip_special_tokens=True) for k in group.limits]
            for row in responses
        ]
        result = evaluate(
            prepared.policy,
            self.cases,
            predictions,
            prepared.evidence,
            list(group.lengths.values()),
            latency=latency,
            seconds=metrics["wall_s"] + prepared.seconds * self.search.repeats,
            stable=summary["quality"]["repeatable"] == len(group.limits),
            limits=metrics["limit_hits"],
        )
        result.stats.update(
            gpu_ms=metrics["p50_ms"],
            prepare_ms=median(prepared.delays),
            ttft_ms=median(s["first"] + delays[s["id"]] for s in samples),
            engine_rate=metrics["requests_per_second"],
            pass_rates=[len(self.cases) / (r["wall"] + prepared.seconds) for r in runs],
        )
        return result
