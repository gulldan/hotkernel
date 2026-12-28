"""Optional extractive QA using local safetensors and a fast tokenizer."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path

_MAX_SPAN = 32


def best_span(
    sequence: list[int | None], start: list[float], end: list[float]
) -> tuple[float, int, int]:
    """Find the highest scoring ordered span wholly inside the passage in linear time."""
    best = (-math.inf, 0, 0)
    queue: deque[int] = deque()
    for j, part in enumerate(sequence):
        if part != 1:
            queue.clear()
            continue
        while queue and queue[0] <= j - _MAX_SPAN:
            queue.popleft()
        while queue and start[queue[-1]] < start[j]:
            queue.pop()
        queue.append(j)
        i = queue[0]
        score = start[i] + end[j] - start[0] - end[0]
        if not math.isfinite(score):
            msg = "Nonfinite reader score."
            raise ValueError(msg)
        if score > best[0]:
            best = (score, i, j)
    return best


def local_tokenizer(model: Path) -> Any:  # noqa: ANN401 -- optional Transformers type
    """Never resolve a Hub name or load custom Python from a model."""
    from transformers import AutoTokenizer  # noqa: PLC0415

    return AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=False)


@dataclass
class _Span:
    answer: str
    score: float
    tokens: int
    evidence: list[str]

    def combine(self, other: _Span) -> _Span:
        best, rest = (other, self) if other.score > self.score else (self, other)
        return _Span(
            best.answer, best.score, self.tokens + other.tokens, best.evidence + rest.evidence
        )


class Reader:
    """Compare extractive answers independently of either generative serving engine."""

    def __init__(self, path: Path, *, margin: float | None = None) -> None:
        """Load a trusted local model and reject randomly initialized weights."""
        import torch  # noqa: PLC0415
        from transformers import AutoModelForQuestionAnswering  # noqa: PLC0415

        self.margin = margin
        self.tokenizer = local_tokenizer(path)
        model, info = AutoModelForQuestionAnswering.from_pretrained(
            path,
            dtype=torch.float16,
            use_safetensors=True,
            local_files_only=True,
            trust_remote_code=False,
            output_loading_info=True,
        )
        if info["missing_keys"] or not self.tokenizer.is_fast:
            msg = "Use a trained extractive QA checkpoint and a fast tokenizer."
            raise ValueError(msg)
        self.model = model.eval().to("cuda:0")
        self.window = min(self.tokenizer.model_max_length, model.config.max_position_embeddings)

    def extract(
        self, requests: list[tuple[str, list[str]]], context: int
    ) -> list[tuple[str, int, list[str]]]:
        """Optionally skip lower-ranked passages on a sufficiently strong first match."""
        if self.margin is None or all(len(docs) <= 1 for _, docs in requests):
            results = self._batch(requests, context)
        else:
            results = self._batch([(q, docs[:1]) for q, docs in requests], context)
            remaining = {}
            for i, (question, docs) in enumerate(requests):
                if len(docs) > 1 and results[i].score < self.margin:
                    remaining[i] = (question, docs[1:])
            if remaining:
                more = self._batch(list(remaining.values()), context)
                for i, row in zip(remaining, more, strict=True):
                    results[i] = results[i].combine(row)
        return [(r.answer, r.tokens, r.evidence) for r in results]

    def _batch(self, requests: list[tuple[str, list[str]]], context: int) -> list[_Span]:
        import torch  # noqa: PLC0415

        pairs = [(q, d) for q, docs in requests for d in docs]
        if not pairs:
            return [_Span("", -math.inf, 0, []) for _ in requests]
        batch = self.tokenizer(
            [q for q, _ in pairs],
            [d for _, d in pairs],
            padding=True,
            truncation="only_second",
            max_length=context,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        offsets = batch.pop("offset_mapping").tolist()
        lengths = batch["attention_mask"].sum(dim=1).tolist()
        with torch.inference_mode():
            output = self.model(**batch.to("cuda:0"))
            starts, ends = torch.stack([output.start_logits, output.end_logits]).float().tolist()
        predictions = []
        index = 0
        for _, passages in requests:
            score, answer, tokens = -math.inf, "", 0
            evidence = []
            winner = 0
            for passage in passages:
                seq = batch.sequence_ids(index)
                margin, i, j = best_span(seq, starts[index], ends[index])
                spans = offsets[index]
                tokens += int(lengths[index])
                if margin == -math.inf:
                    msg = "The reader window must leave room for a passage."
                    raise ValueError(msg)
                last = len(seq) - 1 - seq[::-1].index(1)
                evidence.append(passage[spans[seq.index(1)][0] : spans[last][1]])
                if margin > score:
                    winner = len(evidence) - 1
                    score = margin
                    answer = passage[spans[i][0] : spans[j][1]]
                index += 1
            if winner:
                evidence.insert(0, evidence.pop(winner))
            predictions.append(_Span(answer, score, tokens, evidence))
        return predictions
