"""Deterministic local passage retrieval and token-budgeted, extractive chat prompts."""

from __future__ import annotations

import re
import sqlite3
import string
from collections import Counter
from dataclasses import dataclass
from typing import Any, Protocol

_INSTRUCTION = (
    "Answer the question using the library excerpts below. "
    "Copy only the shortest exact answer from the text. Do not explain."
)
_PUNCTUATION = str.maketrans("", "", string.punctuation)
_MAX_GRID = 24
_MAX_FRAGMENTS = 32


def words(text: str) -> list[str]:
    """Apply the SQuAD English exact-match normalization."""
    return re.sub(r"\b(a|an|the)\b", " ", text.lower().translate(_PUNCTUATION)).split()


@dataclass(frozen=True)
class Question:
    """Keep the scoring key out of the index and the engine workload."""

    question: str
    documents: list[str]
    answers: list[str]

    def score(self, prediction: str) -> tuple[bool, float]:
        """Take the best match over nonempty references."""
        predicted = words(prediction)
        counts = Counter(predicted)
        exact = False
        best = 0.0
        for answer in self.answers:
            target = words(answer)
            exact |= predicted == target
            matches = sum((counts & Counter(target)).values())
            best = max(best, 2 * matches / (len(predicted) + len(target)))
        return exact, best


def questions(data: dict[str, Any], concurrency: int) -> tuple[list[Question], list[Question]]:
    """Require separate, non-overlapping questions and complete reference labels."""
    seen: set[str] = set()

    def split(name: str) -> list[Question]:
        rows = data.get(name)
        if not isinstance(rows, list) or len(rows) < concurrency:
            msg = "Provide tune and check arrays, each at least as large as concurrency."
            raise ValueError(msg)
        result = []
        for row in rows:
            query = row.get("question")
            documents, answers = row.get("documents"), row.get("answers")
            if (
                not isinstance(query, str)
                or not re.search(r"[^\W_]", query)
                or not _strings(documents)
                or not _strings(answers)
                or not all(map(words, answers))
            ):
                msg = "Each case needs a question, documents and nonempty reference answers."
                raise ValueError(msg)
            key = " ".join(re.findall(r"[^\W_]+", query.casefold()))
            if key in seen:
                msg = "Use distinct questions within and across tune and check."
                raise ValueError(msg)
            seen.add(key)
            result.append(Question(query, documents, answers))
        return result

    return split("tune"), split("check")


def _strings(items: object) -> bool:
    return (
        isinstance(items, list)
        and bool(items)
        and all(isinstance(item, str) and item.strip() for item in items)
    )


@dataclass(frozen=True, order=True)
class Policy:
    """Upper bounds on context tokens and retrieved passages."""

    context: int
    fragments: int


def grid(
    contexts: list[int], counts: list[int], max_model_len: int, output_tokens: int
) -> list[Policy]:
    """Limit the product before any model or index is loaded."""
    if (
        not contexts
        or not counts
        or type(output_tokens) is not int
        or output_tokens <= 0
        or not all(type(x) is int and output_tokens < x <= max_model_len for x in contexts)
        or not all(type(k) is int and 1 <= k <= _MAX_FRAGMENTS for k in counts)
        or len(contexts) * len(counts) > _MAX_GRID
        or len(set(contexts)) != len(contexts)
        or len(set(counts)) != len(counts)
    ):
        msg = (
            "Use at most 24 distinct combinations. Each context must exceed the positive "
            "output allowance and fit max_model_len. Choose 1-32 fragments."
        )
        raise ValueError(msg)
    return sorted(Policy(size, k) for size in contexts for k in counts)


class Library:
    """Index one document collection once. Break BM25 ties by input position."""

    def __init__(self, documents: list[str]) -> None:
        """Build a local FTS5 index for this question set."""
        self.db = sqlite3.connect(":memory:")
        try:
            self.db.execute(
                "CREATE VIRTUAL TABLE library USING fts5(body, tokenize='porter unicode61')"
            )
            self.db.executemany(
                "INSERT INTO library(body) VALUES (?)", [(text,) for text in documents]
            )
            self.db.commit()
        except sqlite3.Error as exc:
            self.close()
            msg = "Could not index the documents. Check SQLite FTS5 support."
            raise ValueError(msg) from exc

    def search(self, question: str, count: int) -> list[str]:
        """Use only literal terms, including for input containing FTS operators."""
        terms = dict.fromkeys(re.findall(r"[^\W_]+", question.lower()))
        expression = " OR ".join(f'"{term}"' for term in terms)
        if not expression:
            return []
        rows = self.db.execute(
            "SELECT body FROM library WHERE library MATCH ? ORDER BY bm25(library), rowid LIMIT ?",
            (expression, count),
        )
        return [row[0] for row in rows]

    def close(self) -> None:
        """Release this collection's in-memory index."""
        self.db.close()


class ChatTokenizer(Protocol):
    """The subset of a chat tokenizer needed for prompt packing."""

    def apply_chat_template(
        self, messages: list[dict[str, str]], *, tokenize: bool, add_generation_prompt: bool
    ) -> str:
        """Render the checkpoint-specific chat template."""
        ...

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        """Encode the rendered prompt."""
        ...


def prompt(
    tokenizer: ChatTokenizer, question: str, passages: list[str], budget: int
) -> tuple[list[int], list[str]]:
    """Preserve the question, chat template and response allowance at every size."""

    def encode(parts: list[str]) -> list[int]:
        text = _INSTRUCTION + "\n\n" + "\n\n".join(parts) + "\n\nQuestion: " + question
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True
        )
        return tokenizer.encode(rendered, add_special_tokens=False)

    while len(passages) > 1:
        ids = encode(passages)
        if len(ids) <= budget:
            return ids, passages
        passages = passages[:-1]
    ids = encode(passages)
    if len(ids) <= budget:
        return ids, passages
    if not passages or len(encode([])) >= budget:
        msg = "Increase the smallest context. The question and chat template leave no room."
        raise ValueError(msg)
    text = passages[0]
    low, high = 0, len(text)
    while low + 1 < high:
        mid = (low + high) // 2
        if len(encode([text[:mid]])) <= budget:
            low = mid
        else:
            high = mid
    return encode([text[:low]]), [text[:low]]
