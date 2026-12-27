"""Local multilingual E5 translation search. See docs/model-optimization.md."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from e5_encoder import PackedEncoder
from transformers import AutoModel, AutoTokenizer

if TYPE_CHECKING:
    from collections.abc import Callable

Batch = tuple[str, ...]
Ranking = tuple[torch.Tensor, torch.Tensor]
_TOP = 5
_DIRECTIONS = ("en", "ru")
_INDEX_BATCH = 16
_WIDTH = 768
_LAYERS = 12
_HEADS = 12


def _validate(rows: list[dict[str, str]], split: int) -> None:
    if not _TOP <= split <= len(rows) - _TOP:
        msg = "Each partition needs at least five pairs"
        raise ValueError(msg)
    for key in _DIRECTIONS:
        values = [row[key].strip() for row in rows]
        if not all(values) or set(values[:split]).intersection(values[split:]):
            msg = "Use nonempty sentence pairs with no overlap between partitions"
            raise ValueError(msg)


class _Search:
    def __init__(self, task: TranslationSearch, precision: str) -> None:
        self.task = task
        self.encoder = (
            None if precision == "baseline" else PackedEncoder(task.model, precision, task.size)
        )
        self.backend = self.encoder.backend if self.encoder else "Transformers FP32"

    def __call__(self, batch: Batch) -> Ranking:
        task = self.task
        texts = [task.queries[key] for key in batch]
        if self.encoder:
            ids = task.tokenizer(texts, truncation=True, max_length=512)["input_ids"]
            encoded = self.encoder(ids)
        else:
            encoded = task.reference(texts)
        database = task.index[batch[0].split("/")[0]]
        scores, ids = torch.topk(encoded @ database.T, _TOP, dim=1)
        return scores.cpu(), ids.cpu()


class TranslationSearch:
    """Compare encoders against fixed, independent FP32 indexes in both directions."""

    def __init__(self, args: argparse.Namespace) -> None:
        """Build both reference indexes and query schedules."""
        rows = json.loads(args.pairs.read_text(encoding="utf-8"))
        _validate(rows, args.split)
        self.size = args.batch
        self.tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        self.model = (
            AutoModel.from_pretrained(args.model, local_files_only=True, dtype=torch.float32)
            .eval()
            .cuda()
        )
        config = self.model.config
        if (
            config.model_type,
            config.hidden_size,
            config.num_hidden_layers,
            config.num_attention_heads,
            config.hidden_act,
            config.pad_token_id,
        ) != ("xlm-roberta", _WIDTH, _LAYERS, _HEADS, "gelu", 1):
            msg = "Use the multilingual-e5-base checkpoint"
            raise ValueError(msg)
        self.queries: dict[str, str] = {}
        self.index: dict[str, torch.Tensor] = {}
        self.words = args.prefix_words
        detail = f"{self.words} words" if self.words else f"batch {self.size}"
        self.label = f"E5 · {detail}"
        self.development = self._partition("dev", rows[: args.split])
        self.heldout = self._partition("test", rows[args.split :])
        if self._query_ids(self.development) & self._query_ids(self.heldout):
            msg = "Tokenized queries overlap across splits. Check truncation and prefixes."
            raise ValueError(msg)

    def _query_ids(self, batches: list[Batch]) -> set[tuple[int, ...]]:
        texts = [self.queries[key] for batch in batches for key in batch]
        return set(map(tuple, self.tokenizer(texts, truncation=True, max_length=512)["input_ids"]))

    def _partition(self, name: str, pairs: list[dict[str, str]]) -> list[Batch]:
        rng = random.Random(42)  # noqa: S311 -- reproducible batch order
        batches = []
        for lang, target in [("ru", "en"), ("en", "ru")]:
            label = f"{name}-{lang}"
            documents = ["query: " + pair[target] for pair in pairs]
            self.index[label] = torch.cat(
                [
                    self.reference(documents[i : i + _INDEX_BATCH])
                    for i in range(0, len(pairs), _INDEX_BATCH)
                ]
            )
            order = []
            for i, pair in enumerate(pairs):
                key = f"{label}/{i}"
                text = pair[lang]
                if self.words:
                    text = " ".join(text.split()[: self.words])
                self.queries[key] = "query: " + text
                order.append(key)
            rng.shuffle(order)
            batches.extend(tuple(order[i : i + self.size]) for i in range(0, len(order), self.size))
        rng.shuffle(batches)
        return batches

    def reference(self, texts: list[str]) -> torch.Tensor:
        """Run the model card's masked mean pooling in FP32."""
        batch = self.tokenizer(
            texts, max_length=512, truncation=True, padding=True, return_tensors="pt"
        ).to("cuda")
        state = self.model(**batch).last_hidden_state
        mask = batch["attention_mask"]
        mean = state.masked_fill(~mask[..., None].bool(), 0.0).sum(1) / mask.sum(1)[:, None]
        return F.normalize(mean, dim=1)

    def prepare(self, precision: str) -> _Search:
        """Keep the same FP32 source weights and prebuilt index for every variant."""
        return _Search(self, precision)

    @staticmethod
    def score(batch: Batch, output: Ranking) -> dict[str, list[float]]:
        """Return one correct-translation hit and reciprocal rank per query."""
        scores, ids = output
        if not torch.isfinite(scores).all():
            msg = "Non-finite retrieval score"
            raise ValueError(msg)
        truth = torch.tensor([int(key.split("/")[1]) for key in batch])
        correct = ids == truth[:, None]
        return {
            "hit1": correct[:, 0].float().tolist(),
            "hit5": correct.any(dim=1).float().tolist(),
            "mrr5": (correct / torch.arange(1, _TOP + 1)).sum(dim=1).tolist(),
        }

    @staticmethod
    def agreement(reference: Ranking, candidate: Ranking) -> dict[str, list[float]]:
        """Count exact agreement separately from relevance to the ground truth."""
        match = reference[1] == candidate[1]
        return {
            "same_top1": match[:, 0].float().tolist(),
            "ranked_top5": match.all(dim=1).float().tolist(),
        }


def prepare_optimization() -> TranslationSearch:
    """Load local files once before profiling. Use --prefix-words for harder queries."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--split", type=int, default=128)
    parser.add_argument("--prefix-words", type=int, default=0)
    args = parser.parse_args()
    if args.batch < 1 or args.prefix_words < 0:
        parser.error("Use positive --batch and nonnegative --prefix-words")
    return TranslationSearch(args)


def prepare_profile() -> Callable[[], Ranking]:
    """Allow analyze_model to inspect the unmodified reference."""
    task = prepare_optimization()
    reference = task.prepare("baseline")
    return lambda: reference(task.development[0])
