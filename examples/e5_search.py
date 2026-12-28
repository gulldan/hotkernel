"""Local multilingual E5 translation search. See docs/model-optimization.md."""

from __future__ import annotations

import argparse
import json
import math
import random
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from e5_encoder import PackedEncoder, pack_tokens
from e5_model import load_model
from transformers import AutoTokenizer

if TYPE_CHECKING:
    from collections.abc import Callable

Batch = tuple[str, ...]
Ranking = tuple[torch.Tensor, torch.Tensor]
_TOP = 5
_DIRECTIONS = ("en", "ru")
_INDEX_BATCH = 16


def _validate(rows: list[dict[str, str]], split: int) -> None:
    if not _TOP <= split <= len(rows) - _TOP:
        msg = "Each partition needs at least five pairs"
        raise ValueError(msg)
    for key in _DIRECTIONS:
        values = [row[key].strip() for row in rows]
        if not all(values) or set(values[:split]).intersection(values[split:]):
            msg = "Use nonempty sentence pairs with no overlap between partitions"
            raise ValueError(msg)


def _ranking_views(storage: torch.Tensor, rows: int) -> Ranking:
    # Put the int64 IDs first so they stay aligned even for an odd number of results.
    ids, scores = storage.split([2 * rows * _TOP, rows * _TOP])
    return scores.view(torch.float32).view(rows, _TOP), ids.view(torch.int64).view(rows, _TOP)


def _host_topk(similarities: torch.Tensor) -> Ranking:
    rows = similarities.shape[0]
    storage = torch.empty(3 * rows * _TOP, device=similarities.device, dtype=torch.int32)
    torch.topk(similarities, _TOP, dim=1, out=_ranking_views(storage, rows))
    return _ranking_views(storage.cpu(), rows)


class _RuntimeSearch:
    def __init__(self, task: TranslationSearch, precision: str) -> None:
        self.task = task
        if precision.startswith("trt-"):
            try:
                from e5_export import build_onnx  # noqa: PLC0415 -- optional graph builder
                from e5_tensorrt import TensorRTEncoder, build_plan  # noqa: PLC0415
            except ImportError as exc:
                msg = f"Install onnx and TensorRT in the workload interpreter ({exc})"
                raise NotImplementedError(msg) from exc
            dtype = precision.removeprefix("trt-")
            # Reuse the selected tactics when rebuilding the finalist on held-out inputs.
            if dtype not in task.plans:
                task.plans[dtype] = build_plan(build_onnx(task.model, dtype), task.size)
            self.encoder = TensorRTEncoder(task.plans[dtype], dtype)
        else:
            try:
                from e5_onnx import OnnxEncoder, PortableEncoder  # noqa: PLC0415 -- optional CUDA runtime
            except ImportError as exc:
                msg = f"Install onnx and onnxruntime-gpu in the workload interpreter ({exc})"
                raise NotImplementedError(msg) from exc
            runtime = PortableEncoder if task.portable_onnx else OnnxEncoder
            self.encoder = runtime(task.model, precision)
        self.backend = self.encoder.backend
        self.inputs = {batch: self.encoder.pack(task.tokens(batch)) for batch in task.inputs}

    def __call__(self, batch: Batch) -> Ranking:
        database = self.task.index[batch[0].split("/")[0]]
        inputs = (
            self.inputs[batch]
            if self.task.on_device
            else self.encoder.pack(self.task.tokens(batch))
        )
        similarities = self.encoder(*inputs) @ database.T
        if self.task.on_device:
            return torch.topk(similarities, _TOP, dim=1)
        return _host_topk(similarities)


class _Search:
    def __init__(self, task: TranslationSearch, precision: str) -> None:
        self.task = task
        self.encoder = (
            None
            if precision == "baseline"
            else PackedEncoder(task.model, precision, task.size, graphs=not task.on_device)
        )
        self.backend = self.encoder.backend if self.encoder else "Transformers FP32"

    def __call__(self, batch: Batch) -> Ranking:
        task = self.task
        if self.encoder is None and task.serial_baseline and len(batch) > 1:
            results = [self((key,)) for key in batch]
            return torch.cat([s for s, _ in results]), torch.cat([i for _, i in results])
        database = task.index[batch[0].split("/")[0]]
        if task.on_device:
            dense, packed = task.inputs[batch]
            encoded = (
                self.encoder.encode_device(packed, len(batch))
                if self.encoder
                else task.encode_reference(dense)
            )
            return torch.topk(encoded @ database.T, _TOP, dim=1)
        if self.encoder is None:
            encoded = task.reference([task.queries[key] for key in batch])
            scores, ids = torch.topk(encoded @ database.T, _TOP, dim=1)
            return scores.cpu(), ids.cpu()
        return _host_topk(self.encoder(task.tokens(batch)) @ database.T)


class TranslationSearch:
    """Compare encoders against fixed, independent FP32 indexes in both directions."""

    compensated_fp16 = True

    def __init__(self, args: argparse.Namespace) -> None:
        """Build both reference indexes and query schedules."""
        rows = json.loads(args.pairs.read_text(encoding="utf-8"))
        _validate(rows, args.split)
        self.size = args.batch
        self.serial_baseline = args.compare_serial
        self.portable_onnx = args.portable_onnx
        self.tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        self.model = load_model(args.model).cuda()
        self.plans: dict[str, bytes] = {}
        self.queries: dict[str, str] = {}
        self.index: dict[str, torch.Tensor] = {}
        self.words = args.prefix_words
        self.on_device = args.io == "cuda"
        self.score_atol = args.score_atol
        self.label = self._label()
        self.development = self._partition("dev", rows[: args.split])
        self.heldout = self._partition("test", rows[args.split :])
        if self._query_ids(self.development) & self._query_ids(self.heldout):
            msg = "Tokenized queries overlap across splits. Check truncation and prefixes."
            raise ValueError(msg)

        self.inputs: dict[Batch, tuple[dict[str, torch.Tensor], torch.Tensor]] = {}
        if self.on_device:
            for batch in (*self.development, *self.heldout):
                texts = [self.queries[key] for key in batch]
                self.inputs[batch] = self.padded(texts), pack_tokens(self.tokens(batch))

    def _label(self) -> str:
        mode = "Queue" if self.serial_baseline else "Batch"
        detail = f"{mode} {self.size}"
        if self.size == 1:
            detail = "1 query" if self.words else "Single query"
        if self.words:
            detail += f" · {self.words} words"
        if self.on_device:
            detail += " · GPU I/O"
        name = "E5 portable" if self.portable_onnx else "E5"
        return f"{name} · {detail}"

    def tokens(self, batch: Batch) -> list[list[int]]:
        """Tokenize actual inputs, with no precomputed outputs or right padding."""
        texts = [self.queries[key] for key in batch]
        return list(self.tokenizer(texts, truncation=True, max_length=512)["input_ids"])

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

    def padded(self, texts: list[str]) -> dict[str, torch.Tensor]:
        """Prepare the original Transformers input on CUDA."""
        return dict(
            self.tokenizer(
                texts, max_length=512, truncation=True, padding=True, return_tensors="pt"
            ).to("cuda")
        )

    def reference(self, texts: list[str]) -> torch.Tensor:
        """Encode text with the original FP32 model."""
        return self.encode_reference(self.padded(texts))

    def encode_reference(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Run the model card's masked mean pooling in FP32."""
        state = self.model(**batch).last_hidden_state
        mask = batch["attention_mask"]
        mean = state.masked_fill(~mask[..., None].bool(), 0.0).sum(1) / mask.sum(1)[:, None]
        return F.normalize(mean, dim=1)

    def prepare(self, precision: str) -> _Search | _RuntimeSearch:
        """Keep the same FP32 source weights and prebuilt index for every variant."""
        if precision in {"onnx-fp32", "onnx-fp16", "trt-fp32", "trt-fp16"}:
            return _RuntimeSearch(self, precision)
        return _Search(self, precision)

    def score(self, batch: Batch, output: Ranking) -> dict[str, list[float]]:
        """Return one correct-translation hit and reciprocal rank per query."""
        scores, ids = output
        scores, ids = scores.cpu(), ids.cpu()
        count = len(self.index[batch[0].split("/")[0]])
        if (
            scores.shape != (len(batch), _TOP)
            or ids.shape != scores.shape
            or scores.dtype != torch.float32
            or ids.dtype != torch.int64
            or not torch.isfinite(scores).all()
            or (scores[:, 1:] > scores[:, :-1]).any()
            or (ids < 0).any()
            or (ids >= count).any()
            or (ids.sort().values.diff() == 0).any()
        ):
            msg = "Expected finite sorted top-5 scores and distinct in-range int64 IDs"
            raise ValueError(msg)
        truth = torch.tensor([int(key.split("/")[1]) for key in batch])
        correct = ids == truth[:, None]
        return {
            "hit1": correct[:, 0].float().tolist(),
            "hit5": correct.any(dim=1).float().tolist(),
            "mrr5": (correct / torch.arange(1, _TOP + 1)).sum(dim=1).tolist(),
        }

    def agreement(self, reference: Ranking, candidate: Ranking) -> dict[str, list[float]]:
        """Count exact agreement separately from relevance to the ground truth."""
        match = reference[1] == candidate[1]
        checks: dict[str, list[float]] = {
            "same_top1": match[:, 0].float().tolist(),
            "ranked_top5": match.all(dim=1).float().tolist(),
        }
        if self.score_atol is not None:
            delta = (reference[0] - candidate[0]).abs().amax(dim=1)
            name = f"Score error ≤ {Decimal(str(self.score_atol)):f}"
            checks[name] = (delta <= self.score_atol).float().tolist()
        return checks


def prepare_optimization() -> TranslationSearch:
    """Load local files once before profiling. Use --prefix-words for harder queries."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument(
        "--compare-serial",
        action="store_true",
        help="Compare independent FP32 requests with one batch of already waiting queries.",
    )
    parser.add_argument(
        "--portable-onnx",
        action="store_true",
        help="Run the complete standard ONNX export in ONNX Runtime for comparison with TensorRT.",
    )
    parser.add_argument("--split", type=int, default=128)
    parser.add_argument("--prefix-words", type=int, default=0)
    parser.add_argument(
        "--io",
        choices=("host", "cuda"),
        default="host",
        help="Time text to CPU results, or pretokenized CUDA inputs to CUDA results.",
    )
    parser.add_argument(
        "--score-atol",
        type=float,
        help="Count lists whose five scores stay within this absolute error of FP32.",
    )
    args = parser.parse_args()
    if args.score_atol is not None and not (0 <= args.score_atol < math.inf):
        parser.error("Use a finite nonnegative score tolerance")
    if args.batch < 1 or args.prefix_words < 0:
        parser.error("Use positive --batch and nonnegative --prefix-words")
    if args.compare_serial and (args.io != "host" or args.batch == 1):
        parser.error("--compare-serial needs text input and a batch size greater than one")
    torch.set_float32_matmul_precision("highest")
    return TranslationSearch(args)


def prepare_profile() -> Callable[[], Ranking]:
    """Allow analyze_model to inspect the unmodified reference."""
    task = prepare_optimization()
    reference = task.prepare("baseline")
    return lambda: reference(task.development[0])
