"""Fixed-length greedy continuation of local text with LFM2.5. See docs/model-optimization.md."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING, cast

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

if TYPE_CHECKING:
    from collections.abc import Callable

    from lfm_decode import FusedDecoder

Batch = tuple[str, ...]
_MAX_STEPS = 64


def _generate(
    model: torch.nn.Module,
    prompt: torch.Tensor,
    count: int,
    decoder: FusedDecoder | None,
) -> torch.Tensor:
    result = model(prompt, use_cache=True, logits_to_keep=1)
    cache = result.past_key_values
    output = [result.logits.argmax(-1)]
    for step in range(count - 1):
        if decoder is None:
            result = model(output[-1], past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = result.past_key_values
            logits = result.logits
        else:
            logits = decoder(output[-1], cache, prompt.shape[1] + step)
        output.append(logits.argmax(-1))
    return torch.cat(output, dim=1)


class _Generator:
    def __init__(self, task: Continuation, variant: str) -> None:
        self.task = task
        self.decoder = None
        self.graph = None
        self.backend = task.reference_label
        if variant == "baseline":
            return
        if variant not in task.default_variants:
            msg = f"Unsupported variant {variant} for this continuation length"
            raise NotImplementedError(msg)
        if variant == "cuda-graph-fused":
            from lfm_decode import FusedDecoder  # noqa: PLC0415 -- Triton is optional

            self.decoder = FusedDecoder(task.model, task.length + task.generated_tokens_per_sample)
            self.backend += " · fused decode"
        self.backend += " · full CUDA Graph"
        self.prompt = task.inputs[task.development[0]].clone()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self._run(self.prompt)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.tokens = self._run(self.prompt)
        torch.cuda.current_stream().wait_stream(stream)

    def _run(self, prompt: torch.Tensor) -> torch.Tensor:
        return _generate(
            self.task.model, prompt, self.task.generated_tokens_per_sample, self.decoder
        )

    def __call__(self, batch: Batch) -> torch.Tensor:
        prompt = self.task.inputs[batch]
        if self.graph is None:
            return self._run(prompt)
        # The graph includes prefill with a fresh cache. Only the input and output storage persist.
        self.prompt.copy_(prompt)
        self.graph.replay()
        return self.tokens.clone()


def _examples(path: Path, tokenizer: AutoTokenizer, length: int) -> list[list[int]]:
    texts = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(texts, list)
        or not texts
        or not all(isinstance(t, str) and t.strip() for t in texts)
    ):
        msg = "Provide a JSON array of nonempty text strings"
        raise ValueError(msg)
    rows = cast("list[list[int]]", tokenizer(texts)["input_ids"])
    if any(len(row) <= length for row in rows):
        msg = "Every text must include the prompt and at least one next token"
        raise ValueError(msg)
    if len({tuple(row[:length]) for row in rows}) != len(rows):
        msg = "Use distinct tokenized prompts across both splits"
        raise ValueError(msg)
    return rows


class Continuation:
    """Compare one GPU-resident request at a time against cached Transformers inference."""

    reference_label = "Transformers BF16"
    require_exact_agreement = True

    def __init__(self, args: argparse.Namespace) -> None:
        """Prepare the labels and split the fixed-width prompts before timing."""
        self.length = args.prompt_tokens
        self.generated_tokens_per_sample = args.tokens
        self.default_variants = (
            ("cuda-graph",) if args.tokens == 1 else ("cuda-graph", "cuda-graph-fused")
        )
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        rows = _examples(args.texts, tokenizer, self.length)
        if not 0 < args.split < len(rows):
            msg = "--split must leave a nonempty development and held-out set"
            raise ValueError(msg)
        batches: list[Batch] = [(str(i),) for i in range(len(rows))]
        self.development, self.heldout = batches[: args.split], batches[args.split :]
        prompts = torch.tensor(
            [row[: self.length] for row in rows], device="cuda", dtype=torch.long
        )
        self.inputs = dict(zip(batches, prompts.split(1), strict=True))
        self.targets = {batch: row[self.length] for batch, row in zip(batches, rows, strict=True)}
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                args.model, dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa"
            )
            .eval()
            .cuda()
        )
        config = self.model.config
        if (
            config.model_type != "lfm2"
            or self.length + args.tokens > config.max_position_embeddings
        ):
            msg = "Expected an LFM2 checkpoint and a request within its context window"
            raise ValueError(msg)
        self.label = f"{args.name} · {self.length} in · {args.tokens} out"

    def prepare(self, variant: str) -> _Generator:
        """Build a fresh replay buffer for each candidate."""
        return _Generator(self, variant)

    def score(self, batch: Batch, output: torch.Tensor) -> dict[str, list[float]]:
        """Evaluate the actual continuation token immediately after the prompt."""
        if output.shape != (1, self.generated_tokens_per_sample) or output.dtype != torch.long:
            msg = "Expected one complete sequence of generated int64 token IDs"
            raise ValueError(msg)
        return {"next_token_accuracy": [float(output[0, 0].item() == self.targets[batch])]}

    def agreement(self, reference: torch.Tensor, candidate: torch.Tensor) -> dict[str, list[float]]:
        """Reject a single changed token, including changes after an EOS token."""
        return {"exact_sequence": [float(torch.equal(reference, candidate))]}


def _arguments(*, profiling: bool = False) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--name", default="LFM2")
    parser.add_argument("--texts", type=Path, required=True)
    parser.add_argument("--split", type=int, default=48)
    parser.add_argument("--prompt-tokens", type=int, default=24)
    parser.add_argument("--tokens", type=int, default=32)
    if profiling:
        parser.add_argument(
            "--profile-variant",
            default="baseline",
            choices=("baseline", "cuda-graph", "cuda-graph-fused"),
        )
    args = parser.parse_args()
    if not 1 <= args.tokens <= _MAX_STEPS or args.prompt_tokens < 1:
        parser.error(f"Use 1 to {_MAX_STEPS} generated tokens and a positive prompt length")
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        msg = "This benchmark requires native CUDA BF16 support"
        raise RuntimeError(msg)
    return args


def prepare_optimization() -> Continuation:
    """Load a local LFM2-family checkpoint and an ordered collection of texts."""
    return Continuation(_arguments())


def prepare_profile() -> Callable[[], torch.Tensor]:
    """Reprofile the reference or a verified graph in a fresh analyze_model worker."""
    args = _arguments(profiling=True)
    task = Continuation(args)
    generate = task.prepare(args.profile_variant)
    return lambda: generate(task.development[0])
