"""Freeze private, local chat turns into a token-level serving workload."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Protocol

from hotkernel.serving.plan import read_workload


class Tokenizer(Protocol):
    """Subset of the tokenizer interface needed to prepare a text request."""

    eos_token_id: int | None

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None,
        add_generation_prompt: bool,
        tokenize: bool,
    ) -> str:
        """Render the checkpoint's native chat format."""
        ...

    def encode(self, text: str, *, add_special_tokens: bool, truncation: bool) -> list[int]:
        """Return all input token IDs."""
        ...


def _encode(row: dict[str, Any], tokenizer: Tokenizer) -> dict[str, Any]:
    messages = row["messages"]
    if not isinstance(messages, list) or not messages:
        msg = "Provide a nonempty messages array ending before the answer to generate."
        raise ValueError(msg)
    text = tokenizer.apply_chat_template(
        messages,
        tools=row.get("tools"),
        add_generation_prompt=True,
        tokenize=False,
    )
    ids = tokenizer.encode(text, add_special_tokens=False, truncation=False)
    return {
        **{k: row[k] for k in ("id", "limit", "category", "scope") if k in row},
        "prompt": ids,
    }


def prepare(
    source: Path, output: Path, tokenizer: Tokenizer, context: int, *, eos: int | None = None
) -> None:
    """Encode complete requests without placing references in the worker input."""
    data = json.loads(source.read_bytes())
    snapshot = {
        "eos": tokenizer.eos_token_id if eos is None else eos,
        **{key: [_encode(row, tokenizer) for row in data[key]] for key in ("warm", "queries")},
    }
    raw = json.dumps(snapshot, separators=(",", ":")).encode("utf-8")
    workload = read_workload(raw, context, 1, by_category=True)
    with output.open("xb") as file:
        output.chmod(0o600)
        file.write(workload.raw)
    stats = workload.context_stats()
    print(
        f"{len(workload.limits)} prompts across {len(workload.groups)} tasks. "
        f"Median input {stats['input_p50']:g} tokens. "
        f"Largest request including output budget {stats['max_requested']} of {context} tokens."
    )
    print(f"SHA-256 {workload.digest}")


def main() -> None:
    """Use the selected checkpoint's native template and a user-confirmed context limit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Trusted local checkpoint directory.")
    parser.add_argument("source", type=Path, help="Local JSON with warm and queries arrays.")
    parser.add_argument("output", type=Path, help="A fresh private JSON file.")
    parser.add_argument("--context", type=int, required=True, help="Input plus generation budget.")
    parser.add_argument("--eos", type=int, help="Override the tokenizer's single end token ID.")
    args = parser.parse_args()
    if not args.model.is_dir():
        parser.error("Choose an existing local checkpoint directory.")
    from transformers import AutoTokenizer  # noqa: PLC0415 -- optional dependency

    tokenizer = AutoTokenizer.from_pretrained(
        args.model.resolve(), local_files_only=True, trust_remote_code=False
    )
    try:
        prepare(args.source, args.output, tokenizer, args.context, eos=args.eos)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.error(f"Cannot prepare workload. {exc}")


if __name__ == "__main__":
    main()
