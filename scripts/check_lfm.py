"""Check the LFM2 benchmark against greedy Transformers generation and alternate graph inputs."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from transformers import GenerationConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))

from lfm_generate import prepare_optimization

if TYPE_CHECKING:
    from lfm_generate import Batch, Continuation


def _reference(task: Continuation, batch: Batch) -> torch.Tensor:
    ids = task.inputs[batch]
    baseline = task.prepare("baseline")(batch)
    config = task.model.config
    options = GenerationConfig(
        use_cache=True,
        do_sample=False,
        max_new_tokens=task.generated_tokens_per_sample,
        pad_token_id=config.pad_token_id,
        eos_token_id=config.eos_token_id,
    )
    response = task.model.generate(input_ids=ids, generation_config=options)[:, task.length :]
    # Standard generation stops at EOS. The timed benchmark keeps going to a fixed length.
    torch.testing.assert_close(baseline[:, : response.shape[1]], response, rtol=0, atol=0)
    return baseline


def main() -> None:
    """Exercise both decode paths, cache reset, output lifetime and rejection of one changed ID."""
    with torch.inference_mode():
        task = prepare_optimization()
        a, b = task.development[:2]
        before, other = _reference(task, a), _reference(task, b)
        altered = before.clone()
        altered[0, -1] += 1
        if task.agreement(before, altered) != {"exact_sequence": [0.0]}:
            msg = "A mismatched final token must fail agreement"
            raise AssertionError(msg)
        for variant in task.default_variants:
            generate = task.prepare(variant)
            first, second, repeated = generate(a), generate(b), generate(a)
            for got, expected in ((first, before), (second, other), (repeated, before)):
                torch.testing.assert_close(got, expected, rtol=0, atol=0)
            count = task.generated_tokens_per_sample
            print(f"{generate.backend} · {task.length} in · {count} out · exact")
            del generate


if __name__ == "__main__":
    main()
