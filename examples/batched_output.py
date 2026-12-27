"""Compare a host read per prediction with a single batched download.

Run `hotkernel --offline analyze examples/batched_output.py --summary` on a CUDA host.
Both variants return the same list of Python integers in batch order.
"""

from collections.abc import Callable
from typing import cast

import torch
from torch.profiler import record_function


def _scores() -> torch.Tensor:
    generator = torch.Generator().manual_seed(42)
    return torch.randn((64, 512), generator=generator).cuda()


def prepare_profile() -> Callable[[], list[int]]:
    """Read each label individually, as in a Python loop that logs predictions."""
    scores = _scores()

    def classify() -> list[int]:
        labels = scores.argmax(dim=1)
        with record_function("postprocess: read labels"):
            return [int(value.item()) for value in labels.unbind()]

    return classify


def prepare_candidate() -> Callable[[], list[int]]:
    """Download all labels together, then materialize the Python list."""
    scores = _scores()

    def classify() -> list[int]:
        labels = scores.argmax(dim=1)
        with record_function("download: batched labels"):
            return cast("list[int]", labels.cpu().tolist())

    return classify


def assert_output(actual: list[int], expected: list[int]) -> None:
    """Require every label and its position to match."""
    if actual != expected:
        msg = "The batched output differs from individual label reads."
        raise ValueError(msg)
