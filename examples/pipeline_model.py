"""Compare two ways to classify a batch of synthetic grayscale patches.

Run `hotkernel --offline analyze examples/pipeline_model.py --summary` on a CUDA host.
Both variants start with CPU image bytes and return one class index per patch on the CPU.
"""

from collections.abc import Callable

import torch
from torch.profiler import record_function

ROOFLINE = {"dtype": "fp32"}


def _batch() -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(17)
    images = torch.randint(256, (2048, 32, 32), dtype=torch.uint8, generator=generator)
    weights = torch.randn(32 * 32, 1024, generator=generator) / 32
    return images, weights.cuda()


def _normalize(images: torch.Tensor) -> torch.Tensor:
    return images.flatten(1).float().sub_(128).mul_(1 / 128)


def prepare_profile() -> Callable[[], torch.Tensor]:
    """Upload normalized floats and download every class score for CPU selection."""
    images, weights = _batch()

    def classify() -> torch.Tensor:
        with record_function("preprocess"):
            features = _normalize(images)
        with record_function("upload"):
            inputs = features.cuda()
        with record_function("inference"):
            scores = (inputs @ weights).sigmoid_()
        with record_function("download"):
            host_scores = scores.cpu()
        with record_function("postprocess"):
            return host_scores.argmax(dim=1)

    return classify


def prepare_candidate() -> Callable[[], torch.Tensor]:
    """Upload raw bytes and select classes on the GPU before returning the indices."""
    images, weights = _batch()

    def classify() -> torch.Tensor:
        with record_function("upload"):
            inputs = images.cuda()
        with record_function("normalize on GPU"):
            features = _normalize(inputs)
        with record_function("inference"):
            scores = (features @ weights).sigmoid_()
        with record_function("classify on GPU"):
            indices = scores.argmax(dim=1)
        with record_function("download"):
            return indices.cpu()

    return classify


def assert_output(actual: torch.Tensor, expected: torch.Tensor) -> None:
    """Require exact agreement on all class indices."""
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
