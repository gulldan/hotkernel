"""Plain operation names shared by terminal and browser reports."""

import re

_NAMES = {
    "memcpy": "Memory copy",
    "memset": "Memory fill",
    "silu_kernel": "SiLU activation",
    "layer_norm": "Layer normalization",
    "cudafunctor_add": "Element-wise addition",
    "elementwise_kernel": "Element-wise operation",
}


def kernel_label(name: str) -> str | None:
    """Describe a known kernel, preserving the tile size that distinguishes GEMM variants."""
    name = name.lower()
    if "gemm" in name:
        tile = re.search(r"(?:_|^)(\d+)x(\d+)(?:_|$)", name)
        size = f" · {tile[1]} \N{MULTIPLICATION SIGN} {tile[2]}" if tile else ""
        return "Matrix multiplication" + size
    return next((title for key, title in _NAMES.items() if key in name), None)
