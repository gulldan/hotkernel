"""Plain operation names shared by terminal and browser reports."""

import re

_NAMES = {
    "memset": "Memory fill",
    "silu_kernel": "SiLU activation",
    "layer_norm": "Layer normalization",
    "cudafunctor_add": "Element-wise addition",
    "elementwise_kernel": "Element-wise operation",
}


def short_kernel_name(name: str) -> str:
    """Shorten a demangled kernel name to the kernel's own identifier.

    'void at::native::elementwise_kernel<(int)128, ...>(int, T3)' -> 'elementwise_kernel';
    Triton names ('rmsnorm_fwd_kernel') come back unchanged.
    """
    junk = {"void", "std", "type", "enable_if", "internal", "anonymous", "namespace"}
    # identifiers (with namespaces) that open a template or call: the first non-junk one is
    # the kernel; cuBLAS names start with `std::enable_if<...>::type internal::gemvx::kernel<`.
    for cand in re.findall(r"((?:[A-Za-z_]\w*::)*[A-Za-z_]\w*)\s*[<(]", name):
        parts = str(cand).split("::")
        if parts[-1] in junk or parts[0] == "std":
            continue
        return "::".join(parts[-2:]) if parts[-1] == "kernel" and len(parts) > 1 else parts[-1]
    return name.strip()[:60]


def kernel_label(name: str, *, compact: bool = False) -> str | None:
    """Describe a known kernel, preserving the tile size that distinguishes GEMM variants."""
    name = name.lower()
    if "memcpy" in name:
        return _copy_label(name, compact=compact)
    if "gemm" in name:
        tile = re.search(r"(?:_|^)(\d+)x(\d+)(?:_|$)", name)
        if tile and compact:
            return f"Matmul {tile[1]}\N{MULTIPLICATION SIGN}{tile[2]}"
        size = f" · {tile[1]} \N{MULTIPLICATION SIGN} {tile[2]}" if tile else ""
        return "Matrix multiplication" + size
    if compact and (label := _compact_label(name)) is not None:
        return label
    return next((title for key, title in _NAMES.items() if key in name), None)


def _copy_label(name: str, *, compact: bool) -> str:
    for code, direction in (("memcpy dtoh", "GPU → CPU"), ("memcpy htod", "CPU → GPU")):
        if code in name:
            return direction if compact else f"Memory copy · {direction}"
    return "Memory copy"


def _compact_label(name: str) -> str | None:
    if "argmaxops" in name:
        return "Argmax"
    if "elementwise_kernel" in name:
        for symbol, label in (
            ("direct_copy_kernel", "Copy or cast"),
            ("cudafunctoronself_add", "Add"),
            ("sigmoid_kernel", "Sigmoid"),
            ("tanh_kernel", "Tanh"),
            ("mulfunctor", "Multiply"),
            ("cudafunctor_add", "Add"),
            ("silu_kernel", "SiLU activation"),
        ):
            if symbol in name:
                return label
        return "Element-wise"
    return None


def nsight_label(name: str) -> str:
    """Give a capture, event and comparison row the same compact operation name."""
    if (label := kernel_label(name, compact=True)) is not None:
        return label
    short = short_kernel_name(name)
    return {"fused_kernel": "Fused", "conv_kernel": "Conv"}.get(short, short)
