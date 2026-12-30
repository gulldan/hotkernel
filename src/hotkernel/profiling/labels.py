"""Plain operation names shared by terminal and browser reports."""

import re
from functools import lru_cache

_FUSED = {"_add_norm": "Add + normalization", "_compensated_gemm": "Compensated matmul"}
_NAMES = {
    "memset": "Memory fill",
    "silu_kernel": "SiLU activation",
    "layer_norm": "Layer normalization",
    "cudafunctor_add": "Element-wise addition",
    "elementwise_kernel": "Element-wise operation",
}
CONVOLUTION = re.compile(r"conv(?:olution|[123]d|_|$|\b)|(?:dgrad|wgrad|fprop)_")
NORMALIZATION = re.compile(
    r"(?:layer|rms|group|batch|instance)_?norm|normalization|softmax|"
    r"(?<![a-z0-9])add_norm(?![a-z0-9])"
)
_POINTWISE = {
    "bias": "Bias",
    "biasadd": "Bias",
    "addbias": "Bias",
    "add": "Add",
    "sub": "Subtract",
    "mul": "Multiply",
    "div": "Divide",
    "offset": "Offset",
    "scale": "Scale",
    "cast": "Cast",
    "relu": "ReLU",
    "silu": "SiLU",
    "gelu": "GELU",
    "swish": "Swish",
    "sigmoid": "Sigmoid",
    "tanh": "Tanh",
}
_OPERATOR = re.compile(
    r"(?<![a-z0-9])(bias_add|add_bias|"
    + "|".join(_POINTWISE)
    + r")(?:kernel|functor|op)?(?![a-z0-9])"
)
_UNSAFE = re.compile(
    r"backward|scatter|gather|atomic|random|dropout|masked|index_put|leaky_relu|hard_?sigmoid|"
    r"(?<![a-z0-9])(?:bwd|dgrad|wgrad|grad|rng|fill|reduce|sort|compare|argmax)(?![a-z0-9])"
)


@lru_cache(maxsize=4096)
def pointwise_op(name: str) -> str | None:
    """Identify a single operation, declining ambiguous or already combined kernels."""
    lower = name.lower()
    if _UNSAFE.search(lower) or NORMALIZATION.search(lower):
        return None
    if "direct_copy_kernel" in lower:
        return "Copy or cast"
    operations = {_POINTWISE[match[1].replace("_", "")] for match in _OPERATOR.finditer(lower)}
    return operations.pop() if len(operations) == 1 else None


def short_kernel_name(name: str) -> str:
    """Shorten a demangled kernel name to the kernel's own identifier.

    'void at::native::elementwise_kernel<(int)128, ...>(int, T3)' -> 'elementwise_kernel';
    Triton names ('rmsnorm_fwd_kernel') come back unchanged.
    """
    # Return-type constraints may name a different templated function before the kernel.
    if "enable_if<" in name and (prefix := re.search(r">::type\s+(?=[\w:]+\s*[<(])", name)):
        name = name[prefix.end() :]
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
    if compact and CONVOLUTION.search(name):
        return "Conv"
    if name in _FUSED:
        return _FUSED[name]
    if "gemm" in name:
        tile = re.search(r"(?:_|^)(\d+)x(\d+)(?:_|$)", name)
        if tile and compact:
            return f"Matmul {tile[1]}\N{MULTIPLICATION SIGN}{tile[2]}"
        size = f" · {tile[1]} \N{MULTIPLICATION SIGN} {tile[2]}" if tile else ""
        return "Matrix multiplication" + size
    label = _compact_label(name) if compact else None
    return label or next((title for key, title in _NAMES.items() if key in name), None)


def _copy_label(name: str, *, compact: bool) -> str:
    for code, direction in (("memcpy dtoh", "GPU → CPU"), ("memcpy htod", "CPU → GPU")):
        if code in name:
            return direction if compact else f"Memory copy · {direction}"
    return "Memory copy"


def _compact_label(name: str) -> str | None:
    if "argmaxops" in name:
        return "Argmax"
    if "elementwise_kernel" in name or "triton_poi_" in name:
        op = pointwise_op(name)
        return "SiLU activation" if op == "SiLU" else op or "Element-wise"
    if "kernel" in name or "functor" in name:
        return pointwise_op(name)
    return None


def nsight_label(name: str) -> str:
    """Give a capture, event and comparison row the same compact operation name."""
    if (label := kernel_label(name, compact=True)) is not None:
        return label
    short = short_kernel_name(name)
    return {"fused_kernel": "Fused", "conv_kernel": "Conv"}.get(short, short)
