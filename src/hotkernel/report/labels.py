"""Common operation names for Russian terminal and browser reports."""

import re

_NAMES = {
    "memcpy": "Копирование данных",
    "memset": "Заполнение памяти",
    "silu_kernel": "Функция активации SiLU",
    "layer_norm": "Нормализация слоя",
    "cudafunctor_add": "Поэлементное сложение",
    "elementwise_kernel": "Поэлементная операция",
}


def kernel_label(name: str) -> str | None:
    """Describe a known kernel, preserving the tile size that distinguishes GEMM variants."""
    name = name.lower()
    if "gemm" in name:
        tile = re.search(r"(?:_|^)(\d+)x(\d+)(?:_|$)", name)
        size = f" · {tile[1]} \N{MULTIPLICATION SIGN} {tile[2]}" if tile else ""
        return "Умножение матриц" + size
    return next((title for key, title in _NAMES.items() if key in name), None)
