"""Check every native frame-energy implementation against Python integer arithmetic."""

import ctypes as c
import random
from pathlib import Path

LENGTHS = (
    0,
    1,
    2,
    15,
    16,
    17,
    31,
    32,
    63,
    79,
    80,
    81,
    159,
    160,
    161,
    319,
    320,
    321,
    399,
    400,
    401,
    777,
    1601,
    1699,
    16001,
)
MODES = ("portable", "avx2", "reuse", "reuse_avx2")
SENTINEL = 2**64 - 1


def check(lib: c.CDLL, pcm: list[int]) -> None:
    """Compare all windows and check a sentinel just past the output."""
    n = len(pcm)
    expected = [sum(x * x for x in pcm[i : i + 400]) for i in range(0, n, 160)]
    samples = (c.c_int16 * n)(*pcm)
    modes = (*MODES, "unrolled", "asm") if hasattr(lib, "energy_asm") else MODES
    for mode in modes:
        fn = getattr(lib, "energy_" + mode)
        fn.argtypes = [c.POINTER(c.c_int16), c.c_size_t, c.POINTER(c.c_uint64)]
        fn.restype = None
        out = (c.c_uint64 * (len(expected) + 1))(*([SENTINEL] * (len(expected) + 1)))
        fn(samples, n, out)
        if list(out) != [*expected, SENTINEL]:
            msg = f"{mode} returned wrong energy or wrote past the last window for {n} samples"
            raise ValueError(msg)


if __name__ == "__main__":
    library = c.CDLL(str(Path("build/energy.so").resolve()))
    rng = random.Random(1024)  # noqa: S311 -- reproducible audio
    for length in LENGTHS:
        for value in (-32768, -1, 0, 1, 32767):
            check(library, [value] * length)
        check(library, [rng.randrange(-32768, 32768) for _ in range(length)])
