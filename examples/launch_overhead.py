"""Compare eager PyTorch dispatch with CUDA Graph replay of the same small gated updates.

Use --mode eager and --mode graph under nsys with --capture-range=cudaProfilerApi.
Run --mode compare separately, without a profiler, for synchronized wall-clock timings.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from statistics import median
from time import perf_counter_ns
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from collections.abc import Callable

_SHAPE = (32, 512)
_LAYERS = 6
_SEED = 17
_STEPS = 50
_TRACE_STEPS = 10


def _warmup(step: Callable[[], None]) -> None:
    for _ in range(25):
        step()
    torch.cuda.current_stream().synchronize()


def _profile(step: Callable[[], None]) -> dict[str, int]:
    runtime = torch.cuda.cudart()
    torch.cuda.check_error(runtime.cudaProfilerStart())
    try:
        with torch.cuda.nvtx.range("hotkernel:timed"):
            for i in range(_TRACE_STEPS):
                with torch.cuda.nvtx.range(f"step {i}"):
                    step()
            torch.cuda.current_stream().synchronize()
    finally:
        torch.cuda.check_error(runtime.cudaProfilerStop())
    return {"steps": _TRACE_STEPS}


def _sample_us(step: Callable[[], None]) -> float:
    stream = torch.cuda.current_stream()
    stream.synchronize()
    start = perf_counter_ns()
    for _ in range(_STEPS):
        step()
    stream.synchronize()
    return (perf_counter_ns() - start) / (1000 * _STEPS)


def _compare(eager: Callable[[], None], graph: Callable[[], None]) -> dict[str, Any]:
    runners = {"eager": eager, "graph": graph}
    orders = [("eager", "graph"), ("graph", "eager")] * 10 + [("eager", "graph")]
    random.Random(_SEED).shuffle(orders)  # noqa: S311 -- reproducible benchmark order
    pairs = []
    ratios = []
    eager_times = []
    graph_times = []
    for order in orders:
        times = {mode: _sample_us(runners[mode]) for mode in order}
        a, b = times["eager"], times["graph"]
        eager_times.append(a)
        graph_times.append(b)
        ratios.append(a / b)
        pairs.append({"first": order[0], "eager_us": a, "graph_us": b, "speedup": a / b})

    # For 21 independent pairs, ranks 6..16 cover the population median with probability
    # 1 - 2 * P(Binomial(21, 0.5) <= 5) = 97.34%. Ranks 7..15 fall below 95%.
    ordered = sorted(ratios)
    return {
        "steps_per_sample": _STEPS,
        "pairs": pairs,
        "eager_p50_us": median(eager_times),
        "graph_p50_us": median(graph_times),
        "speedup": median(ratios),
        "speedup_ci95": [ordered[5], ordered[-6]],
        "caveats": [
            "Wall time per step includes dispatch and one stream wait per batch.",
            "Fixed shapes and resident buffers exclude input staging and graph capture costs.",
            "The median paired ratio interval assumes independent pairs. Shared GPU load can vary.",
        ],
    }


def _run(mode: str) -> dict[str, Any]:
    torch.manual_seed(_SEED)
    x = torch.randn(_SHAPE, device="cuda", dtype=torch.float32)
    biases = tuple(torch.randn_like(x) for _ in range(_LAYERS))
    out = torch.empty_like(x)

    def eager() -> None:
        state = x
        for bias in biases:
            torch.add(state, bias, out=out)
            out.sigmoid_()
            out.mul_(x)
            out.tanh_()
            state = out

    _warmup(eager)
    if mode == "eager":
        return _profile(eager)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        eager()
    _warmup(graph.replay)
    if mode == "graph":
        return _profile(graph.replay)

    original = x.clone()
    checks = 3
    for _ in range(checks):
        x.normal_()
        eager()
        expected = out.clone()
        out.fill_(float("nan"))  # a skipped replay must fail the check
        graph.replay()
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
    x.copy_(original)
    return {"correct": True, "checks": checks, **_compare(eager, graph.replay)}


def main() -> None:
    """Run one warmed trace or a paired benchmark on a non-default capture stream."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("eager", "graph", "compare"), default="compare")
    mode = parser.parse_args().mode
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        result = {
            "benchmark": "cuda_graph",
            "mode": mode,
            "device": torch.cuda.get_device_name(),
            "torch_version": torch.__version__,
            "shape": _SHAPE,
            "dtype": "float32",
            "kernels_per_step": 4 * _LAYERS,
            "seed": _SEED,
            **_run(mode),
        }
    json.dump(result, sys.stdout, separators=(",", ":"), allow_nan=False)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
