"""hotkernel target contract, protocol 4.

This file is vendored next to every target by `hotkernel new` (as `_hotkernel_contract.py`),
so a target runs in the interpreter that has your PyTorch whether or not hotkernel is
installed there. Do not edit the copy; regenerate it.

What it owns, so that a candidate cannot change it: the inputs (shapes, dtype, seed), the
reference and its tolerances, the input rotation, and the timer. A candidate is one function
with the baseline's signature handed to the baseline's run().

Timing (protocol 4, steady-state rotation, no flush): K distinct sets of the rotated inputs,
K * bytes per call > max(2 * L2, 512 MiB) and K <= 512, cycled call after call; the last K
outputs are held so the allocator gives every call a different output block. Each call reads
a cold input and evicts the previous call's dirty output: its own bytes of DRAM traffic, the
steady-state cost a real pipeline pays. `ms` is the mean of per-call CUDA event pairs. A
back-to-back loop with one event pair gives `batch_ms`; per-call pairs also count launch and
event overhead, so `launch_bound` marks an `ms` more than 10% above it. Both loops are checked
against the host clock: work the current stream's events do not see (another stream) shows up
as host waiting, and the line says `stream_escape`, which verify() rejects.

Protocol 3 had no batch or host-clock check and sized K from 2 * L2 alone; protocol 2 flushed
L2 with a 256 MB zero fill; protocol 1 did nothing. Their numbers are not comparable.
"""

from __future__ import annotations

import collections
import itertools
import json
import math
import sys
import time
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator

PROTOCOL = 4
TIMING = (
    "per-call CUDA events, checked against one back-to-back event pair and the host clock; "
    "steady-state rotation over K sets > max(2x L2, 512 MiB), K <= 512, no flush"
)
# Read bandwidth can keep falling well past 2 x L2 (a further cache level, TLB reach), so the
# rotation also covers 512 MiB. K stops at 512, which still covers 512 MiB down to 1 MiB per
# call; smaller calls are launch-bound, so a warmer rotation moves them little, and a cap keeps
# tiny and derived targets (one derive() per set) quick to set up.
ROTATION_MIN_BYTES = 512 << 20
ROTATION_MAX_K = 512
LAUNCH_BOUND_RATIO = 1.1
ESCAPE_RATIO, ESCAPE_SLACK_MS = 0.02, 0.1

# Defaults for allclose(out.float(), ref.float(), rtol, atol) by output dtype: the bf16 and
# fp16 values allow one rounding of the result, fp32 allows a different accumulation order.
DEFAULT_TOLERANCES = {
    torch.bfloat16: (2e-2, 2e-2),
    torch.float16: (1e-2, 1e-3),
    torch.float32: (1e-4, 1e-5),
    torch.float64: (1e-8, 1e-10),
}
_DTYPES = {
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
    "fp16": torch.float16,
    "half": torch.float16,
    "float16": torch.float16,
    "fp32": torch.float32,
    "float32": torch.float32,
    "float": torch.float32,
    "fp64": torch.float64,
    "float64": torch.float64,
}


def parse_dtype(name: str | torch.dtype) -> torch.dtype:
    """Return the torch dtype for a name such as 'bf16' or 'torch.float32', or the dtype itself."""
    if isinstance(name, torch.dtype):
        return name
    try:
        return _DTYPES[str(name).lower().removeprefix("torch.")]
    except KeyError:
        msg = f"unknown dtype {name!r}; use one of {sorted(_DTYPES)}"
        raise ValueError(msg) from None


def default_tolerances(dtype: torch.dtype) -> tuple[float, float]:
    """Return the default (rtol, atol) for an output dtype."""
    return DEFAULT_TOLERANCES.get(dtype, (1e-4, 1e-5))


def l2_bytes() -> int:
    """Return the L2 cache size of the current CUDA device in bytes."""
    return int(torch.cuda.get_device_properties(torch.cuda.current_device()).L2_cache_size)


def rotation_k(pair_bytes: int) -> int:
    """Return the smallest K with K * pair_bytes > max(2 * L2, 512 MiB), from 2 to 512."""
    floor = max(2 * l2_bytes(), ROTATION_MIN_BYTES)
    return min(ROTATION_MAX_K, max(2, floor // max(pair_bytes, 1) + 1))


def stream_escape(wall_ms: float, gpu_ms: float) -> bool:
    """Return whether the host waited for a timed loop longer than its stream's events measured.

    Both clocks start when the GPU reaches the loop's first event and stop when every stream is
    idle, so the loop's own work, launch gaps included, is on both, and the host waiting beyond
    the current stream's time is work on another stream. Honest loops show about 1 us of it and
    at most 56 us in 2,300 loops on two GPUs: the 0.1 ms slack is twice that, and the 2% is
    within the noise verify() already accepts, so an escape hides at most 2% + 0.1 ms per loop.
    """
    return wall_ms > gpu_ms * (1 + ESCAPE_RATIO) + ESCAPE_SLACK_MS


def launch_bound(ms: float, batch_ms: float) -> bool:
    """Return whether per-call pairs add more than 10% of launch and event overhead to batch_ms."""
    return ms > LAUNCH_BOUND_RATIO * batch_ms


def split_bytes(min_bytes: int, out_bytes: int) -> tuple[int, int]:
    """Split min_bytes into (read, write): the output is written, everything else is read.

    A hand-stated min_bytes is taken to include the output, as the computed one does.
    """
    write = min(out_bytes, min_bytes)
    return min_bytes - write, write


def _gpu_now() -> tuple[torch.cuda.Event, float]:
    """Record an event on the current stream, wait until the GPU reaches it, read the host clock."""
    event = torch.cuda.Event(enable_timing=True)
    event.record()
    event.synchronize()
    return event, time.perf_counter()


def _until_idle(start: torch.cuda.Event, t0: float) -> tuple[float, float]:
    """Return the ms from _gpu_now() until every stream is idle: (current stream, host clock)."""
    end = torch.cuda.Event(enable_timing=True)
    end.record()
    torch.cuda.synchronize()
    return float(start.elapsed_time(end)), (time.perf_counter() - t0) * 1e3


def time_kernel(
    fn: Callable[..., torch.Tensor],
    inputs: list[tuple[torch.Tensor, ...]],
    iters: int = 50,
    *,
    outputs: list[torch.Tensor] | None = None,
    timing: dict[str, Any] | None = None,
) -> float:
    """Return the mean milliseconds per call of fn(*inputs[i % K]) over `iters` timed calls.

    The calls cycle through the K input tuples, warmup and both loops in one cycle, so every
    call's input was last read K calls earlier. fn must return a freshly allocated tensor (its
    output); the last K outputs are held so outputs rotate too. 2K + 3 warmup calls cover every
    input at least twice. Then `iters` calls run back to back between one event pair, and
    `iters` more between per-call event pairs inside the NVTX range "hotkernel:timed"; the
    return value is the per-call mean. If `outputs` is a list, the outputs of the last
    min(iters, K) per-call calls are appended to it, oldest first; the i-th per-call call used
    inputs[i % K]. If `timing` is a dict, it gets batch_ms and wall_ms (the back-to-back loop
    per call, events and host clock), launch_bound and stream_escape (either loop).
    """
    k = len(inputs)
    held: collections.deque[torch.Tensor] = collections.deque(maxlen=k)
    for i in range(-2 * k - 3 - iters, -iters):
        held.append(fn(*inputs[i % k]))
    torch.cuda.synchronize()
    start, t0 = _gpu_now()
    for i in range(-iters, 0):
        held.append(fn(*inputs[i % k]))
    batch, batch_wall = _until_idle(start, t0)
    events = []
    torch.cuda.nvtx.range_push("hotkernel:timed")
    first, t0 = _gpu_now()
    for i in range(iters):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        out = fn(*inputs[i % k])
        end.record()
        held.append(out)  # frees the oldest output after the event; the ring keeps rotating
        events.append((start, end))
    span, wall = _until_idle(first, t0)
    torch.cuda.nvtx.range_pop()
    if outputs is not None:
        outputs.extend(list(held)[-min(iters, k) :])
    ms = float(sum(s.elapsed_time(e) for s, e in events) / iters)
    if timing is not None:
        timing.update(
            batch_ms=batch / iters,
            wall_ms=batch_wall / iters,
            launch_bound=launch_bound(ms, batch / iters),
            stream_escape=stream_escape(batch_wall, batch) or stream_escape(wall, span),
        )
    return ms


def _nbytes(t: object) -> int:
    return int(t.numel() * t.element_size()) if isinstance(t, torch.Tensor) else 0


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().reshape(-1).view(torch.uint8)


def _kind(t: torch.Tensor) -> str:
    return f"{t.dtype} {list(t.shape)}"


class Target:
    """One kernel target: its inputs, reference, tolerances and timing, all in one place.

    shapes: name -> shape of every input, in call order. rotate: the names that get K distinct
    copies (the big streamed tensors); the others are shared across calls. reference(*inputs)
    returns the correct output (usually the same math in fp32, cast back); an output must have
    its dtype, shape and device before its values are compared, in fp64 for an fp64 reference
    and in fp32 otherwise. flops is the nominal flop count per call for roofline() and may be
    None.

    derive (optional): a function from the dict of raw random tensors (named by `shapes`) to
    the dict of tensors the call actually takes, in call order. It is for inputs that cannot be
    drawn from randn, such as quantized weights: the raw tensor is drawn, derive() quantizes it,
    and the call receives the codes, scales and packed layouts. It runs once per rotated set,
    outside the timed region. With derive, min_bytes should state the bytes one call must move,
    its reads plus its output (one weight layout, not every layout derive returns); the rotation
    K is sized from it so that every implementation streams the whole rotation per cycle.

    exact (optional): the output must equal the reference bit for bit: same dtype, same shape and
    every byte, so NaN payloads and -0.0 count; rtol and atol are then unused. For kernels that
    must reproduce a library or a CPU path exactly.

    cases (optional): a function returning more input tuples in call order (after derive, if
    any) that fn must also get right before it is timed: odd sizes, tails, strided views, the
    edge cases one random input set does not reach. They are checked with the same rule as the
    main input, and the JSON line gives the index of the first failing one as cases_failed_at.
    """

    def __init__(  # noqa: PLR0913, PLR0917 -- one parameter per field a target declares
        self,
        name: str,
        dtype: str | torch.dtype,
        shapes: dict[str, tuple[int, ...]],
        rotate: tuple[str, ...],
        reference: Callable[..., torch.Tensor],
        rtol: float | None = None,
        atol: float | None = None,
        iters: int = 50,
        seed: int = 0,
        flops: int | None = None,
        min_bytes: int | None = None,
        reference_name: str = "reference",
        derive: Callable[[dict[str, torch.Tensor]], dict[str, torch.Tensor]] | None = None,
        derive_name: str | None = None,
        *,
        exact: bool = False,
        cases: Callable[[], Iterable[tuple[torch.Tensor, ...]]] | None = None,
    ) -> None:
        """Store the target's fields; dtype and tolerances are resolved to their defaults."""
        self.name = name
        self.dtype = parse_dtype(dtype)
        self.shapes = {k: tuple(int(d) for d in v) for k, v in shapes.items()}
        self.rotate = tuple(rotate)
        unknown = set(self.rotate) - set(self.shapes)
        if unknown or not self.rotate:
            msg = f"rotate must name inputs from {list(self.shapes)}; got {self.rotate}"
            raise ValueError(msg)
        self.reference = reference
        d_rtol, d_atol = default_tolerances(self.dtype)
        self.rtol = d_rtol if rtol is None else float(rtol)
        self.atol = d_atol if atol is None else float(atol)
        self.iters = int(iters)
        self.seed = int(seed)
        self.flops = None if flops is None else int(flops)
        self.min_bytes = None if min_bytes is None else int(min_bytes)
        self.reference_name = reference_name
        self.derive = derive
        self.derive_name = derive_name or (
            getattr(derive, "__name__", "derive") if derive else None
        )
        self.input_names: list[str] = list(self.shapes)  # replaced by derive's keys on first use
        self.exact = bool(exact)
        self.cases = cases

    @property
    def primary(self) -> str:
        """Return the first rotated input, the one the JSON line reports as `shape`."""
        return self.rotate[0]

    def input_sets(self) -> Iterator[tuple[torch.Tensor, ...]]:
        """Yield input tuples in call order, one per set, for as many sets as are drawn.

        Rotated inputs are fresh per set, the others shared. The sets come from their own
        generator, so the first K are the same however many follow and whatever runs between
        draws. With derive, each set is passed through derive() and the raw tensors are dropped.
        """
        torch.manual_seed(self.seed)  # derive() and cases() may draw from the global generator
        gen = torch.Generator(device="cuda").manual_seed(self.seed)

        def randn(name: str) -> torch.Tensor:
            return torch.randn(*self.shapes[name], device="cuda", dtype=self.dtype, generator=gen)

        shared = {n: randn(n) for n in self.shapes if n not in self.rotate}
        while True:
            raw = {n: shared[n] if n in shared else randn(n) for n in self.shapes}
            if self.derive is None:
                yield tuple(raw.values())
                continue
            d = self.derive(raw)
            del raw  # the raw rotated tensors can go once their derived forms exist
            if not isinstance(d, dict) or not d:
                msg = "derive() must return a non-empty dict of tensors in call order"
                raise TypeError(msg)
            self.input_names = list(d)
            yield tuple(d.values())

    def make_inputs(self, k: int) -> list[tuple[torch.Tensor, ...]]:
        """Return the first K input tuples of input_sets()."""
        return list(itertools.islice(self.input_sets(), k))

    def _matches(self, out: torch.Tensor, ref: torch.Tensor) -> bool:
        if (out.dtype, out.shape, out.device) != (ref.dtype, ref.shape, ref.device):
            return False  # allclose would broadcast the shape and the casts below hide the dtype
        if self.exact:
            return bool(torch.equal(_bits(out), _bits(ref)))
        wide = torch.float64 if ref.dtype == torch.float64 else torch.float32
        return bool(torch.allclose(out.to(wide), ref.to(wide), rtol=self.rtol, atol=self.atol))

    @staticmethod
    def _checked_call(
        fn: Callable[..., torch.Tensor], args: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        """Separate correctness from the timer's detection of work on other CUDA streams."""
        device = next((x.device for x in args if x.is_cuda), None)
        if device is None:
            return fn(*args)
        torch.cuda.synchronize(device)
        out = fn(*args)
        torch.cuda.synchronize(device)
        return out

    def first_failing_case(self, fn: Callable[..., torch.Tensor]) -> int | None:
        """Return the index of the first input tuple from cases() that fn gets wrong, or None."""
        cases = () if self.cases is None else self.cases()
        return next(
            (
                i
                for i, args in enumerate(cases)
                if not self._matches(self._checked_call(fn, args), self.reference(*args))
            ),
            None,
        )

    def contract(self) -> dict[str, Any]:
        """Return what a candidate must leave as the baseline has it; verify() compares these."""
        contract = {
            "shape": list(self.shapes[self.primary]),
            "dtype": str(self.dtype),
            "iters": self.iters,
            "seed": self.seed,
            "protocol": PROTOCOL,
            "timing": TIMING,
            "target": self.name,
            "shapes": {n: list(s) for n, s in self.shapes.items()},
            "rotate": list(self.rotate),
            "rtol": self.rtol,
            "atol": self.atol,
            "reference": self.reference_name,
        }
        if self.derive is not None:
            contract["derive"] = self.derive_name
            contract["inputs"] = list(self.input_names)  # derive()'s keys, known after a set
        if self.exact:
            contract["exact"] = True
        if self.cases is not None:
            contract["cases"] = getattr(self.cases, "__name__", "cases")
        return contract

    def run(
        self, fn: Callable[..., torch.Tensor], impl: str, extra: dict[str, Any] | None = None
    ) -> None:
        """Check fn, time it under protocol 4, print the JSON line and exit 0 if it matched.

        fn is checked against the reference on its first call, on every input tuple from cases(),
        and on every timed call still held at the end (one per input set); the exit code is 1 if
        any of them does not match. read_bytes + write_bytes = min_bytes: the output is the write,
        the rotated (or derived) inputs, or the rest of a stated min_bytes, are the reads.
        contract_fields names the fields verify() holds a candidate to. extra adds fields of the
        caller's own (a kernel's config); a name the line already uses is an error.
        The candidate's only job is to pass fn.
        """
        rotated_bytes = sum(
            math.prod(self.shapes[n]) * torch.finfo(self.dtype).bits // 8 for n in self.rotate
        )
        # K is sized from the bytes one call must move: the rotated inputs plus the output,
        # or min_bytes when the target states a smaller figure (derived inputs may hold the
        # same weight in several layouts, of which a call reads one).
        sizing = (
            2 * rotated_bytes if self.min_bytes is None else min(2 * rotated_bytes, self.min_bytes)
        )
        k = rotation_k(sizing)  # assume output ~ input until the first call tells
        sets = self.input_sets()
        inputs = [next(sets), next(sets)]

        out = self._checked_call(fn, inputs[0])
        failed_case = self.first_failing_case(fn)
        ref0 = self.reference(*inputs[0])  # set 0's timed output is checked against it again
        ok = self._matches(out, ref0) and failed_case is None
        out_kind, ref_kind = _kind(out), _kind(ref0)
        if self.derive is not None:  # what actually differs between sets after derive()
            rotated_bytes = sum(
                _nbytes(a) for a, b in zip(inputs[0], inputs[1], strict=True) if a is not b
            )
        out_bytes = _nbytes(out)
        pair_bytes = rotated_bytes + out_bytes
        sizing = pair_bytes if self.min_bytes is None else min(pair_bytes, self.min_bytes)
        k = max(k, rotation_k(sizing))
        inputs += itertools.islice(sets, k - len(inputs))
        del out

        timed: list[torch.Tensor] = []
        timing: dict[str, Any] = {}
        ms = time_kernel(fn, inputs, iters=self.iters, outputs=timed, timing=timing)
        first = self.iters - len(timed)
        for j, o in enumerate(timed):
            i = (first + j) % k
            ok = ok and self._matches(o, ref0 if i == 0 else self.reference(*inputs[i]))
        min_bytes = pair_bytes if self.min_bytes is None else self.min_bytes
        read_bytes, write_bytes = split_bytes(min_bytes, out_bytes)
        properties = torch.cuda.get_device_properties(torch.cuda.current_device())
        contract = self.contract()
        line = {
            "ms": round(ms, 5),
            "batch_ms": round(timing["batch_ms"], 5),
            "wall_ms": round(timing["wall_ms"], 5),
            "launch_bound": timing["launch_bound"],
            "stream_escape": timing["stream_escape"],
            "ok": ok,
            **contract,
            "contract_fields": list(contract),
            "rotation_k": k,
            "rotation_bytes": k * pair_bytes,
            "rotation_sizing_bytes": sizing,
            "l2_bytes": l2_bytes(),
            "min_bytes": min_bytes,
            "read_bytes": read_bytes,
            "write_bytes": write_bytes,
            "achieved_gbs_lower_bound": round(min_bytes / (ms / 1e3) / 1e9, 1),
            "gpu": properties.name,
            "sm": f"sm_{properties.major}{properties.minor}",
            "torch": torch.__version__,
            "impl": impl,
        }
        if getattr(properties, "uuid", None):
            line["gpu_uuid"] = str(properties.uuid)
        if self.flops is not None:
            line["flops"] = self.flops
        if self.cases is not None:
            line["cases_failed_at"] = failed_case
        if out_kind != ref_kind:
            line["output_mismatch"] = f"the output is {out_kind}, the reference {ref_kind}"
        taken = sorted(set(extra or {}) & set(line))
        if taken:
            msg = f"extra may add fields to the line, not replace its own: {taken}"
            raise ValueError(msg)
        line.update(extra or {})
        print(json.dumps(line))  # noqa: T201 -- the target's result is this JSON line
        sys.exit(0 if ok else 1)
