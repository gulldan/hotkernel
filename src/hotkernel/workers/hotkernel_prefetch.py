"""Pull upcoming packed weights into the L2 cache while other kernels leave DRAM idle."""

from collections.abc import Sequence

import torch
import triton
import triton.language as tl
from torch import Tensor
from vllm.forward_context import in_piecewise_cudagraph

_LINE = 128
_LINES = 256
_PIECE = 1 << 18
_FIELDS = 4
_SM_SHARE = 16  # One multiprocessor in sixteen can request a GB10's full DRAM rate.
_PATIENCE = 40_000  # Bounds an idle wait to about 10 ms, so no launch can block forever.


@triton.jit  # ty: ignore[dynamic-function-decorator-return] -- optional GPU dependency
def _prefetch(pieces, first, before, progress, count, ahead, patience, lanes: tl.constexpr, lines: tl.constexpr, line: tl.constexpr):  # noqa: ANN001, ANN202, PLR0913, PLR0917, E501  # fmt: skip
    """Follow the running projection and request the weights after it. Write nothing."""
    lane = tl.program_id(0)
    offsets = tl.arange(0, lines) * line
    piece = lane
    waits = 0
    while piece < count:
        # An atomic read hands every thread of this block the same value.
        step = tl.atomic_add(progress, 0, sem="relaxed") + 1
        if tl.load(pieces + piece * 4 + 3) < step:
            piece = tl.load(first + step)
            piece += (lane + lanes - piece % lanes) % lanes
        elif tl.load(pieces + piece * 4 + 2) < tl.load(before + step) + ahead:
            base = tl.load(pieces + piece * 4)
            size = tl.load(pieces + piece * 4 + 1).to(tl.int32)
            for start in range(0, size, lines * line):
                position = start + offsets
                address = base + tl.where(position < size, position, 0).to(tl.int64)
                tl.inline_asm_elementwise(
                    asm="prefetch.global.L2 [$1]; mov.u32 $0, 0;",
                    constraints="=r,l",
                    args=[address],
                    dtype=tl.int32,
                    is_pure=False,
                    pack=1,
                )
            piece += lanes
        elif waits < patience:
            waits += 1
            tl.inline_asm_elementwise(
                asm="nanosleep.u32 256; mov.u32 $0, $1;",
                constraints="=r,r",
                args=[waits],
                dtype=tl.int32,
                is_pure=False,
                pack=1,
            )
        else:
            piece = count


def _pieces(buffers: Sequence[Sequence[Tensor]]) -> tuple[list[int], list[int], list[int]]:
    """Cut each projection into parts that hold the same columns of all its buffers."""
    pieces: list[int] = []
    first, before, total = [], [], 0
    for step, tensors in enumerate(buffers):
        first.append(len(pieces) // _FIELDS)
        before.append(total)
        parts = max(1, sum(t.nbytes for t in tensors) // _PIECE)
        for part in range(parts):
            for tensor in tensors:
                low, high = (
                    tensor.nbytes * edge // parts // _LINE * _LINE for edge in (part, part + 1)
                )
                if high > low:
                    pieces += [tensor.data_ptr() + low, high - low, total, step]
                    total += high - low
    return pieces, [*first, len(pieces) // _FIELDS], [*before, total]


class Prefetcher:
    """Run one long-lived reader beside each forward pass, on its own CUDA stream."""

    def __init__(self, buffers: Sequence[Sequence[Tensor]]) -> None:
        """Keep the packed tensors in slot order. The execution order is not known yet."""
        self.buffers = buffers
        self.passes = 0
        self._seen: list[int] = []
        self._position: dict[int, int] = {}
        self._active = False

    def _prepare(self) -> None:
        device = self.buffers[0][0].device
        table = _pieces([self.buffers[slot] for slot in self._seen])
        self._pieces = torch.tensor(table[0], device=device, dtype=torch.int64)
        self._first = torch.tensor(table[1], device=device, dtype=torch.int32)
        self._before = torch.tensor(table[2], device=device, dtype=torch.int64)
        self._progress = torch.full((1,), -1, device=device, dtype=torch.int32)
        self._start = self._progress.clone()
        self._stream = torch.cuda.Stream(device)
        props = torch.cuda.get_device_properties(device)
        self._lanes = max(1, props.multi_processor_count // _SM_SHARE)
        # Further ahead, the reader evicts weights that no projection has used yet.
        self._ahead = props.L2_cache_size // 4
        self._warm = props.L2_cache_size // 2
        self._position = {slot: position for position, slot in enumerate(self._seen)}

    def observe(self, slot: int) -> None:
        """Learn the execution order from the first complete forward pass of any size."""
        if self._position:
            return
        if slot not in self._seen:
            self._seen.append(slot)
        elif not torch.cuda.is_current_stream_capturing():
            self._prepare()

    def begin(self, slot: int) -> tuple[Tensor | None, int]:
        """Start the reader before the first projection and report progress for later ones."""
        position = self._position.get(slot, -1)
        if position == 0:
            # A piecewise graph ends between layers and would leave this stream unjoined.
            self._active = not in_piecewise_cudagraph()
            if self._active:
                self._progress.fill_(-1)
                self._launch(self._progress, self._ahead, _PATIENCE)
                self.passes += 1
        return (self._progress, position) if self._active and position >= 0 else (None, 0)

    def warm(self) -> None:
        """Load the first weights of the next pass while tokens are chosen, without waiting."""
        if self._position:
            self._launch(self._start, self._warm, 0)

    def _launch(self, progress: Tensor, ahead: int, patience: int) -> None:
        self._stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self._stream):
            _prefetch[(self._lanes,)](
                self._pieces,
                self._first,
                self._before,
                progress,
                len(self._pieces) // _FIELDS,
                ahead,
                patience,
                self._lanes,
                _LINES,
                _LINE,
                num_warps=4,
            )

    def end(self, slot: int) -> None:
        """Join the reader's stream after the last projection of the pass."""
        if self._active and self._position[slot] == len(self._position) - 1:
            torch.cuda.current_stream().wait_stream(self._stream)
            self._active = False
