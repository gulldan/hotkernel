"""Reversible BF16 weight storage for small, batch-independent projections.

Each group of 64 weights uses 64 sign-and-mantissa bytes, 32 exponent-code
bytes and a four-byte local exception table. The matrix shares one exponent
offset. All exceptions are restored before multiplication.
"""

from collections.abc import Iterator

import torch
import triton
import triton.language as tl
from torch import Tensor

_GROUP = 64
_COMMON = 12
_EXCEPTIONS = 4
_EXPONENTS = 256
_COLUMNS = (16, 32, 64)
_MATRIX_DIMS = 2
_PACKED_DIMS = 4
_MIN_TILE = 16
_MAX_ROWS = 64
_MAX_STAGES = 5
_INDEX_LIMIT = 2**31
_CHUNK_ELEMENTS = 1 << 20
_Packed = tuple[Tensor, Tensor, Tensor, int]


def _shape(n: int, k: int, columns: int) -> tuple[int, int, int]:
    if (
        type(columns) is not int
        or columns not in _COLUMNS
        or not 0 < n * k < _INDEX_LIMIT
        or n % columns
        or k % _GROUP
    ):
        msg = "Expected aligned positive BF16 dimensions within 32-bit indexing limits."
        raise ValueError(msg)
    return n // columns, k // _GROUP, columns


def _layout(mantissas: Tensor, codes: Tensor, exceptions: Tensor, base: int) -> tuple[int, int]:
    if (
        type(base) is not int
        or not 0 <= base <= _EXPONENTS - _COMMON
        or not isinstance(mantissas, Tensor)
        or mantissas.ndim != _PACKED_DIMS
    ):
        msg = "Invalid packed exponent offset or tensor rank."
        raise ValueError(msg)
    blocks, depth, columns, _ = mantissas.shape
    n, k = int(blocks * columns), int(depth * _GROUP)
    shape = _shape(n, k, columns)
    for tensor, dtype, width in (
        (mantissas, torch.int16, _GROUP // 2),
        (codes, torch.int16, _GROUP // 4),
        (exceptions, torch.int32, 1),
    ):
        if (
            not isinstance(tensor, Tensor)
            or tensor.dtype != dtype
            or tensor.device != mantissas.device
            or tensor.shape != (*shape, width)
            or not tensor.is_contiguous()
        ):
            msg = "Expected contiguous packed BF16 tensors with matching shapes and devices."
            raise ValueError(msg)
    return n, k


def unpack(mantissas: Tensor, codes: Tensor, exceptions: Tensor, base: int) -> Tensor:
    """Restore the original row-major matrix, preserving every BF16 bit pattern."""
    n, k = _layout(mantissas, codes, exceptions, base)
    signs = mantissas.view(torch.uint8).int()
    pairs = codes.view(torch.uint8)
    code = torch.stack((pairs & 15, pairs >> 4), dim=-1).flatten(-2).int()
    other = (exceptions >> ((code & 3) * 8)) & 255
    exponent = torch.where(code < _COMMON, code + base, other)
    bits = ((signs & 128) << 8) | (signs & 127) | (exponent << 7)
    return bits.short().view(torch.bfloat16).transpose(1, 2).reshape(n, k)


def _offset(weight: Tensor) -> int:
    """Use one matrix-wide histogram even when packing multiple chunks."""
    counts = torch.zeros(_EXPONENTS, device=weight.device, dtype=torch.int64)
    for bits in weight.view(torch.int16).flatten().split(_CHUNK_ELEMENTS):
        counts += torch.bincount((bits.int() >> 7) & 255, minlength=_EXPONENTS)
    return int(counts.unfold(0, _COMMON, 1).sum(1).argmax())


def _chunks(weight: Tensor, columns: int) -> Iterator[tuple[slice, slice, Tensor]]:
    n, k = weight.shape
    block_step = max(1, _CHUNK_ELEMENTS // (columns * k))
    depth_step = max(1, _CHUNK_ELEMENTS // (columns * _GROUP))
    # When one full-width tile exceeds the budget, split its K groups instead.
    for i in range(0, n // columns, block_step):
        blocks = slice(i, i + block_step)
        rows = weight[i * columns : (i + block_step) * columns]
        for j in range(0, k // _GROUP, depth_step):
            depth = slice(j, j + depth_step)
            yield blocks, depth, rows[:, j * _GROUP : (j + depth_step) * _GROUP].contiguous()


def _encode(
    weight: Tensor, mantissas: Tensor, codes: Tensor, exceptions: Tensor, base: int
) -> bool:
    blocks, depth, columns, _ = mantissas.shape
    bits = weight.view(torch.int16).view(blocks, columns, depth, _GROUP).transpose(1, 2).int()
    signs = ((bits & 127) | ((bits >> 8) & 128)).byte()
    mantissas.copy_(signs.view(torch.int16))
    exponent = (bits >> 7) & 255
    code = exponent - base
    uncommon = (code < 0) | (code >= _COMMON)
    exceptions.zero_()
    for slot in range(_EXCEPTIONS):
        value = torch.where(uncommon, exponent, _EXPONENTS).amin(-1, keepdim=True)
        take = uncommon & (exponent == value)
        code.masked_fill_(take, _COMMON + slot)
        exceptions |= (value & 255) << (8 * slot)
        uncommon &= ~take
    if uncommon.any():
        return False
    pairs = (code[..., ::2] | (code[..., 1::2] << 4)).byte()
    codes.copy_(pairs.view(torch.int16))
    return True


def pack(weight: Tensor, columns: int) -> _Packed | None:
    """Encode a dense BF16 matrix, rejecting any group needing a fifth exception."""
    if (
        not isinstance(weight, Tensor)
        or weight.ndim != _MATRIX_DIMS
        or weight.dtype != torch.bfloat16
        or not weight.is_contiguous()
    ):
        msg = "Expected a contiguous two-dimensional BF16 weight."
        raise ValueError(msg)
    shape = _shape(*weight.shape, columns)
    base = _offset(weight)
    mantissas = torch.empty((*shape, _GROUP // 2), dtype=torch.int16, device=weight.device)
    codes = torch.empty((*shape, _GROUP // 4), dtype=torch.int16, device=weight.device)
    exceptions = torch.empty((*shape, 1), dtype=torch.int32, device=weight.device)
    for blocks, depth, source in _chunks(weight, columns):
        chunk = (mantissas[blocks, depth], codes[blocks, depth], exceptions[blocks, depth], base)
        if not _encode(source, *chunk):
            return None
        if not torch.equal(unpack(*chunk).view(torch.int16), source.view(torch.int16)):
            msg = "Packed BF16 weights failed the bitwise round-trip check."
            raise RuntimeError(msg)
    return mantissas, codes, exceptions, base


@triton.jit  # ty: ignore[dynamic-function-decorator-return] -- optional GPU dependency
def _packed_linear(x, mantissas, codes, exceptions, y, m, n, k, base, bn: tl.constexpr, common: tl.constexpr, bm: tl.constexpr):  # noqa: ANN001, ANN202, PLR0913, PLR0917, E501  # fmt: skip
    pid = tl.program_id(0)
    rows = tl.arange(0, bm)
    cols = pid * bn + tl.arange(0, bn)
    src = tl.where(rows < m, rows, 0)
    offsets = tl.arange(0, 64)
    acc = tl.zeros((bm, bn), tl.float32)
    for i in range(k // 64):
        line = (pid * (k // 64) + i) * bn + tl.arange(0, bn)
        a = tl.load(x + src[:, None] * k + i * 64 + offsets[None, :])
        # Byte loads can widen Triton's K lanes and change the accumulation order.
        pair = tl.load(mantissas + line[:, None] * 32 + tl.arange(0, 32)[None, :]).to(tl.uint16)
        four = tl.load(codes + line[:, None] * 16 + tl.arange(0, 16)[None, :]).to(tl.uint16)
        signs = tl.reshape(
            tl.join((pair & 255).to(tl.uint16), (pair >> 8).to(tl.uint16)), (bn, 64)
        ).to(tl.uint32)
        pair_ids = tl.reshape(
            tl.join((four & 255).to(tl.uint16), (four >> 8).to(tl.uint16)), (bn, 32)
        )
        code = tl.reshape(
            tl.join((pair_ids & 15).to(tl.uint16), (pair_ids >> 4).to(tl.uint16)), (bn, 64)
        ).to(tl.uint32)
        table = tl.load(exceptions + line).to(tl.uint32)
        other = (table[:, None] >> ((code & 3) * 8)) & 255
        exponent = tl.where(code < common, code + base, other)
        bits = ((signs & 128) << 8) | (signs & 127) | (exponent << 7)
        w = bits.to(tl.uint16).to(tl.bfloat16, bitcast=True)
        acc = tl.dot(a, tl.trans(w), acc)
    tl.store(y + rows[:, None] * n + cols[None, :], acc, mask=rows[:, None] < m)


def project(  # noqa: PLR0913
    x: Tensor,
    mantissas: Tensor,
    codes: Tensor,
    exceptions: Tensor,
    base: int,
    *,
    warps: int,
    stages: int,
) -> Tensor:
    """Apply packed weights with the original 64-wide BF16 reduction and FP32 accumulator."""
    n, k = _layout(mantissas, codes, exceptions, base)
    if (
        not isinstance(x, Tensor)
        or not x.is_cuda
        or x.device != mantissas.device
        or x.ndim != _MATRIX_DIMS
        or not 0 < x.shape[0] <= _MAX_ROWS
        or x.shape[0] * max(n, k) >= _INDEX_LIMIT
        or x.shape[1] != k
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
    ):
        msg = "Expected 1 to 64 contiguous BF16 input rows within 32-bit indexing limits."
        raise ValueError(msg)
    if (
        type(warps) is not int
        or warps not in (1, 2, 4, 8)
        or type(stages) is not int
        or not 1 <= stages <= _MAX_STAGES
    ):
        msg = "Invalid packed projection launch configuration."
        raise ValueError(msg)
    m = x.shape[0]
    columns = mantissas.shape[2]
    out = x.new_empty((m, n))
    _packed_linear[(n // columns,)](
        x,
        mantissas,
        codes,
        exceptions,
        out,
        m,
        n,
        k,
        base,
        columns,
        _COMMON,
        max(_MIN_TILE, triton.next_power_of_2(m)),
        num_warps=warps,
        num_stages=stages,
    )
    return out
