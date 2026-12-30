"""Reversible BF16 weight storage for small, batch-independent projections.

Each group of 64 weights uses 64 payload bytes and 32 bytes of selectors.
Four more bytes hold exceptions, shared by up to four adjacent groups.
Offsets 0..244 encode exponents. For high-byte storage the upper byte of
the offset is one plus the shift used to address the exception table.
Depth-major buffers share along K. Contiguous buffers share across rows.
"""

from collections.abc import Iterator, Sequence
from functools import cache

import torch
import triton
import triton.language as tl
from packaging.version import InvalidVersion, Version
from torch import Tensor

_GROUP = 64
_COMMON = 12
_EXCEPTIONS = 4
_EXPONENTS = 256
_HIGH_TAG = 1 << 8
_BYTE_TILE = 32
_SHARED_TILE = 64
_SHARED_SHIFTS = (2, 1, 0)
_BYTE_WARPS = 4
_DEFAULT_STAGES = 3
_BYTE_STAGES = 5
_DEEP_STAGES = 8
_MIN_PIPELINE_CYCLES = 4
_BF16_CAPABILITY = 8
_MIN_SHARED = 96 * 1024
_MIN_TRITON = Version("3.8")
_PER_SIGN = _COMMON // 2
_SIGN_BIT = 128
_COLUMNS = (16, 32, 64)
_MATRIX_DIMS = 2
_PACKED_DIMS = 4
_MIN_TILE = 16
_MAX_ROWS = 64
# Taller prompts are limited by arithmetic, so reading the original weights costs less.
# shortcut: measured on GB10, recalibrate for a GPU with a different compute to DRAM ratio.
_PROMPT_ROWS = {_BYTE_TILE: 192, _SHARED_TILE: 320}
_GATED_ROWS = 128
_GATED_COLUMNS = 64
_MAX_BLOCKS = 8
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


def _shifts(columns: int, base: int) -> tuple[int, ...]:
    return _SHARED_SHIFTS if columns == _SHARED_TILE and base >= _HIGH_TAG else (0,)


def _table_shift(base: int) -> int:
    return base // _HIGH_TAG - 1 if base >= _HIGH_TAG else 0


def _layout(mantissas: Tensor, codes: Tensor, exceptions: Tensor, base: int) -> tuple[int, int]:
    if (
        type(base) is not int
        or not (
            0 <= base <= _EXPONENTS - _COMMON
            or (base >= _HIGH_TAG and base % _HIGH_TAG <= _SIGN_BIT - _PER_SIGN)
        )
        or not isinstance(mantissas, Tensor)
        or mantissas.ndim != _PACKED_DIMS
    ):
        msg = "Invalid packed offset or tensor rank."
        raise ValueError(msg)
    blocks, depth, columns, _ = mantissas.shape
    n, k = int(blocks * columns), int(depth * _GROUP)
    shape = _shape(n, k, columns)
    shift = _table_shift(base)
    depth_major = not mantissas.is_contiguous()
    allowed = _SHARED_SHIFTS if depth_major else _shifts(columns, base)
    if shift not in allowed or (depth_major and depth % (1 << shift)):
        msg = "Invalid packed exception table shift."
        raise ValueError(msg)
    tables = (depth >> shift, columns) if depth_major else (depth, columns >> shift)
    for tensor, dtype, dimensions in (
        (mantissas, torch.int16, (*shape, _GROUP // 2)),
        (codes, torch.int16, (*shape, _GROUP // 4)),
        (exceptions, torch.int32, (blocks, *tables, 1)),
    ):
        if (
            not isinstance(tensor, Tensor)
            or tensor.dtype != dtype
            or tensor.device != mantissas.device
            or tensor.shape != dimensions
            or not (tensor.transpose(0, 1) if depth_major else tensor).is_contiguous()
        ):
            msg = "Expected contiguous packed BF16 tensors with matching shapes and devices."
            raise ValueError(msg)
    return n, k


def unpack(mantissas: Tensor, codes: Tensor, exceptions: Tensor, base: int) -> Tensor:
    """Restore the original row-major matrix, preserving every BF16 bit pattern."""
    _layout(mantissas, codes, exceptions, base)
    return _decode_bits(mantissas, codes, exceptions, base)


def _decode_bits(mantissas: Tensor, codes: Tensor, exceptions: Tensor, base: int) -> Tensor:
    blocks, depth, columns, _ = mantissas.shape
    n, k = blocks * columns, depth * _GROUP
    payload = mantissas.view(torch.uint8).int()
    pairs = codes.view(torch.uint8)
    code = torch.stack((pairs & 15, pairs >> 4), dim=-1).flatten(-2).int()
    if shift := _table_shift(base):
        axis = 1 if exceptions.shape[1] != depth else 2
        exceptions = exceptions.repeat_interleave(1 << shift, dim=axis)
    other = (exceptions >> ((code & 3) * 8)) & 255
    if base >= _HIGH_TAG:
        offset = base % _HIGH_TAG
        high = offset + code % _PER_SIGN + (code // _PER_SIGN) * _SIGN_BIT
        bits = (torch.where(code < _COMMON, high, other) << 8) | payload
    else:
        exponent = torch.where(code < _COMMON, code + base, other)
        bits = ((payload & 128) << 8) | (payload & 127) | (exponent << 7)
    return bits.short().view(torch.bfloat16).transpose(1, 2).reshape(n, k)


@cache
def _can_permute(device: torch.device) -> bool:
    """Guard the NVIDIA PTX specialization without initializing CUDA at import."""
    if (
        device.type != "cuda"
        or not torch.version.cuda
        or torch.version.hip
        or not callable(getattr(tl, "inline_asm_elementwise", None))
        or not callable(getattr(tl, "split", None))
    ):
        return False
    try:
        if Version(getattr(triton, "__version__", "")) < _MIN_TRITON:
            return False
    except InvalidVersion:
        return False
    props = torch.cuda.get_device_properties(device)
    return bool(
        props.major >= _BF16_CAPABILITY and props.shared_memory_per_block_optin >= _MIN_SHARED
    )


def _offsets(weight: Tensor, columns: int) -> Iterator[int]:
    """Try a well-covered high-byte palette before the original exponent layout."""
    use_bytes = columns in (_BYTE_TILE, _SHARED_TILE) and _can_permute(weight.device)
    bins = 2 * _EXPONENTS if use_bytes else _EXPONENTS
    counts = torch.zeros(bins, device=weight.device, dtype=torch.int64)
    for bits in weight.view(torch.int16).flatten().split(_CHUNK_ELEMENTS):
        counts += torch.bincount((bits.int() >> 7) & (bins - 1), minlength=bins)
    if use_bytes:
        signed_high = counts.reshape(2, _SIGN_BIT, 2).sum(2)
        windows = signed_high.unfold(1, _PER_SIGN, 1).sum(2)
        coverage = windows.sum(0).masked_fill_(windows.amin(0) == 0, 0)
        # Limit packing retries when more than four values per group on
        # average fall outside the palette. Only _encode proves a fit.
        hits, start = coverage.max(0)
        if int(hits) * _GROUP >= weight.numel() * (_GROUP - _EXCEPTIONS):
            yield _HIGH_TAG + int(start)
        counts = counts.view(2, _EXPONENTS).sum(0)
    yield int(counts.unfold(0, _COMMON, 1).sum(1).argmax())


def _chunks(
    weight: Tensor, columns: int, *, interleave: bool = False
) -> Iterator[tuple[slice, slice, Tensor]]:
    n, k = weight.shape
    block_step = max(1, _CHUNK_ELEMENTS // (columns * k))
    depth_step = max(1, _CHUNK_ELEMENTS // (columns * _GROUP))
    # When one full-width tile exceeds the budget, split its K groups instead.
    for i in range(0, n // columns, block_step):
        blocks = slice(i, i + block_step)
        for j in range(0, k // _GROUP, depth_step):
            depth = slice(j, j + depth_step)
            tile = weight[:, j * _GROUP : (j + depth_step) * _GROUP]
            if interleave:
                # Keep both halves of each SwiGLU pair in the same accumulator tile.
                rows = slice(i * columns // 2, (i + block_step) * columns // 2)
                gate, up = tile.chunk(2)
                chunk = torch.stack((gate[rows], up[rows]), dim=1).flatten(0, 1)
            else:
                chunk = tile[i * columns : (i + block_step) * columns].contiguous()
            yield blocks, depth, chunk


def _encode(
    weight: Tensor, mantissas: Tensor, codes: Tensor, exceptions: Tensor, base: int
) -> bool:
    blocks, depth, columns, _ = mantissas.shape
    bits = weight.view(torch.int16).view(blocks, columns, depth, _GROUP).transpose(1, 2).int()
    if base >= _HIGH_TAG:
        payload = bits.byte()
        symbol = (bits >> 8) & 255
        index = (symbol & 127) - (base % _HIGH_TAG)
        uncommon = (index < 0) | (index >= _PER_SIGN)
        code = index + (symbol >> 7) * _PER_SIGN
    else:
        payload = ((bits & 127) | ((bits >> 8) & 128)).byte()
        symbol = (bits >> 7) & 255
        code = symbol - base
        uncommon = (code < 0) | (code >= _COMMON)
    mantissas.copy_(payload.view(torch.int16))
    shift = _table_shift(base)
    along_k = exceptions.shape[1] != depth
    if along_k:
        # Put neighboring K slices of a channel next to each other. The
        # payload stays in its original order throughout encoding.
        def group_depth(tensor: Tensor) -> Tensor:
            return tensor.unflatten(1, (depth >> shift, 1 << shift)).transpose(2, 3)

        symbol, code, uncommon = map(group_depth, (symbol, code, uncommon))
    groups = (*exceptions.shape[:3], _GROUP << shift)
    symbol = symbol.reshape(groups)
    code = code.reshape(groups)
    uncommon = uncommon.reshape(groups)
    exceptions.zero_()
    for slot in range(_EXCEPTIONS):
        value = torch.where(uncommon, symbol, _EXPONENTS).amin(-1, keepdim=True)
        take = uncommon & (symbol == value)
        code.masked_fill_(take, _COMMON + slot)
        exceptions |= (value & 255) << (8 * slot)
        uncommon &= ~take
    if uncommon.any():
        return False
    if along_k:
        code = code.view(blocks, depth >> shift, columns, 1 << shift, _GROUP).transpose(2, 3)
    code = code.reshape(blocks, depth, columns, _GROUP)
    pairs = (code[..., ::2] | (code[..., 1::2] << 4)).byte()
    codes.copy_(pairs.view(torch.int16))
    return True


def _formats(weight: Tensor, columns: int) -> Iterator[tuple[int, bool]]:
    blocks, depth, _ = _shape(*weight.shape, columns)
    for base in _offsets(weight, columns):
        if base >= _HIGH_TAG and blocks > 1 and depth >= _MIN_TILE:
            sms = torch.cuda.get_device_properties(weight.device).multi_processor_count
            if columns == _BYTE_TILE or blocks >= sms:
                for shift in _SHARED_SHIFTS:
                    if shift and depth % (1 << shift) == 0:
                        yield base + shift * _HIGH_TAG, True
        for shift in _shifts(columns, base):
            yield base + shift * _HIGH_TAG, False


def _orient(buffer: Tensor, *, depth_major: bool) -> Tensor:
    if not depth_major:
        return buffer
    blocks, depth, *tail = buffer.shape
    return buffer.view(depth, blocks, *tail).transpose(0, 1)


def pack(weight: Tensor, columns: int, *, swiglu: bool = False) -> _Packed | None:
    """Encode a BF16 matrix, interleaving gate and up rows for fused SwiGLU only."""
    if (
        not isinstance(weight, Tensor)
        or weight.ndim != _MATRIX_DIMS
        or weight.dtype != torch.bfloat16
        or not weight.is_contiguous()
    ):
        msg = "Expected a contiguous two-dimensional BF16 weight."
        raise ValueError(msg)
    blocks, depth, _ = _shape(*weight.shape, columns)
    shape = (blocks, depth, columns)
    low = torch.empty((*shape, _GROUP // 2), dtype=torch.int16, device=weight.device)
    selectors = torch.empty((*shape, _GROUP // 4), dtype=torch.int16, device=weight.device)
    for base, depth_major in _formats(weight, columns):
        shift = _table_shift(base)
        span = shift if depth_major else 0
        tables = (depth >> shift, columns) if depth_major else (depth, columns >> shift)
        mantissas = _orient(low, depth_major=depth_major)
        codes = _orient(selectors, depth_major=depth_major)
        exceptions = _orient(
            torch.empty((blocks, *tables, 1), dtype=torch.int32, device=weight.device),
            depth_major=depth_major,
        )
        for block_slice, k_slice, source in _chunks(weight, columns, interleave=swiglu):
            if source.shape[1] % (_GROUP << span):
                break
            palettes = slice(k_slice.start >> span, k_slice.stop >> span)
            chunk = (
                mantissas[block_slice, k_slice],
                codes[block_slice, k_slice],
                exceptions[block_slice, palettes],
                base,
            )
            if not _encode(source, *chunk):
                break
            if not torch.equal(_decode_bits(*chunk).view(torch.int16), source.view(torch.int16)):
                msg = "Packed BF16 weights failed the bitwise round-trip check."
                raise RuntimeError(msg)
        else:
            return mantissas, codes, exceptions, base
    return None


@triton.jit  # ty: ignore[dynamic-function-decorator-return] -- optional GPU dependency
def _interleave(pair, four, table, base, bn: tl.constexpr):  # noqa: ANN001, ANN202
    # Each register holds four table entries. The fourth register is the
    # exception table for one or more rows at the current K offset.
    origin = tl.cast(base, tl.uint32) * 0x01010101
    bank0 = origin + 0x03020100
    bank1 = origin + 0x81800504
    bank2 = origin + 0x85848382
    lower, upper = tl.split(tl.reshape(pair, (bn, 16, 2)))
    # The high bit of each selector chooses a bank. The final permutations
    # interleave four exact low bytes with the selected high bytes.
    first, last = tl.inline_asm_elementwise(
        asm="""
        {
            .reg .b32 hidx, sel, lo, hi, e;
            .reg .b32 pair0;
            xor.b32 hidx, $4, 0x8888;
            shr.u32 sel, $4, 1;
            lop3.b32 sel, sel, 0x4444, 0x3210, 0xea;
            prmt.b32 lo, $5, $6, $4;
            prmt.b32 hi, $7, $8, hidx;
            prmt.b32 e, lo, hi, sel;
            prmt.b32 pair0, $2, e, 0x5140;
            prmt.b32 $1, $3, e, 0x7160;
            mov.b32 $0, pair0;
        }
        """,
        constraints="=r,=r,r,r,r,r,r,r,r",
        args=[
            lower.to(tl.uint32),
            upper.to(tl.uint32),
            four.to(tl.uint32),
            bank0,
            bank1,
            bank2,
            table[:, None],
        ],
        dtype=(tl.uint32, tl.uint32),
        is_pure=True,
        pack=1,
    )
    # Narrow the joins before the dot product to preserve its BF16 reduction order.
    even = tl.reshape(tl.join(first.to(tl.uint16), last.to(tl.uint16)), (bn, 32))
    odd = tl.reshape(tl.join((first >> 16).to(tl.uint16), (last >> 16).to(tl.uint16)), (bn, 32))
    return tl.reshape(tl.join(even, odd), (bn, 64))


@triton.jit  # ty: ignore[dynamic-function-decorator-return] -- optional GPU dependency
def _gated(gate, value):  # noqa: ANN001, ANN202
    # Match the separate kernels' BF16 rounding after projection and after SiLU.
    f = gate.to(tl.bfloat16).to(tl.float32)
    return (f / (1.0 + tl.exp(-f))).to(tl.bfloat16) * value.to(tl.bfloat16)


@triton.jit  # ty: ignore[dynamic-function-decorator-return] -- optional GPU dependency
def _store_projection(acc, y, rows, tile, m, n, bm: tl.constexpr, bn: tl.constexpr, swiglu: tl.constexpr):  # noqa: ANN001, ANN202, PLR0913, PLR0917, E501  # fmt: skip
    if not swiglu:
        cols = tile * bn + tl.arange(0, bn)
        tl.store(y + rows[:, None] * n + cols[None, :], acc, mask=rows[:, None] < m)
        return
    gate, value = tl.split(tl.reshape(acc, (bm, bn // 2, 2)))
    col = tile * (bn // 2) + tl.arange(0, bn // 2)
    result = _gated(gate, value)
    tl.store(y + rows[:, None] * (n // 2) + col[None, :], result, mask=rows[:, None] < m)


@triton.jit  # ty: ignore[dynamic-function-decorator-return] -- optional GPU dependency
def _swiglu_linear(x, w, y, m, n, k, group, bm: tl.constexpr, bn: tl.constexpr):  # noqa: ANN001, ANN202, PLR0913, PLR0917  # fmt: skip
    """Multiply one input tile by the gate and up tiles of the same output columns."""
    pid = tl.program_id(0)
    row = (pid % group) * bm + tl.arange(0, bm)
    col = (pid // group) * bn + tl.arange(0, bn)
    offsets = tl.arange(0, 64)
    a = x + tl.where(row < m, row, 0)[:, None] * k + offsets[None, :]
    b = w + col[:, None] * k + offsets[None, :]
    gate = tl.zeros((bm, bn), tl.float32)
    value = tl.zeros((bm, bn), tl.float32)
    for i in range(k // 64):
        inputs = tl.load(a + i * 64)
        gates = tl.load(b + i * 64)
        values = tl.load(b + n * k + i * 64)
        gate = tl.dot(inputs, tl.trans(gates), gate)
        value = tl.dot(inputs, tl.trans(values), value)
    tl.store(y + row[:, None] * n + col[None, :], _gated(gate, value), mask=row[:, None] < m)


@triton.jit  # ty: ignore[dynamic-function-decorator-return] -- optional GPU dependency
def _packed_linear(x, mantissas, codes, exceptions, y, m, n, k, base, progress, step, group, bn: tl.constexpr, common: tl.constexpr, bm: tl.constexpr, table_shift: tl.constexpr, high_bytes: tl.constexpr, permute: tl.constexpr, strips: tl.constexpr, depth_major: tl.constexpr, swiglu: tl.constexpr):  # noqa: ANN001, ANN202, PLR0913, PLR0917, E501  # fmt: skip
    pid = tl.program_id(0)
    if progress is not None:
        tl.store(progress, step, mask=pid == 0)
    # Prompts split into row blocks. Consecutive programs then reuse one weight tile from L2.
    tile = pid if group is None else pid // group
    rows = tl.arange(0, bm) if group is None else (pid % group) * bm + tl.arange(0, bm)
    cols = tile * bn + tl.arange(0, bn)
    # Three row groups share one unpacked weight tile. Only the last can be incomplete.
    src = rows if strips else tl.where(rows < m, rows, 0)
    final = tl.where(rows + 2 * bm < m, rows + 2 * bm, 0)
    offsets = tl.arange(0, 64)
    acc = tl.zeros((bm, bn), tl.float32)
    middle = acc
    tail = acc
    for i in range(k // 64):
        if depth_major:
            line = i * n + cols
            palette = (i >> table_shift) * n + cols
        else:
            line = (tile * (k // 64) + i) * bn + tl.arange(0, bn)
            palette = line >> table_shift
        a = tl.load(x + src[:, None] * k + i * 64 + offsets[None, :])
        # Byte loads can widen Triton's K lanes and change the accumulation order.
        pair = tl.load(mantissas + line[:, None] * 32 + tl.arange(0, 32)[None, :]).to(tl.uint16)
        four = tl.load(codes + line[:, None] * 16 + tl.arange(0, 16)[None, :]).to(tl.uint16)
        table = tl.load(exceptions + palette).to(tl.uint32)
        if permute:
            bits = _interleave(pair, four, table, base, bn)
        else:
            payload = tl.reshape(
                tl.join((pair & 255).to(tl.uint16), (pair >> 8).to(tl.uint16)), (bn, 64)
            ).to(tl.uint32)
            pair_ids = tl.reshape(
                tl.join((four & 255).to(tl.uint16), (four >> 8).to(tl.uint16)), (bn, 32)
            )
            code = tl.reshape(
                tl.join((pair_ids & 15).to(tl.uint16), (pair_ids >> 4).to(tl.uint16)), (bn, 64)
            ).to(tl.uint32)
            other = (table[:, None] >> ((code & 3) * 8)) & 255
            if high_bytes:
                # A buffer may have been copied from a PTX-capable device.
                per_sign = common // 2
                index = code.to(tl.int32)
                high = (base + index % per_sign + (index // per_sign) * 128).to(tl.uint32)
                bits = (tl.where(code < common, high, other) << 8) | payload
            else:
                exponent = tl.where(code < common, code + base, other)
                bits = ((payload & 128) << 8) | (payload & 127) | (exponent << 7)
        w = bits.to(tl.uint16).to(tl.bfloat16, bitcast=True)
        acc = tl.dot(a, tl.trans(w), acc)
        if strips:
            b = tl.load(x + (rows[:, None] + bm) * k + i * 64 + offsets[None, :])
            c = tl.load(x + final[:, None] * k + i * 64 + offsets[None, :])
            middle = tl.dot(b, tl.trans(w), middle)
            tail = tl.dot(c, tl.trans(w), tail)
    _store_projection(acc, y, rows, tile, m, n, bm, bn, swiglu)
    if strips:
        _store_projection(middle, y, rows + bm, tile, m, n, bm, bn, swiglu)
        _store_projection(tail, y, rows + 2 * bm, tile, m, n, bm, bn, swiglu)


def _byte_stages(
    rows: int, columns: int, depth: int, shared_bytes: int, *, underfilled: bool
) -> int:
    """Overlap more loads when long reductions cannot fill the GPU with independent tiles."""
    if columns == _SHARED_TILE:
        if rows != 3 * _MIN_TILE:
            return _DEFAULT_STAGES
        baseline, limit = _DEFAULT_STAGES, _DEFAULT_STAGES + 1
    else:
        baseline, limit = _BYTE_STAGES, _DEEP_STAGES
    if not underfilled or depth < limit * _MIN_PIPELINE_CYCLES:
        return baseline
    # One BF16 input tile, low bytes, packed selectors and one palette per weight row.
    per_stage = 2 * rows * _GROUP + columns * (_GROUP + _GROUP // 2 + _EXCEPTIONS)
    # Leave room for converting the FP32 accumulator layout before storing the result.
    available = shared_bytes - 4 * rows * columns
    return max(baseline, min(limit, available // per_stage))


def project(  # noqa: PLR0913
    x: Tensor,
    mantissas: Tensor,
    codes: Tensor,
    exceptions: Tensor,
    base: int,
    *,
    warps: int,
    stages: int,
    swiglu: bool = False,
    progress: Tensor | None = None,
    step: int = 0,
) -> Tensor:
    """Apply packed weights with the original 64-wide BF16 reduction and FP32 accumulator."""
    n, k = _layout(mantissas, codes, exceptions, base)
    columns = mantissas.shape[2]
    high_bytes = base >= _HIGH_TAG
    permute = high_bytes and columns in _PROMPT_ROWS and _can_permute(mantissas.device)
    if (
        not isinstance(x, Tensor)
        or not x.is_cuda
        or x.device != mantissas.device
        or x.ndim != _MATRIX_DIMS
        or not 0 < x.shape[0] <= (_PROMPT_ROWS[columns] if permute else _MAX_ROWS)
        or x.shape[0] * max(n, k) >= _INDEX_LIMIT
        or x.shape[1] != k
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
    ):
        msg = "Expected supported contiguous BF16 input rows within 32-bit indexing limits."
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
    blocks = triton.cdiv(m, _MAX_ROWS)
    tile_rows = max(_MIN_TILE, min(_MAX_ROWS, triton.next_power_of_2(m)))
    strips = permute and warps == _BYTE_WARPS and 2 * _MIN_TILE < m <= 3 * _MIN_TILE
    if (
        permute
        and (columns == _BYTE_TILE or strips)
        and _MIN_TILE < m <= _MAX_ROWS
        and warps == _BYTE_WARPS
        and stages == _DEFAULT_STAGES
    ):
        device = torch.cuda.get_device_properties(x.device)
        stages = _byte_stages(
            3 * _MIN_TILE if strips else tile_rows,
            columns,
            k // _GROUP,
            device.shared_memory_per_block_optin,
            underfilled=n // columns < device.multi_processor_count,
        )
    out = x.new_empty((m, n // 2 if swiglu else n))
    _packed_linear[(n // columns * blocks,)](
        x,
        mantissas,
        codes,
        exceptions,
        out,
        m,
        n,
        k,
        base % _HIGH_TAG,
        progress,
        step,
        blocks if blocks > 1 else None,
        columns,
        _COMMON,
        _MIN_TILE if strips else tile_rows,
        _table_shift(base),
        high_bytes,
        permute,
        strips,
        not mantissas.is_contiguous(),
        swiglu,
        num_warps=warps,
        num_stages=stages,
    )
    return out


def prompt_rows(buffers: Sequence[Tensor], base: int) -> int:
    """Return the tallest input that reads packed weights."""
    columns = buffers[0].shape[2] if buffers else 0
    if base < _HIGH_TAG or columns not in _PROMPT_ROWS or not _can_permute(buffers[0].device):
        return _MAX_ROWS
    return _PROMPT_ROWS[columns]


def prompt(
    x: Tensor, weight: Tensor, buffers: Sequence[Tensor], base: int, *, swiglu: bool
) -> Tensor | None:
    """Use packed weights while DRAM limits a prompt, then fuse SwiGLU once arithmetic does."""
    m, (n, k) = x.shape[0], weight.shape
    if x.shape[1] != k or not x.is_contiguous():
        return None
    if _MAX_ROWS < m <= prompt_rows(buffers, base):
        mantissas, codes, exceptions = buffers
        stages = _DEFAULT_STAGES + (mantissas.shape[2] == _BYTE_TILE)
        return project(
            x, mantissas, codes, exceptions, base, warps=_BYTE_WARPS, stages=stages, swiglu=swiglu
        )
    n //= 2
    blocks = triton.cdiv(m, _GATED_ROWS)
    if not swiglu or n % _GATED_COLUMNS or blocks > _MAX_BLOCKS:
        return None
    out = x.new_empty((m, n))
    _swiglu_linear[(n // _GATED_COLUMNS * blocks,)](
        x,
        weight,
        out,
        m,
        n,
        k,
        blocks,
        _GATED_ROWS,
        _GATED_COLUMNS,
        num_warps=8,
        num_stages=_DEFAULT_STAGES,
    )
    return out
