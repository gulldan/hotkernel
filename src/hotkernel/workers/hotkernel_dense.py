"""Batch-independent BF16 projections for an isolated vLLM worker."""

import ctypes
import operator
from collections import Counter
from collections.abc import Callable
from functools import cache
from importlib import import_module
from types import ModuleType
from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl
from packaging.version import Version
from triton.runtime.errors import OutOfResources
from typing_extensions import override
from vllm import _custom_ops, envs
from vllm.model_executor.determinism.batch_invariant import linear_batch_invariant
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod
from vllm.v1.worker.gpu_worker import Worker

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import GrammarOutput

    from .hotkernel_lookahead import Lookahead
    from .hotkernel_prefetch import Prefetcher

_MATRIX_DIMS = 2
_ROW_TILE = 16
_PACKED_TILE = 64
_WIDE_TILE = 128
_PREFILL_ROWS = 32
_VERIFY_ROWS = 64
_MAX_GROUP = 8
_K = 64  # Match vLLM's invariant BF16 reduction order across all batch sizes.
_INDEX_LIMIT = 2**31
_MAX_GRID_Y = 65535
_MIN_SHARED = 96 * 1024
_BF16_CAPABILITY = 8
_launched: set[tuple[int, int]] = set()
_prefill_launched: set[tuple[int, int]] = set()
_packed_launched: set[tuple[int, int]] = set()
_swiglu_launched: set[tuple[int, int]] = set()
_prefetchers: list["Prefetcher"] = []


@triton.jit  # ty: ignore[dynamic-function-decorator-return] -- optional GPU dependency
def _linear(x, w, y, m, n, k, bm: tl.constexpr, bn: tl.constexpr, bk: tl.constexpr, group: tl.constexpr = 1):  # noqa: ANN001, ANN202, PLR0913, PLR0917, E501  # fmt: skip
    # Nearby programs reuse one weight tile across a group of prompt rows.
    pid = tl.program_id(0)
    row = (tl.program_id(1) * group + pid % group) * bm + tl.arange(0, bm)
    col = (pid // group) * bn + tl.arange(0, bn)
    offsets = tl.arange(0, bk)
    a = x + tl.where(row < m, row, 0)[:, None] * k + offsets[None, :]
    b = w + col[:, None] * k + offsets[None, :]
    acc = tl.zeros((bm, bn), tl.float32)
    for i in range(k // bk):
        inputs = tl.load(a + i * bk)
        weights = tl.load(b + i * bk)
        acc = tl.dot(inputs, tl.trans(weights), acc)
    tl.store(y + row[:, None] * n + col[None, :], acc, mask=row[:, None] < m)


def _tile(m: int, n: int, sms: int) -> tuple[int, int, int, int]:
    """Choose exact column tiles and enough independent work for this GPU."""
    if m <= _ROW_TILE:
        columns = next((b for b in (_WIDE_TILE, 64, 32) if n % b == 0 and n // b * 2 >= sms), 16)
        return _ROW_TILE, columns, min(8, columns // 8), 4 if columns == _WIDE_TILE else 5
    rows = 128 if m >= 8 * 128 and (m // 128) * (n // 64) >= sms else 64
    columns = next((b for b in (64, 32) if n % b == 0), 16)
    return rows, columns, 4, 3


def _prefill_tile(m: int, n: int, sms: int) -> tuple[int, int, int, int]:
    """Reserve wide tiles for grids that can keep the multiprocessors occupied."""
    if m <= _ROW_TILE:
        return _tile(m, n, sms)
    rows = _PREFILL_ROWS if m <= _PREFILL_ROWS else 64
    if m >= _WIDE_TILE and (m // _WIDE_TILE) * (n // 64) >= 2 * sms:
        rows = _WIDE_TILE
    blocks = triton.cdiv(m, rows)
    if rows == _WIDE_TILE and n % _WIDE_TILE == 0 and blocks * (n // _WIDE_TILE) >= 2 * sms:
        return rows, _WIDE_TILE, 8, 3
    columns = next((b for b in (64, 32) if n % b == 0 and blocks * (n // b) >= sms), 16)
    return rows, columns, 2 if rows == _PREFILL_ROWS else 4, 3


def _eligible(weight: torch.Tensor) -> bool:
    return bool(
        isinstance(weight, torch.Tensor)
        and weight.is_cuda
        and weight.dtype == torch.bfloat16
        and weight.ndim == _MATRIX_DIMS
        and weight.is_contiguous()
        and 0 < weight.numel() < _INDEX_LIMIT
        and weight.shape[0] % _ROW_TILE == 0
        and weight.shape[1] % _K == 0
    )


def _project(
    x: torch.Tensor, weight: torch.Tensor, *, prefill: bool = False, verify_prompt: bool = False
) -> torch.Tensor:
    if not _eligible(weight) or x.ndim != _MATRIX_DIMS or x.device != weight.device:
        msg = "Invalid input or weight for a dense CUDA projection."
        raise ValueError(msg)
    m, k = x.shape
    n, width = weight.shape
    if k != width or x.dtype != weight.dtype:
        msg = "Incompatible projection width or dtype."
        raise ValueError(msg)
    if not m or not x.is_contiguous() or m * max(n, k) >= _INDEX_LIMIT:
        return linear_batch_invariant(x, weight)
    device = torch.cuda.get_device_properties(x.device)
    sms = device.multi_processor_count
    if verify_prompt:
        tile = _prompt_tile(m, n, sms)
        if tile is None or device.shared_memory_per_block_optin < _MIN_SHARED:
            return linear_batch_invariant(x, weight)
    else:
        tile = (_prefill_tile if prefill else _tile)(m, n, sms)
    bm, bn, warps, stages = tile
    blocks = triton.cdiv(m, bm)
    if blocks > _MAX_GRID_Y:
        return linear_batch_invariant(x, weight)
    out = x.new_empty((m, n))
    # A power-of-two divisor gives a rectangular launch without a partial group.
    group = min(_MAX_GROUP, blocks & -blocks) if prefill or verify_prompt else 1
    _linear[(n // bn * group, blocks // group)](
        x, weight, out, m, n, k, bm, bn, _K, group, num_warps=warps, num_stages=stages
    )
    _launched.add((n, k))
    if prefill and m > _ROW_TILE:
        _prefill_launched.add((n, k))
    return out


# Keep dynamic batch sizes out of torch.compile's graph specialization.
_ops = torch.library.Library("hotkernel_dense", "DEF")
_ops.define("project(Tensor x, Tensor weight) -> Tensor")
_ops.impl("project", _project, "CUDA")
_ops.define("prefill(Tensor x, Tensor weight) -> Tensor")
_ops.impl("prefill", lambda x, weight: _project(x, weight, prefill=True), "CUDA")


def _decode(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Leave large prompt matrices on the engine's persistent BF16 kernel."""
    if x.shape[0] > _ROW_TILE:
        return linear_batch_invariant(x, weight)
    return _project(x, weight)


_ops.define("decode(Tensor x, Tensor weight) -> Tensor")
_ops.impl("decode", _decode, "CUDA")


@torch.library.register_fake("hotkernel_dense::decode")
@torch.library.register_fake("hotkernel_dense::project")
@torch.library.register_fake("hotkernel_dense::prefill")  # ty: ignore[dynamic-function-decorator-return]
def _fake(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return x.new_empty((x.shape[0], weight.shape[0]))


def _packed_tile(
    n: int, sms: int, rows: int = _ROW_TILE, *, swiglu: bool = False
) -> tuple[int, int, int]:
    """Limit register pressure from the in-register BF16 decoder."""
    _, width, warps, stages = _tile(_ROW_TILE, n, sms)
    if swiglu and width >= _PACKED_TILE and n // _PACKED_TILE >= 2 * sms:
        # Leave room for the epilogue when there are two full waves of work.
        return _PACKED_TILE, 4, 2
    if width == _WIDE_TILE or rows > _ROW_TILE:
        return min(_PACKED_TILE, width), 4, 3
    return width, warps, stages


@cache
def _worker_module(name: str) -> ModuleType:
    """Support both package imports and the isolated vLLM worker directory."""
    return (
        import_module("." + name, __package__)
        if __package__ not in (None, "")
        else import_module(name)
    )


def _prompt_tile(m: int, n: int, sms: int) -> tuple[int, int, int, int] | None:
    """Use grouped prompt tiles only for short grids with little column parallelism."""
    columns = n // 64
    if m > _MAX_GROUP * _WIDE_TILE:
        return None
    if n % 64 or columns > sms or (columns * 2 > sms and (m % 64 or m > _WIDE_TILE)):
        return None
    blocks = triton.cdiv(m, 64) * columns
    if blocks <= 2 * sms:
        return 64, 64, 4, 4
    if blocks <= 4 * sms:
        return _WIDE_TILE, 64, 4, 3
    return None


def _prompt_probes(n: int, sms: int, limit: int, packed: int = _VERIFY_ROWS) -> list[int]:
    """Cover both alignment specializations of every kernel and selected row group."""
    stop = min(limit, _MAX_GROUP * _WIDE_TILE)
    # Packed blocks end at this height. Taller prompts use the original weights.
    edges = {
        rows
        for edge in (_VERIFY_ROWS, packed)
        for rows in (edge + 1, edge + _ROW_TILE)
        if rows <= stop
    }
    if n % 64 or n // 64 > sms:
        return sorted(edges)
    probes: dict[tuple[int, int, bool, bool], int] = {}
    for start in range(packed, stop, 64):
        for rows in (start + 1, start + _ROW_TILE, start + 64):
            if rows > stop or (tile := _prompt_tile(rows, n, sms)) is None:
                continue
            bm = tile[0]
            blocks = triton.cdiv(rows, bm)
            group = min(_MAX_GROUP, blocks & -blocks)
            probes.setdefault((bm, group, rows % _ROW_TILE == 0, rows % bm == 0), rows)
    return sorted(edges.union(probes.values()))


@torch.inference_mode()  # ty: ignore[dynamic-function-decorator-return] -- optional CUDA environment
def _warm_prompts(model: torch.nn.Module, sms: int, limit: int) -> None:
    checked = set()
    for layer in model.modules():
        method = getattr(layer, "quant_method", None)
        if (
            type(method) is not _Linear
            or not method.packed
            or method.mode not in {"verify", "swiglu"}
        ):
            continue
        weight = layer.weight
        n, k = weight.shape
        buffers = [layer.hk_mantissas, layer.hk_codes, layer.hk_exceptions]
        # Layers of one shape can share exception tables differently and need their own kernels.
        layout = (n, k, method.mode, layer.hk_base >> 8, buffers[0].is_contiguous())
        if layout in checked:
            continue
        checked.add(layout)
        packed = _worker_module("hotkernel_packing").prompt_rows(buffers, layer.hk_base)
        sizes = _prompt_probes(n, sms, min(limit, (_INDEX_LIMIT - 1) // max(n, k)), packed)
        if not sizes:
            continue
        generator = torch.Generator(device=weight.device).manual_seed(42)
        x = torch.randn(
            (sizes[-1], k), device=weight.device, dtype=weight.dtype, generator=generator
        )
        swiglu = method.mode == "swiglu"
        for rows in sizes:
            actual = _prompt(x[:rows], weight, buffers, layer.hk_base, swiglu=swiglu)
            expected = linear_batch_invariant(x[:rows], weight)
            if swiglu:
                expected = method.swiglu(expected)
            if not torch.equal(actual.view(torch.int16), expected.view(torch.int16)):
                msg = f"Grouped prompt projection failed the BF16 check at {rows} rows."
                raise RuntimeError(msg)


def _prompt(
    x: torch.Tensor, weight: torch.Tensor, buffers: list[torch.Tensor], base: int, *, swiglu: bool
) -> torch.Tensor:
    """Apply one prompt projection, fusing SwiGLU when a joint kernel covers this height."""
    if x.shape[0] and x.shape[0] * max(weight.shape) < _INDEX_LIMIT:
        module = _worker_module("hotkernel_packing")
        out = module.prompt(x, weight, buffers, base, swiglu=swiglu)
        if out is not None:
            _launched.add((weight.shape[0], weight.shape[1]))
            return out
    gate = _project(x, weight, verify_prompt=True)
    if not swiglu:
        return gate
    out = gate.new_empty((x.shape[0], weight.shape[0] // 2))
    if x.shape[0]:
        torch.ops._C.silu_and_mul(out, gate)  # noqa: SLF001 -- vLLM's registered CUDA operator
    return out


def _packed(  # noqa: PLR0913, PLR0917 -- positional torch.library schema
    x: torch.Tensor,
    weight: torch.Tensor,
    buffers: list[torch.Tensor],
    base: int,
    mode: str,
    slot: int = 0,
) -> torch.Tensor:
    prefetcher = _prefetchers[0] if _prefetchers else None
    if prefetcher is not None:
        prefetcher.observe(slot)
    rows = x.shape[0]
    swiglu = mode == "swiglu"
    limit = _VERIFY_ROWS if mode in ("verify", "verify_dense", "swiglu") else _ROW_TILE
    if not 0 < rows <= limit or rows * max(weight.shape) >= _INDEX_LIMIT:
        if swiglu or (mode == "verify" and rows > limit):
            return _prompt(x, weight, buffers, base, swiglu=swiglu)
        if mode in ("decode", "verify"):
            return _decode(x, weight)
        return _project(x, weight, prefill=mode == "prefill")
    mantissas, codes, exceptions = buffers
    n = weight.shape[0]
    if n != mantissas.shape[0] * mantissas.shape[2] or weight.shape[1] != x.shape[1]:
        msg = "Packed projection dimensions differ from the original weight."
        raise ValueError(msg)
    _, warps, stages = _packed_tile(
        n, torch.cuda.get_device_properties(x.device).multi_processor_count, rows, swiglu=swiglu
    )
    progress, step = prefetcher.begin(slot) if prefetcher is not None else (None, 0)
    result = _worker_module("hotkernel_packing").project(
        x,
        mantissas,
        codes,
        exceptions,
        base,
        warps=warps,
        stages=stages,
        swiglu=swiglu,
        progress=progress,
        step=step,
    )
    if prefetcher is not None:
        prefetcher.end(slot)
    if swiglu:
        _swiglu_launched.add((n, x.shape[1]))
    _packed_launched.add((n, x.shape[1]))
    _launched.add((n, x.shape[1]))
    return result


_ops.define(
    "packed(Tensor x, Tensor weight, Tensor[] buffers, int base, str mode, int slot=0) -> Tensor"
)
_ops.impl("packed", _packed, "CUDA")


@torch.library.register_fake("hotkernel_dense::packed")  # ty: ignore[dynamic-function-decorator-return]
def _fake_packed(  # noqa: PLR0913, PLR0917 -- positional torch.library schema
    x: torch.Tensor,
    weight: torch.Tensor,
    buffers: list[torch.Tensor],
    base: int,
    mode: str,
    slot: int = 0,
) -> torch.Tensor:
    del buffers, base, slot
    return x.new_empty((x.shape[0], weight.shape[0] // 2)) if mode == "swiglu" else _fake(x, weight)


def _apply(
    layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None
) -> torch.Tensor:
    if (
        bias is not None
        or x.ndim != _MATRIX_DIMS
        or not x.is_contiguous()
        or x.dtype != torch.bfloat16
        or x.device != layer.weight.device
    ):
        result = linear_batch_invariant(x, layer.weight, bias)
        activate = getattr(layer.quant_method, "swiglu", None)
        return activate(result) if activate is not None else result
    if layer.quant_method.packed:
        return torch.ops.hotkernel_dense.packed(
            x,
            layer.weight,
            [layer.hk_mantissas, layer.hk_codes, layer.hk_exceptions],
            layer.hk_base,
            layer.quant_method.mode,
            layer.hk_slot,
        )
    if layer.quant_method.decode_only:
        return torch.ops.hotkernel_dense.decode(x, layer.weight)
    if layer.quant_method.prefill:
        return torch.ops.hotkernel_dense.prefill(x, layer.weight)
    return torch.ops.hotkernel_dense.project(x, layer.weight)


class _Linear(UnquantizedLinearMethod):
    apply = staticmethod(_apply)
    packed = False


class _Embedding(UnquantizedEmbeddingMethod):
    apply = staticmethod(_apply)
    packed = False


def _install(model: torch.nn.Module, *, prefill: bool = False, decode_only: bool = False) -> int:
    """Preserve weights, tied lookups and any custom or quantized methods."""
    methods = {UnquantizedLinearMethod: _Linear, UnquantizedEmbeddingMethod: _Embedding}
    count = 0
    for layer in model.modules():
        replacement = methods.get(type(getattr(layer, "quant_method", None)))
        if replacement is not None and _eligible(getattr(layer, "weight", None)):
            layer.quant_method = replacement()
            layer.quant_method.prefill = prefill
            layer.quant_method.decode_only = decode_only
            count += 1
    return count


class _BlockTracer(torch.fx.Tracer):
    @override
    def is_leaf_module(self, m: torch.nn.Module, module_qualified_name: str) -> bool:
        del m, module_qualified_name
        return True


def _swiglu_path(graph: torch.fx.Graph) -> tuple[str, str, str] | None:
    """Require a single-use path through projection, activation and output layers."""
    live = [node for node in graph.nodes if node.users or node.op == "output"]
    try:
        inp, linear, left, act, down, out, end = live
    except ValueError:
        return None
    if inp.op != "placeholder" or end.op != "output" or end.args != (out,):
        return None
    for node, source in ((linear, inp), (act, left), (down, act)):
        if node.op != "call_module" or node.args != (source,) or node.kwargs:
            return None
    for node, source in ((left, linear), (out, down)):
        if (
            node.op != "call_function"
            or node.target is not operator.getitem
            or node.args != (source, 0)
        ):
            return None
    # Unpacking the ignored biases can emit two unused getitem nodes.
    for node in graph.nodes:
        if node not in live and not (
            node.op == "call_function"
            and node.target is operator.getitem
            and node.args in ((linear, 1), (down, 1))
        ):
            return None
    return str(linear.target), str(act.target), str(down.target)


def _swiglu_chain(block: torch.nn.Module) -> tuple[torch.nn.Module, str] | None:
    try:
        path = _swiglu_path(_BlockTracer().trace(block))
    except (TypeError, ValueError, RuntimeError, AttributeError, torch.fx.proxy.TraceError):
        return None
    if path is None:
        return None
    first, activation, last = (block.get_submodule(name) for name in path)
    if (
        type(first) is MergedColumnParallelLinear
        and type(activation) is SiluAndMul
        and type(last) is RowParallelLinear
        and first.tp_size == last.tp_size == 1
        and first.return_bias
        and last.return_bias
        and type(first.quant_method) is type(last.quant_method) is _Linear
        and first.quant_method.decode_only
        and first.bias is None
        and tuple(first.output_sizes) == (last.weight.shape[1],) * 2
        and first.weight.shape[0] == 2 * last.weight.shape[1]
    ):
        return first, path[1]
    return None


def _swiglu_pairs(model: torch.nn.Module) -> dict[torch.nn.Module, tuple[torch.nn.Module, str]]:
    pairs = {}
    if not callable(getattr(tl, "split", None)):
        return pairs
    for block in model.modules():
        children = tuple(type(child) for child in block.children())
        pattern = {MergedColumnParallelLinear, SiluAndMul, RowParallelLinear}
        if len(children) != len(pattern) or set(children) != pattern:
            continue
        if any(
            m._forward_hooks or m._forward_pre_hooks  # noqa: SLF001
            for m in block.modules()
        ):
            continue
        if pair := _swiglu_chain(block):
            first, name = pair
            pairs[first] = (block, name)
    return pairs


def _verify_packing(
    weight: torch.Tensor,
    packed: tuple[torch.Tensor, torch.Tensor, torch.Tensor, int],
    sizes: tuple[int, ...],
    sms: int,
    activation: torch.nn.Module | None,
) -> bool:
    """Test the MMA reduction order and activation rounding before mutating any modules."""
    module = _worker_module("hotkernel_packing")
    swiglu = activation is not None
    generator = torch.Generator(device=weight.device).manual_seed(42)
    probe = torch.randn(
        (sizes[-1], weight.shape[1]), device=weight.device, dtype=weight.dtype, generator=generator
    )
    for rows in sizes:
        _, warps, stages = _packed_tile(weight.shape[0], sms, rows, swiglu=swiglu)
        expected = linear_batch_invariant(probe[:rows], weight)
        if activation is not None:
            expected = activation(expected)
        try:
            if rows > _VERIFY_ROWS:
                actual = _prompt(probe[:rows], weight, list(packed[:3]), packed[3], swiglu=swiglu)
            else:
                actual = module.project(
                    probe[:rows], *packed, warps=warps, stages=stages, swiglu=swiglu
                )
        except OutOfResources:
            return False
        if not torch.equal(actual.view(torch.int16), expected.view(torch.int16)):
            return False
    return True


def _try_packing(
    layer: torch.nn.Module,
    sms: int,
    *,
    verify_drafts: bool,
    activation: torch.nn.Module | None = None,
) -> int:
    weight = layer.weight
    columns, _, _ = _packed_tile(weight.shape[0], sms)
    sizes = (1, _ROW_TILE - 1, _ROW_TILE)
    if verify_drafts:
        # Triton specializes aligned and partial batches separately for each tile height.
        sizes += tuple(
            rows
            for end in range(2 * _ROW_TILE, _VERIFY_ROWS + 1, _ROW_TILE)
            for rows in (end - _ROW_TILE + 1, end)
        )
    if activation is not None:
        sizes += (_VERIFY_ROWS + 1,)
    if sizes[-1] * max(weight.shape) >= _INDEX_LIMIT:
        return 0
    module = _worker_module("hotkernel_packing")
    packed = module.pack(weight, columns, swiglu=activation is not None)
    if packed is None or not _verify_packing(weight, packed, sizes, sms, activation):
        return 0
    for name, tensor in zip(("hk_mantissas", "hk_codes", "hk_exceptions"), packed[:3], strict=True):
        layer.register_buffer(name, tensor, persistent=False)
    layer.hk_base = packed[3]
    layer.hk_slot = 0
    method = layer.quant_method
    if activation is not None:
        method.swiglu = activation
        method.mode = "swiglu"
    elif method.decode_only:
        method.mode = "verify" if verify_drafts else "decode"
    elif method.prefill:
        method.mode = "prefill"
    else:
        method.mode = "verify_dense" if verify_drafts else "dense"
    method.packed = True
    return sum(int(t.nbytes) for t in packed[:3])


@torch.inference_mode()  # ty: ignore[dynamic-function-decorator-return] -- optional CUDA environment
def _install_packed(
    model: torch.nn.Module,
    sms: int,
    budget: int,
    *,
    verify_drafts: bool = False,
    fuse_swiglu: bool = False,
) -> dict[str, int]:
    """Cache reversible weights only for independent, bias-free linear projections."""
    owners = Counter(
        p.untyped_storage().data_ptr()
        for _, p in model.named_parameters(remove_duplicate=False)
        if p.is_cuda
    )
    layers = used = 0
    shared: Counter[str] = Counter()
    pairs = _swiglu_pairs(model) if fuse_swiglu and verify_drafts else {}
    for layer in model.modules():
        if (
            type(getattr(layer, "quant_method", None)) is not _Linear
            or getattr(layer, "bias", None) is not None
            or owners[layer.weight.untyped_storage().data_ptr()] != 1
            or layer.weight.numel() // _K * 100 > budget - used
        ):
            continue
        size = 0
        if layer in pairs:
            block, name = pairs[layer]
            size = _try_packing(
                layer, sms, verify_drafts=True, activation=block.get_submodule(name)
            )
            if size:
                block.set_submodule(name, torch.nn.Identity())
                shared["fused_swiglu_layers"] += 1
        if size or (size := _try_packing(layer, sms, verify_drafts=verify_drafts)):
            layers += 1
            used += size
            groups = layer.weight.numel() // _K
            if size < groups * 100:
                # Report equal units of 4,096 weights for both sharing axes.
                key = {98: "packed_pair_tiles", 97: "packed_quad_tiles"}[size // groups]
                shared[key] += groups // _K
    return {"packed_layers": layers, "packed_bytes": used, **shared}


class DenseWorker(Worker):
    """Test compatible projections without consulting checkpoint metadata."""

    _prefill = False
    _decode_only = False
    _verify_drafts = False

    @classmethod
    def _can_verify_drafts(cls, spec: object) -> bool:
        if getattr(spec, "method", None) != "suffix":
            return False
        return cls is DenseWorker or cls._decode_only

    def load_model(self, *, load_dummy_weights: bool = False) -> None:
        """Install only after the engine has loaded and prepared the actual weights."""
        device = torch.cuda.get_device_properties(self.device)
        if (
            not envs.VLLM_BATCH_INVARIANT
            or not torch.version.cuda
            or device.major < _BF16_CAPABILITY
            or device.shared_memory_per_block_optin < _MIN_SHARED
            or load_dummy_weights
        ):
            msg = "Dense projections require invariant replay and CUDA BF16 support."
            raise RuntimeError(msg)
        super().load_model(load_dummy_weights=False)
        _launched.clear()
        _prefill_launched.clear()
        _packed_launched.clear()
        _swiglu_launched.clear()
        _prefetchers.clear()
        self._eligible_layers = _install(
            self.model_runner.get_model(), prefill=self._prefill, decode_only=self._decode_only
        )
        if not self._eligible_layers:
            msg = "No eligible projections for the dense CUDA kernel."
            raise RuntimeError(msg)
        self._packing: dict[str, int] = {}
        self._lookahead: Lookahead | None = None
        self._attention: list[torch.nn.Module] = []
        extra = getattr(self.vllm_config, "additional_config", None)
        if isinstance(extra, dict) and extra.get("hotkernel_pack_bf16") is True:
            spec = getattr(self.vllm_config, "speculative_config", None)
            self._verify_drafts = self._can_verify_drafts(spec)
            self._prepare_packing(
                device.multi_processor_count,
                fuse_swiglu=extra.get("hotkernel_fuse_swiglu") is True,
            )
            if self._verify_drafts:
                self._prepare_attention(enabled=extra.get("hotkernel_group_attention") is True)
            if extra.get("hotkernel_prefetch") is True:
                self._prepare_prefetch()
            if self._verify_drafts:
                self._prepare_lookahead(enabled=extra.get("hotkernel_lookahead") is True)

    @override
    def sample_tokens(self, grammar_output: "GrammarOutput | None") -> object:
        """Load the first weights of the next pass once this step has launched its last kernel."""
        output = super().sample_tokens(grammar_output)
        for prefetcher in _prefetchers:
            prefetcher.warm()
        return output

    def _prepare_attention(self, *, enabled: bool) -> None:
        model = self.model_runner.get_model()
        try:
            module = _worker_module("hotkernel_attention")
            layers = len(module.groupable(model))
        except (ImportError, AttributeError):
            if enabled:
                raise
            return
        if layers:
            self._packing["groupable_attention_layers"] = layers
        if enabled:
            self._attention = module.install(model, _worker_module("hotkernel_native"))
            if not self._attention:
                msg = "No attention layer can use the grouped kernel in this environment."
                raise RuntimeError(msg)

    def _prepare_prefetch(self) -> None:
        layers = [
            m
            for m in self.model_runner.get_model().modules()
            if getattr(getattr(m, "quant_method", None), "packed", False)
        ]
        for slot, layer in enumerate(layers):
            layer.hk_slot = slot
        _prefetchers.append(
            _worker_module("hotkernel_prefetch").Prefetcher(
                [(m.hk_mantissas, m.hk_codes, m.hk_exceptions) for m in layers]
            )
        )

    def _prepare_lookahead(self, *, enabled: bool) -> None:
        try:
            module = _worker_module("hotkernel_lookahead")
            supported = module.supported(self.model_runner)
        except (ImportError, AttributeError, TypeError):
            if enabled:
                raise
            return
        if supported:
            self._packing["lookahead_supported"] = 1
        if enabled:
            self._lookahead = module.install(self.model_runner)

    def lookahead_counters(self) -> list[int]:
        """Snapshot proposals and target decisions outside a timed pass."""
        if self._lookahead is None:
            msg = "Lookahead was not installed on this worker."
            raise RuntimeError(msg)
        return [int(n) for n in self._lookahead.counters()]

    def _prepare_packing(self, sms: int, *, fuse_swiglu: bool) -> None:
        free, total = torch.cuda.mem_get_info(self.device)
        cfg = self.vllm_config.cache_config
        cap = int(total * cfg.gpu_memory_utilization) - torch.cuda.memory_allocated(self.device)
        # Reserve KV storage and leave half the remaining headroom for graphs and workspace.
        budget = (min(free, cap) - (getattr(cfg, "kv_cache_memory_bytes", None) or 0)) // 2
        if budget > 0 and getattr(self.vllm_config, "lora_config", None) is None:
            self._packing = _install_packed(
                self.model_runner.get_model(),
                sms,
                budget,
                verify_drafts=self._verify_drafts,
                fuse_swiglu=fuse_swiglu,
            )
        if not self._packing.get("packed_layers"):
            msg = "No eligible packed BF16 projections."
            raise RuntimeError(msg)
        l2 = torch.cuda.get_device_properties(self.device).L2_cache_size
        if self._packing["packed_bytes"] > l2:
            self._packing["prefetch_supported"] = 1
        if fuse_swiglu and not self._packing.get("fused_swiglu_layers"):
            msg = "No eligible SwiGLU block passed the fused BF16 projection checks."
            raise RuntimeError(msg)
        if self._decode_only and self._verify_drafts:
            limit = self.vllm_config.scheduler_config.max_num_batched_tokens
            _warm_prompts(self.model_runner.get_model(), sms, limit)
            _launched.clear()

    def projection_stats(self) -> dict[str, int | str]:
        """Report weight layouts actually dispatched, including graph capture."""
        stats: dict[str, int | str] = {
            "eligible_layers": self._eligible_layers,
            "launched_shapes": len(_launched),
        }
        if self._packing:
            stats.update(self._packing, packed_shapes=len(_packed_launched))
            if self._packing.get("fused_swiglu_layers"):
                stats["fused_swiglu_shapes"] = len(_swiglu_launched)
        if self._attention:
            stats["grouped_attention_layers"] = len(self._attention)
            stats["grouped_attention_launches"] = sum(a.launches for a in self._attention)
        if _prefetchers:
            stats["prefetch_passes"] = _prefetchers[0].passes
        if digest := getattr(self._lookahead, "draft_sha256", None):
            stats["draft_sha256"] = digest
        return stats


class PrefillWorker(DenseWorker):
    """Group larger projection launches while retaining the decode kernel."""

    _prefill = True

    @override
    def projection_stats(self) -> dict[str, int | str]:
        """Count distinct layouts dispatched on the larger-row path."""
        return {**super().projection_stats(), "prefill_shapes": len(_prefill_launched)}


# Only the isolated, greedy, single-rank serving benchmark may discard logits.
_SHORTLIST = 32
_SELECT_COLS = 1 << 16  # The selection key keeps a token ID in 16 bits.
# Triton 3.5 introduced automatic padding for single-row BF16 dot products on CUDA.
_RESCORE_ROWS = 1 if Version(triton.__version__) >= Version("3.5") else _ROW_TILE
_RESCORE_COLS = 16
_FP8_SM = 89
_NVFP4_DEVICES = ((12, 0), (12, 1))
_NVFP4_GROUP = 16
_NVFP4_ALIGNMENT = 32  # vLLM can load BF16 inputs with a single 256-bit vector instruction.
_head_shapes: set[tuple[int, int]] = set()
_nvfp4_shapes: set[tuple[int, int]] = set()


@triton.jit  # ty: ignore[dynamic-function-decorator-return] -- optional GPU dependency
def _score(x, w, scales, y, m, n, k, bn: tl.constexpr, bk: tl.constexpr, multi: tl.constexpr):  # noqa: ANN001, ANN202, PLR0913, PLR0917  # fmt: skip
    # Adjacent row groups read the same weight tile during draft verification.
    group = tl.program_id(0) if multi else 0
    column = tl.program_id(1) if multi else tl.program_id(0)
    row = group * 16 + tl.arange(0, 16)
    col = column * bn + tl.arange(0, bn)
    offsets = tl.arange(0, bk)
    a = x + tl.where(row < m, row, 0)[:, None] * k + offsets[None, :]
    b = w + col[:, None] * k + offsets[None, :]
    acc = tl.zeros((16, bn), tl.float32)
    for i in range(k // bk):
        inputs = tl.load(a + i * bk)
        weights = tl.load(b + i * bk).to(tl.bfloat16)
        acc = tl.dot(inputs, tl.trans(weights), acc)
    values = acc * tl.load(scales + col)[None, :]
    tl.store(y + row[:, None] * n + col[None, :], values, mask=row[:, None] < m)


def _pack_head(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep the original BF16 weight for tied lookups and exact candidate scores."""
    dtype = torch.float8_e4m3fn
    scales = torch.empty(len(weight), device=weight.device, dtype=torch.float32)
    packed = torch.empty_like(weight, dtype=dtype)
    for offset in range(0, len(weight), 4096):
        part = slice(offset, offset + 4096)
        tile = weight[part].float()
        scales[part] = (tile.abs().amax(dim=1) / torch.finfo(dtype).max).clamp_min(
            torch.finfo(torch.float32).tiny
        )
        packed[part] = tile / scales[part, None]
    return packed, scales


@triton.jit  # ty: ignore[dynamic-function-decorator-return] -- optional GPU dependency
def _score_nvfp4(x, xs, w, ws, out, m, n, k: tl.constexpr, bm: tl.constexpr, bn: tl.constexpr, bk: tl.constexpr):  # noqa: ANN001, ANN202, PLR0913, PLR0917, E501  # fmt: skip
    # Every row of a verified batch shares one weight tile.
    rows = tl.arange(0, bm)
    src = tl.where(rows < m, rows, 0)
    cols = tl.program_id(0) * bn + tl.arange(0, bn)
    values = tl.arange(0, bk // 2)
    groups = tl.arange(0, bk // 16)
    acc = tl.zeros((bm, bn), dtype=tl.float32)
    for i in range(k // bk):
        offsets = i * (bk // 2) + values
        scale_offsets = i * (bk // 16) + groups
        a = tl.load(x + src[:, None] * (k // 2) + offsets[None, :])
        b = tl.load(w + cols[None, :] * (k // 2) + offsets[:, None])
        sx = tl.load(xs + src[:, None] * (k // 16) + scale_offsets[None, :])
        sw = tl.load(ws + cols[:, None] * (k // 16) + scale_offsets[None, :])
        acc = tl.dot_scaled(a, sx, "e2m1", b, sw, "e2m1", acc=acc)
    tl.store(out + rows[:, None] * n + cols[None, :], acc, mask=rows[:, None] < m)


def _supports_nvfp4(weight: torch.Tensor) -> bool:
    return bool(
        weight.shape[1] % _WIDE_TILE == 0
        and torch.cuda.get_device_capability(weight.device) in _NVFP4_DEVICES
        and hasattr(_custom_ops, "scaled_fp4_quant")
        and hasattr(tl, "dot_scaled")
    )


def _pack_nvfp4(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep row-major FP8 scales for the Triton block-scaled matrix product."""
    if not _eligible(weight) or weight.shape[0] % _WIDE_TILE or not _supports_nvfp4(weight):
        msg = "NVFP4 requires SM 120 or 121, 128-aligned BF16 weights and FP4 operators."
        raise ValueError(msg)
    # The same positive scale multiplies every candidate. Ranking does not need an unscale.
    data = weight.detach()
    if data.data_ptr() % _NVFP4_ALIGNMENT:
        data = data.clone()
    low, high = torch.aminmax(data)
    peak = torch.maximum(low.abs(), high.abs()).float().clamp_min_(1e-12)
    inverse = (6.0 * torch.finfo(torch.float8_e4m3fn).max / peak).reshape(1)
    return _custom_ops.scaled_fp4_quant(data, inverse, is_sf_swizzled_layout=False)


def _head_layout(weight: torch.Tensor, packed: torch.Tensor, scales: torch.Tensor) -> bool:
    n, k = weight.shape
    if packed.dtype == torch.uint8:
        return bool(
            _supports_nvfp4(weight)
            and packed.shape == (n, k // 2)
            and scales.shape == (n, k // _NVFP4_GROUP)
            and scales.dtype == torch.float8_e4m3fn
        )
    return bool(
        packed.shape == weight.shape
        and packed.dtype == torch.float8_e4m3fn
        and scales.shape == (n,)
        and scales.dtype == torch.float32
    )


def _rank(x: torch.Tensor, packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    m, k = x.shape
    n = packed.shape[0]
    scores = x.new_empty((m, n))
    if packed.dtype == torch.uint8:
        # Keep the global activation scale independent of the other requests in the batch.
        unit = torch.ones((1,), device=x.device, dtype=torch.float32)
        q, qs = _custom_ops.scaled_fp4_quant(x, unit, is_sf_swizzled_layout=False)
        depth = 2 * _WIDE_TILE if k % (2 * _WIDE_TILE) == 0 else _WIDE_TILE
        _score_nvfp4[(n // _WIDE_TILE,)](
            q,
            qs,
            packed,
            scales,
            scores,
            m,
            n,
            k,
            _VERIFY_ROWS,
            _WIDE_TILE,
            depth,
            num_warps=4,
            num_stages=2,
        )
        _nvfp4_shapes.add((n, k))
    else:
        multi = m > _ROW_TILE
        columns = n // _WIDE_TILE
        grid = (triton.cdiv(m, _ROW_TILE), columns) if multi else (columns,)
        _score[grid](
            x, packed, scales, scores, m, n, k, _WIDE_TILE, _K, multi, num_warps=4, num_stages=4
        )
    return scores


@triton.jit  # ty: ignore[dynamic-function-decorator-return] -- optional GPU dependency
def _rescore(x, weight, ids, out, n, k, shortlist: tl.constexpr, bm: tl.constexpr, bn: tl.constexpr, bk: tl.constexpr):  # noqa: ANN001, ANN202, PLR0913, PLR0917, E501  # fmt: skip
    """Gather this request's candidates and write only their exact logits."""
    row = tl.program_id(0)
    pos = tl.program_id(1) * bn + tl.arange(0, bn)
    token = tl.load(ids + row * shortlist + pos).to(tl.int32)
    offsets = tl.arange(0, bk)
    a = x + row * k + offsets
    b = weight + token[:, None] * k + offsets[None, :]
    # Preserve the BF16 reduction order in _linear, including its FP32 accumulator.
    acc = tl.zeros((bm, bn), tl.float32)
    for i in range(k // bk):
        inputs = tl.load(a + i * bk)
        candidates = tl.load(b + i * bk)
        block = tl.broadcast_to(inputs[None, :], (bm, bk))
        acc = tl.dot(block, tl.trans(candidates), acc)
    lanes = tl.arange(0, bm)
    destinations = tl.where(lanes == 0, row, 0)[:, None] * n + token[None, :]
    tl.store(out + destinations, acc, mask=lanes[:, None] == 0)


def _can_rank(m: int, n: int, k: int, columns: int, *, verify_drafts: bool) -> bool:
    """Bound each draft grid and its padded row offsets before launching CUDA kernels."""
    if m <= _ROW_TILE:
        return m > 0
    padded = (m + _ROW_TILE - 1) // _ROW_TILE * _ROW_TILE
    return (
        verify_drafts
        and m <= _VERIFY_ROWS
        and n // columns <= _MAX_GRID_Y
        and padded * max(n, k, _SHORTLIST) < _INDEX_LIMIT
    )


@cache
def _select() -> Callable[..., int] | None:
    """Compile the one-pass selection once, or keep torch.topk without a CUDA compiler."""
    library = _worker_module("hotkernel_native").build("hotkernel_shortlist")
    if library is None:
        return None
    pointer, integer = ctypes.c_void_p, ctypes.c_int
    library.launch.argtypes = [pointer, pointer, integer, integer, pointer]
    return library.launch


def _shortlist(scores: torch.Tensor) -> torch.Tensor:
    m, n = scores.shape
    launch = _select() if scores.is_contiguous() and n <= _SELECT_COLS else None
    if launch is None:
        return torch.topk(scores, _SHORTLIST, dim=1, sorted=False).indices.contiguous()
    ids = torch.empty((m, _SHORTLIST), device=scores.device, dtype=torch.int64)
    stream = torch.cuda.current_stream(scores.device).cuda_stream
    if status := launch(scores.data_ptr(), ids.data_ptr(), m, n, stream):
        msg = f"CUDA shortlist launch failed with status {status}."
        raise RuntimeError(msg)
    return ids


def _head(
    x: torch.Tensor,
    weight: torch.Tensor,
    packed: torch.Tensor,
    scales: torch.Tensor,
    verify_drafts: bool = False,  # noqa: FBT001, FBT002 -- positional torch.library schema
) -> torch.Tensor:
    """Shortlist in FP8 or NVFP4, then recompute every retained logit in BF16.

    The shortlist can miss the true winner. The caller must verify every generated
    token against a separate full-head run and reject even one mismatch.
    """
    if (
        not _eligible(weight)
        or weight.shape[0] % _WIDE_TILE
        or x.ndim != _MATRIX_DIMS
        or x.shape[1] != weight.shape[1]
        or x.dtype != weight.dtype
        or not _head_layout(weight, packed, scales)
        or not packed.is_contiguous()
        or not scales.is_contiguous()
        or not x.device == packed.device == scales.device == weight.device
    ):
        precision = "NVFP4" if packed.dtype == torch.uint8 else "FP8"
        msg = f"Incompatible CUDA tensors for the {precision} output head."
        raise ValueError(msg)
    m, k = x.shape
    n = weight.shape[0]
    if not x.is_contiguous() or not _can_rank(m, n, k, _WIDE_TILE, verify_drafts=verify_drafts):
        return _project(x, weight)
    if packed.dtype == torch.uint8 and x.data_ptr() % _NVFP4_ALIGNMENT:
        return _project(x, weight)
    scores = _rank(x, packed, scales)
    ids = _shortlist(scores)
    scores.fill_(-torch.inf)
    _rescore[(m, _SHORTLIST // _RESCORE_COLS)](
        x,
        weight,
        ids,
        scores,
        n,
        k,
        _SHORTLIST,
        _RESCORE_ROWS,
        _RESCORE_COLS,
        _K,
        num_warps=1 if _RESCORE_ROWS == 1 else 4,
        num_stages=4 if _RESCORE_ROWS == 1 else 5,
    )
    _head_shapes.add((n, k))
    return scores


_ops.define(
    "head(Tensor x, Tensor weight, Tensor packed, Tensor scales, "
    "bool verify_drafts=False) -> Tensor"
)
_ops.impl("head", _head, "CUDA")


@torch.library.register_fake("hotkernel_dense::head")  # ty: ignore[dynamic-function-decorator-return]
def _fake_head(
    x: torch.Tensor,
    weight: torch.Tensor,
    packed: torch.Tensor,
    scales: torch.Tensor,
    verify_drafts: bool = False,  # noqa: FBT001, FBT002 -- positional torch.library schema
) -> torch.Tensor:
    del packed, scales, verify_drafts
    return _fake(x, weight)


class _Head(_Embedding):
    verify_drafts = False

    @staticmethod
    @override
    def apply(
        layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        if bias is not None or x.ndim != _MATRIX_DIMS or x.dtype != torch.bfloat16:
            return linear_batch_invariant(x, layer.weight, bias)
        return torch.ops.hotkernel_dense.head(
            x, layer.weight, layer.hk_packed, layer.hk_scales, layer.quant_method.verify_drafts
        )


class HeadWorker(DenseWorker):
    """Opt-in experiment for greedy replay only. Never use for probabilities or sampling."""

    _pack = staticmethod(_pack_head)

    @override
    def load_model(self, *, load_dummy_weights: bool = False) -> None:
        from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead  # noqa: PLC0415

        super().load_model(load_dummy_weights=load_dummy_weights)
        _head_shapes.clear()
        _nvfp4_shapes.clear()
        device = torch.cuda.get_device_properties(self.device)
        head = getattr(self.model_runner.get_model(), "lm_head", None)
        if (
            device.major * 10 + device.minor < _FP8_SM
            or not isinstance(head, ParallelLMHead)
            or head.tp_size != 1
            or type(head.quant_method) is not _Embedding
            or head.org_vocab_size != head.weight.shape[0]
            or head.weight.shape[0] % _WIDE_TILE
            or getattr(head, "bias", None) is not None
        ):
            msg = "No eligible unquantized output head for shortlisting."
            raise RuntimeError(msg)
        packed, scales = self._pack(head.weight)
        head.register_buffer("hk_packed", packed, persistent=False)
        head.register_buffer("hk_scales", scales, persistent=False)
        head.quant_method = _Head()
        head.quant_method.verify_drafts = self._verify_drafts
        _select()

    @override
    def projection_stats(self) -> dict[str, int | str]:
        """Require evidence that the decoder actually requested shortlist scores."""
        return {
            **super().projection_stats(),
            "head_shapes": len(_head_shapes),
            "shortlist": _SHORTLIST,
            "native_shortlist": int(_select() is not None),
        }


class DecodeWorker(HeadWorker):
    """Combine native prompt processing with small-batch projections and head reranking."""

    _decode_only = True


class NVFP4Worker(DecodeWorker):
    """Rank output tokens with block-scaled NVFP4 on SM 120 and 121."""

    _pack = staticmethod(_pack_nvfp4)

    @override
    def projection_stats(self) -> dict[str, int | str]:
        """Count only layouts dispatched through the NVFP4 ranking kernel."""
        return {**super().projection_stats(), "nvfp4_shapes": len(_nvfp4_shapes)}
