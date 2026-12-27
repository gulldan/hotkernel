"""Torch profiling, model trials and peak calibration in the workload's own Python environment."""

from __future__ import annotations

import copy
import json
import math
import re
import runpy
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import torch
from torch.profiler import ProfilerActivity, profile

if TYPE_CHECKING:
    from collections.abc import Callable

    # The GEMM call, its arguments and the fp32 reference its output is checked against.
    Gemm = tuple[Callable[..., torch.Tensor], tuple[torch.Tensor, ...], torch.Tensor | None]

_RUNTIME_ROWS = (
    "cudaLaunchKernel",
    "cudaDeviceSynchronize",
    "cudaStreamSynchronize",
    "cudaEventRecord",
    "cudaEventSynchronize",
    "cudaMemcpy",
    "cudaMemset",
    "Lazy Function Loading",
    "Runtime Triggered Module Loading",
    "cudaFuncGetAttributes",
    "cudaModuleGetLoadingMode",
    "cudaGetDevice",
    "cudaMalloc",
    "cudaFree",
    "Activity Buffer Request",
)
# 256 MiB of bf16 per tensor: at 64 MiB the per-call timer overhead hid 7% of a 4090's read rate.
_STREAM_SHAPE = (16384, 8192)
_GEMM_N = 8192
_FP64_N = 2048  # FP64 is a small fraction of FP32 on most parts; 8192^3 can take minutes
_CALIBRATION_ITERS = 50
_REL_TOL = 2e-2
# The profiler's names for the dtypes `hotkernel new` can draw inputs in.
_NEW_DTYPES = {
    "c10::BFloat16": ("bf16", torch.bfloat16),
    "c10::Half": ("fp16", torch.float16),
    "float": ("fp32", torch.float32),
    "double": ("fp64", torch.float64),
}
_INPUT_NAMES = "xyzwvu"
_NVFP4_BLOCK = 16
_FP4_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_STAGE_LIMIT = 10
_OP_LIMIT = 8
_ROUNDTRIP = re.compile(r"round[ _-]?trip(?:$|[:/ ._-])", re.IGNORECASE)
_HOST_COPY = re.compile(r"\[?(?:CUDA )?memcpy (DtoH|HtoD)\b", re.IGNORECASE)


def _copy_pairs(stage: Any) -> list[tuple[float, float]]:  # noqa: ANN401 -- profiler event
    """Match transfers attached to CPU operations in one invocation of a marked region."""
    pending: dict[int, float] = {}
    pairs: list[tuple[float, float]] = []
    children = list(reversed(stage.cpu_children))
    while children:
        event = children.pop()
        if event.is_user_annotation and _ROUNDTRIP.match(event.key):
            continue
        children.extend(reversed(event.cpu_children))
        for kernel in event.kernels:
            direction = _HOST_COPY.match(kernel.name)
            if not direction or kernel.duration <= 0 or kernel.device < 0:
                continue
            if direction[1].lower() == "dtoh":
                pending[kernel.device] = kernel.duration
            elif kernel.device in pending:
                pairs.append((pending.pop(kernel.device), kernel.duration))
    return pairs


def _stage_operations(stage: Any, names: list[str]) -> None:  # noqa: ANN401 -- profiler event
    """Keep outer ATen calls in execution order, excluding their implementation details."""
    children = list(reversed(stage.cpu_children))
    while children and len(names) < _OP_LIMIT:
        event = children.pop()
        if event.is_user_annotation or not event.key.startswith("aten::"):
            children.extend(reversed(event.cpu_children))
            continue
        name = event.key.removeprefix("aten::").partition(".")[0][:48]
        if name and name not in names:
            names.append(name)


def _pipeline_stages(
    prof: profile, stages: list[dict[str, Any]], top: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Attach operations and transfer pairs only to the annotations that contain them."""
    limit = min(top, _STAGE_LIMIT)
    host = sorted(stages, key=lambda row: -row["cpu_time_us"])[:limit]
    operations: dict[str, list[str]] = {s["name"]: [] for s in host if s["device_time_us"] == 0}
    if not operations and not any(_ROUNDTRIP.match(s["name"]) for s in stages):
        return host, []
    groups: dict[str, dict[str, Any]] = {}
    for stage in prof.events():
        if not stage.is_user_annotation or str(stage.device_type).endswith("CUDA"):
            continue
        if stage.key in operations:
            _stage_operations(stage, operations[stage.key])
        if not _ROUNDTRIP.match(stage.key):
            continue
        pairs = _copy_pairs(stage)
        if not pairs:
            continue
        group = groups.setdefault(
            stage.key,
            {"name": stage.key, "pairs": 0, "dtoh_us": 0.0, "htod_us": 0.0, "cpu_time_us": 0.0},
        )
        group["pairs"] += len(pairs)
        group["dtoh_us"] += sum(a for a, _ in pairs)
        group["htod_us"] += sum(b for _, b in pairs)
        group["cpu_time_us"] += stage.cpu_time_total
    for i, row in enumerate(host):
        if names := operations.get(row["name"], []):
            host[i] = {**row, "operations": names}
    return host, sorted(groups.values(), key=lambda row: -row["cpu_time_us"])[:limit]


def _collect_trace(  # noqa: C901, PLR0912 -- one pass that sorts every profiler row
    call: Callable[[], object], top: int, steps: int | None = None, *, model: bool = False
) -> dict[str, Any]:
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=True,
        with_flops=model,
    ) as prof:
        for _ in range(steps or 1):
            call()
        torch.cuda.synchronize()
    kernels, ops, cpu, stages = [], [], [], []
    aten_ops = set()
    flops = 0
    for event in prof.key_averages(group_by_input_shape=steps is not None):
        us = getattr(event, "device_time_total", None)
        if us is None:
            us = getattr(event, "cuda_time_total", 0)
        us = float(us or 0)
        row = {
            "name": event.key,
            "device_time_us": round(us, 1),
            "calls": int(event.count),
            "avg_us": round(us / event.count, 2),
        }
        is_annotation = getattr(event, "is_user_annotation", False)
        if str(event.device_type).endswith("CUDA"):
            if us > 0 and not is_annotation:
                kernels.append(row)
            continue
        if event.key.startswith(_RUNTIME_ROWS):
            continue
        if event.input_shapes:
            row["input_shapes"] = str(event.input_shapes)[:200]
        if model:
            if is_annotation:
                stages.append({**row, "cpu_time_us": round(event.cpu_time_total, 1)})
            if event.key.startswith("aten::"):
                aten_ops.add(event.key)
                if us > 0:
                    flops += event.flops or 0
            self_cpu_us = float(event.self_cpu_time_total or 0)
            if self_cpu_us > 0:
                cpu.append({**row, "self_cpu_time_us": round(self_cpu_us, 1)})
        if us > 0:
            ops.append(row)
    kernels.sort(key=lambda row: -row["device_time_us"])
    ops.sort(key=lambda row: -row["device_time_us"])
    total = sum(row["device_time_us"] for row in kernels)
    for row in kernels:
        row["pct"] = round(100 * row["device_time_us"] / total, 2) if total else 0
    copies = [row for row in ops if row["name"] == "aten::copy_"]
    result = {
        "kernels": kernels[:top],
        "total_kernel_time_us": round(total, 1),
        "n_kernels": len(kernels),
        "ops": ops[:top],
        "profiled_calls": steps,
        "cuda_events": sum(row["calls"] for row in kernels),
        "tensor_copy_calls": sum(row["calls"] for row in copies),
        "ops_note": "inclusive GPU time per aten op (nested ops overlap; use kernels for shares)",
        "torch": torch.__version__,
    }
    if model:
        _add_new_targets(prof, ops[:top])
        cpu.sort(key=lambda row: -row["self_cpu_time_us"])
        stages.sort(key=lambda row: -row["device_time_us"])
        host_stages, roundtrips = _pipeline_stages(prof, stages, top)
        result.update(
            cpu_ops=cpu[:top],
            stages=stages[:top],
            cpu_stages=host_stages,
            roundtrips=roundtrips,
            aten_ops=sorted(aten_ops),
            stages_note="User annotations include child operations and may overlap.",
            estimated_flops_per_call=int(flops / (steps or 1)),
            tensor_copy_time_us=round(sum(row["device_time_us"] for row in copies), 1),
        )
    return result


def _new_target(
    name: str, shapes: list[Any], dtypes: list[str], values: list[Any]
) -> dict[str, Any] | None:
    """Return new_target() arguments that isolate one profiled op call, or None.

    Only a call `hotkernel new` can rebuild from shapes alone: a public torch function of that
    name whose arguments are tensors of one supported float dtype (a trailing None is left
    out), and which returns a tensor when tried once on random inputs of those shapes.
    """
    function = name.removeprefix("aten::")
    owner = next(
        (m for m in (torch.nn.functional, torch) if callable(getattr(m, function, None))), None
    )
    args = list(zip(shapes, dtypes, values, strict=False))
    while args and not args[-1][0] and not args[-1][1] and args[-1][2] is None:
        args.pop()
    kinds = {_NEW_DTYPES.get(dtype) for _, dtype, _ in args}
    if owner is None or function.startswith("_") or not 0 < len(args) <= len(_INPUT_NAMES):
        return None
    if len(kinds) != 1:
        return None
    kind = kinds.pop()
    if kind is None or not all(shape for shape, _, _ in args):
        return None
    dtype, torch_dtype = kind
    try:
        tried = getattr(owner, function)(
            *(torch.randn(*shape, device="cuda", dtype=torch_dtype) for shape, _, _ in args)
        )
    except Exception:  # noqa: BLE001 -- an op that needs more than shapes is simply not offered
        return None
    if not isinstance(tried, torch.Tensor):
        return None
    sizes = ["x".join(map(str, shape)) for shape, _, _ in args]
    return {
        "target": function,
        "from_": f"{owner.__name__}:{function}",
        "shape": sizes[0],
        "dtype": dtype,
        "extra": [f"{n}:{size}" for n, size in zip(_INPUT_NAMES[1:], sizes[1:], strict=False)],
    }


def _add_new_targets(prof: profile, ops: list[dict[str, Any]]) -> None:
    """Give each hot op row the new_target() arguments that isolate it, where shapes suffice."""
    # The raw Kineto events: they carry the argument dtypes, which torch 2.11's rows do not.
    results = getattr(getattr(prof, "profiler", None), "kineto_results", None)
    calls = {}
    for event in results.events() if results is not None else ():
        calls.setdefault((event.name(), str(event.shapes())[:200]), event)
    taken: set[str] = set()
    for row in ops:
        event = calls.get((row["name"], row.get("input_shapes", "[]")))
        if event is None or row["name"].endswith("_"):  # an in-place op has no fresh output
            continue
        target = _new_target(row["name"], event.shapes(), event.dtypes(), event.concrete_inputs())
        if target is not None:
            if target["target"] in taken:  # the same op at another shape is another target
                target["target"] += "_" + target["shape"]
            taken.add(target["target"])
            row["new_target"] = target


def _prepare_workload(scope: dict[str, Any], name: str = "prepare_profile") -> Callable[[], object]:
    prepare = scope.get(name)
    call = prepare() if callable(prepare) else None
    if not callable(call):
        msg = f"The workload must define {name}() returning a callable"
        raise TypeError(msg)
    return cast("Callable[[], object]", call)


def _warm(call: Callable[[], object], count: int = 3) -> None:
    for _ in range(count):
        call()
    torch.cuda.synchronize()


def _target_call(scope: dict[str, Any], script: str) -> Callable[[], object]:
    """Return one call of a target script's function on its target's first input set.

    The function is profile_fn if the script names one, else the function named like the file
    (a scaffolded candidate), else baseline_fn. A candidate imports run() from its baseline
    and not TARGET, so TARGET is also looked up in the module run() came from.
    """
    fn = scope.get("profile_fn") or scope.get(Path(script).stem) or scope.get("baseline_fn")
    home = sys.modules.get(getattr(scope.get("run"), "__module__", ""))
    make_inputs = getattr(scope.get("TARGET") or getattr(home, "TARGET", None), "make_inputs", None)
    if not callable(fn) or not callable(make_inputs):
        msg = (
            "A warm trace needs prepare_profile(), or a target script: profile_fn or a function "
            "named like the file, and TARGET or the baseline's run()"
        )
        raise TypeError(msg)
    inputs = make_inputs(1)[0]
    return lambda: fn(*inputs)


def _trace(script: str, top: int, *, warm: bool) -> dict[str, Any]:
    if warm:
        scope = runpy.run_path(script)
        call = (
            _prepare_workload(scope) if "prepare_profile" in scope else _target_call(scope, script)
        )
        _warm(call)
        return {**_collect_trace(call, top, steps=8), "script_exit_code": 0}

    exit_code = 0

    def call() -> None:
        nonlocal exit_code
        try:
            runpy.run_path(script, run_name="__main__")
        except SystemExit as error:
            exit_code = (
                int(error.code or 0) if isinstance(error.code, int) or error.code is None else 1
            )

    return {**_collect_trace(call, top), "script_exit_code": exit_code}


def _elapsed_ms(call: Callable[[], object]) -> float:
    start = time.perf_counter()
    call()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1000


def _compare(  # noqa: PLR0913, PLR0917 -- the two workloads, the check and the report sizes
    call: Callable[[], object],
    make_candidate: Callable[[], Callable[[], object]],
    check_output: Callable[[Any, Any], object],
    n: int,
    top: int,
    device: int,
) -> dict[str, Any]:
    """Check another way to run the workload against the first and time the two interleaved."""
    trial = {}
    try:
        expected = copy.deepcopy(call())
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        candidate = make_candidate()
        actual = candidate()
        torch.cuda.synchronize(device)
        trial["setup_s"] = round(time.perf_counter() - start, 4)
        check_output(actual, expected)
        del expected, actual
        trial["correct"] = True
        _warm(candidate)
        torch.cuda.reset_peak_memory_stats(device)
        baseline_ms, candidate_ms = [], []
        for index in range(n):
            pair = ((call, baseline_ms), (candidate, candidate_ms))
            for target, samples in pair if index % 2 == 0 else reversed(pair):
                samples.append(_elapsed_ms(target))
        return {
            **trial,
            "baseline_ms": baseline_ms,
            "candidate_ms": candidate_ms,
            "peak_allocated_mib_during_comparison": round(
                torch.cuda.max_memory_allocated(device) / 2**20, 2
            ),
            "profile": _collect_trace(candidate, top, steps=3, model=True),
        }
    except Exception as error:  # noqa: BLE001 -- Keep the baseline report if a candidate fails.
        return {**trial, "error": f"{type(error).__name__}: {error}"[:1500]}


def _analyze(script: str, top: int, n: int, *, try_compile: bool) -> dict[str, Any]:
    with torch.inference_mode():
        if not torch.cuda.is_available():
            msg = "Model analysis needs CUDA in the workload interpreter"
            raise RuntimeError(msg)
        start = time.perf_counter()
        scope = runpy.run_path(script)
        call = _prepare_workload(scope)
        torch.cuda.synchronize()
        setup_s = round(time.perf_counter() - start, 4)
        device = torch.cuda.current_device()
        properties = torch.cuda.get_device_properties(device)
        _warm(call)
        torch.cuda.reset_peak_memory_stats(device)
        timing = [_elapsed_ms(call) for _ in range(n)]
        peak = round(torch.cuda.max_memory_allocated(device) / 2**20, 2)
        start = time.perf_counter()
        trace = _collect_trace(call, top, steps=3, model=True)
        report = {
            "device": {
                "name": properties.name,
                "index": device,
                "memory_mib": properties.total_memory // 2**20,
                "capability": [properties.major, properties.minor],
                "sm": f"sm_{properties.major}{properties.minor}",
                "uuid": f"GPU-{properties.uuid}",
            },
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "setup_s": setup_s,
            "samples_ms": timing,
            "peak_allocated_mib": peak,
            "profile": trace,
            "profile_s": round(time.perf_counter() - start, 4),
            "roofline_assumptions": scope.get("ROOFLINE", {}),
        }
        check_output = scope.get("assert_output", torch.testing.assert_close)
        if callable(scope.get("prepare_candidate")):
            report["candidate"] = _compare(
                call,
                lambda: _prepare_workload(scope, "prepare_candidate"),
                check_output,
                n,
                top,
                device,
            )
        if try_compile:
            report["compile"] = _compare(
                call, lambda: torch.compile(call), check_output, n, top, device
            )
        return report


def _float_gemm(dtype: torch.dtype, n: int = _GEMM_N) -> Gemm:
    a, b = (torch.randn(n, n, device="cuda").to(dtype) for _ in range(2))
    exact = dtype in (torch.float32, torch.float64)
    return torch.matmul, (a, b), None if exact else a.float() @ b.float()


def _tf32() -> Gemm:
    a, b = (torch.randn(_GEMM_N, _GEMM_N, device="cuda") for _ in range(2))
    return torch.matmul, (a, b), a @ b


def _int8() -> Gemm:
    a, b = (
        torch.randint(-128, 128, (_GEMM_N, _GEMM_N), dtype=torch.int8, device="cuda")
        for _ in range(2)
    )

    def call(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        # Column-major B: cuBLASLt's int8 kernels for row-major B run at a fraction of the rate.
        return torch._int_mm(a, b.t())  # noqa: SLF001 -- torch's int8 GEMM

    return call, (a, b), a.float() @ b.float().t()


def _fp8() -> Gemm:
    a, b = (torch.randn(_GEMM_N, _GEMM_N, device="cuda").to(torch.float8_e4m3fn) for _ in range(2))
    one = torch.ones((), device="cuda")

    def call(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        # F.scaled_mm exists only in recent torch; _scaled_mm runs on every fp8-capable release.
        return torch._scaled_mm(a, b.t(), scale_a=one, scale_b=one, out_dtype=torch.bfloat16)  # noqa: SLF001

    return call, (a, b), a.float() @ b.float().t()


def _swizzled(scale: torch.Tensor) -> torch.Tensor:
    """Lay scales out as cuBLAS's block scaling wants them: 128x4 tiles, each stored as 32x16.

    https://docs.nvidia.com/cuda/cublas/index.html#d-block-scaling-factors-layout; rows divide
    by 128 and columns by 4 at the calibration shape, so there is no padding.
    """
    rows, cols = scale.shape
    tiles = scale.view(torch.uint8).view(rows // 128, 128, cols // 4, 4).permute(0, 2, 1, 3)
    return tiles.reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1).view(scale.dtype)


def _block_operand(element: str, block: int) -> tuple[torch.Tensor, ...]:
    """Draw one operand's codes, its swizzled block scales and the fp32 values they encode."""
    n = _GEMM_N
    if element == "fp4":
        codes = torch.randint(0, 256, (n, n // 2), dtype=torch.uint8, device="cuda")
        grid = torch.tensor([*_FP4_VALUES, *(-v for v in _FP4_VALUES)], device="cuda")
        # Two e2m1 codes per byte, the first element in the low nibble.
        pairs = (grid[(codes & 15).long()], grid[(codes >> 4).long()])
        data, values = codes.view(torch.float4_e2m1fn_x2), torch.stack(pairs, -1).reshape(n, n)
    else:
        data = torch.randn(n, n, device="cuda").to(torch.float8_e4m3fn)
        values = data.float()
    if block == _NVFP4_BLOCK:
        scale = (torch.rand(n, n // block, device="cuda") + 0.5).to(torch.float8_e4m3fn)
        factor = scale.float()
    else:
        biased = torch.randint(125, 130, (n, n // block), dtype=torch.uint8, device="cuda")
        scale, factor = biased.view(torch.float8_e8m0fnu), torch.exp2(biased.float() - 127)
    return data, _swizzled(scale), values * factor.repeat_interleave(block, dim=1)


def _block_scaled(element: str, block: int) -> Gemm:
    """Build an MX or NV block-scaled GEMM through F.scaled_mm and its dequantized product."""
    functional = torch.nn.functional
    (a, scale_a, a_values), (b, scale_b, b_values) = (_block_operand(element, block) for _ in "ab")
    recipe = getattr(functional.ScalingType, f"BlockWise1x{block}")
    swizzle = functional.SwizzleType.SWIZZLE_32_4_4

    def call(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return functional.scaled_mm(
            a,
            b.t(),
            scale_a,
            recipe,
            scale_b,
            recipe,
            swizzle,
            swizzle,
            output_dtype=torch.bfloat16,
        )

    return call, (a, b), a_values @ b_values.t()


_GEMMS: dict[str, Callable[[], Gemm]] = {
    "fp64": lambda: _float_gemm(torch.float64, _FP64_N),
    "fp32": lambda: _float_gemm(torch.float32),
    "tf32": _tf32,
    "fp16": lambda: _float_gemm(torch.float16),
    "bf16": lambda: _float_gemm(torch.bfloat16),
    "int8": _int8,
    "fp8": _fp8,
    "mxfp8": lambda: _block_scaled("fp8", 32),
    "nvfp4": lambda: _block_scaled("fp4", _NVFP4_BLOCK),
    "mxfp4": lambda: _block_scaled("fp4", 32),
}
_NO_GEMM = {
    "fp6": "torch has no fp6 dtype",
    "mxfp6": "torch has no fp6 dtype",
    "int4": "torch has no int4 x int4 GEMM",
}


def _gemm(time_kernel: Callable[..., float], name: str) -> dict[str, Any]:
    """Time one square GEMM and compare its last timed output with the fp32 reference."""
    n = _FP64_N if name == "fp64" else _GEMM_N
    try:
        call, args, reference = _GEMMS[name]()
        torch.set_float32_matmul_precision("high" if name == "tf32" else "highest")
        outputs: list[torch.Tensor] = []
        ms = time_kernel(call, [args], iters=_CALIBRATION_ITERS, outputs=outputs)
    except Exception as error:  # noqa: BLE001 -- an op this torch or GPU lacks is a result, not a crash
        return {"unsupported": " ".join(f"{type(error).__name__}: {error}".split())[:400]}
    finally:
        torch.set_float32_matmul_precision("highest")
    result: dict[str, Any] = {"ms": round(ms, 5), "tflops": round(2 * n**3 / ms / 1e9, 1)}
    if n != _GEMM_N:
        result["shape"] = [n] * 3
    if reference is not None:
        err = float((outputs[-1].float() - reference).norm() / reference.norm())
        result["rel_err"] = float(f"{err:.2g}")
        if err > _REL_TOL:
            del result["tflops"]
            result["error"] = f"rel_err against the fp32 reference above {_REL_TOL}; not trusted"
    return result


def _stream(
    timer: dict[str, Any], kernel: str, fn: Callable[..., torch.Tensor], reads: int, writes: int
) -> dict[str, Any]:
    """Time one streaming kernel on K sets of its bf16 inputs, K > 2 x L2 / bytes per call."""
    per_call = (reads + writes) * 2 * math.prod(_STREAM_SHAPE)
    k = timer["rotation_k"](per_call)
    inputs = [
        tuple(
            torch.randn(*_STREAM_SHAPE, device="cuda", dtype=torch.bfloat16) for _ in range(reads)
        )
        for _ in range(k)
    ]
    # The fastest of three: another process on the GPU can only slow a call down.
    ms = min(timer["time_kernel"](fn, inputs, iters=_CALIBRATION_ITERS) for _ in range(3))
    return {
        "kernel": kernel,
        "bytes": per_call,
        "rotation_k": k,
        "ms": round(ms, 5),
        "gbs": round(per_call / ms / 1e6, 1),
    }


# Access type: the kernel's name, the kernel, and how many bf16 tensors it reads and writes.
_STREAMS: dict[str, tuple[str, Callable[..., torch.Tensor], int, int]] = {
    "read": ("torch.sum", torch.sum, 1, 0),
    "write": (
        "torch.full",
        lambda: torch.full(_STREAM_SHAPE, 1.0, device="cuda", dtype=torch.bfloat16),
        0,
        1,
    ),
    "copy": ("bitwise_not of the int16 view", lambda x: x.view(torch.int16).bitwise_not(), 1, 1),
}


def _calibrate(contract: str) -> dict[str, Any]:
    """Measure what this card reaches under the contract's timer.

    Bandwidth: a read-only, a write-only and a copy kernel on the SMs, each rotated like a
    target's call over K sets larger than twice the L2 (the write's K + 1 output blocks rotate).
    The copy engine (torch.clone) is not timed: a kernel under test runs on the SMs, and at this
    size the two copies agree within 1% on a 4090 and a GB10. Throughput: one square GEMM per
    type torch can run here, FP32 with TF32 off, block-scaled formats through F.scaled_mm; every
    type with a lower precision than fp32 is checked against the fp32 product of its exact
    input values.
    """
    timer = runpy.run_path(contract)
    time_kernel = timer["time_kernel"]
    properties = torch.cuda.get_device_properties(torch.cuda.current_device())
    torch.manual_seed(0)
    bandwidth = {access: _stream(timer, *row) for access, row in _STREAMS.items()}
    gemm: dict[str, object] = {"shape": [_GEMM_N] * 3, "iters": _CALIBRATION_ITERS}
    report = {
        "gpu": properties.name,
        "uuid": f"GPU-{properties.uuid}",
        "capability": [properties.major, properties.minor],
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        **{f"{name}_gbs": row["gbs"] for name, row in bandwidth.items()},
        "bandwidth": {"shape": list(_STREAM_SHAPE), "dtype": "bf16", **bandwidth},
        "gemm": gemm,
    }
    for name in _GEMMS:
        gemm[name] = result = _gemm(time_kernel, name)
        torch.cuda.empty_cache()
        report[f"{name}_tflops"] = result.get("tflops")
    gemm.update({name: {"unsupported": reason} for name, reason in _NO_GEMM.items()})
    return report


if __name__ == "__main__":
    mode, script, top, samples, compile_flag, *workload_args = sys.argv[1:]
    script = str(Path(script).resolve())
    sys.path.insert(0, str(Path(script).parent))
    sys.argv = [script, *workload_args]
    if mode == "analyze":
        result = _analyze(script, int(top), int(samples), try_compile=compile_flag == "1")
    elif mode == "calibrate":
        result = _calibrate(script)
    else:
        result = _trace(script, int(top), warm=mode == "warm")
    print("HOTKERNEL_JSON " + json.dumps(result))  # noqa: T201 -- the server reads this line
