"""Torch profiling, model trials and peak calibration in the workload's own Python environment."""

from __future__ import annotations

import copy
import json
import math
import runpy
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import torch
from torch.profiler import ProfilerActivity, profile

if TYPE_CHECKING:
    from collections.abc import Callable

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
_COPY_SHAPE = (4096, 8192)
_GEMM_N = 8192
_CALIBRATION_ITERS = 50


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
    result = {
        "kernels": kernels[:top],
        "total_kernel_time_us": round(total, 1),
        "n_kernels": len(kernels),
        "ops": ops[:top],
        "profiled_calls": steps,
        "cuda_events": sum(row["calls"] for row in kernels),
        "tensor_copy_calls": sum(row["calls"] for row in ops if row["name"] == "aten::copy_"),
        "ops_note": "inclusive GPU time per aten op (nested ops overlap; use kernels for shares)",
        "torch": torch.__version__,
    }
    if model:
        cpu.sort(key=lambda row: -row["self_cpu_time_us"])
        stages.sort(key=lambda row: -row["device_time_us"])
        result.update(
            cpu_ops=cpu[:top],
            stages=stages[:top],
            aten_ops=sorted(aten_ops),
            stages_note="User annotations include child operations and may overlap.",
            estimated_flops_per_call=int(flops / (steps or 1)),
        )
    return result


def _prepare_workload(scope: dict[str, Any]) -> Callable[[], object]:
    prepare = scope.get("prepare_profile")
    call = prepare() if callable(prepare) else None
    if not callable(call):
        msg = "The workload must define prepare_profile() returning a callable"
        raise TypeError(msg)
    return cast("Callable[[], object]", call)


def _warm(call: Callable[[], object], count: int = 3) -> None:
    for _ in range(count):
        call()
    torch.cuda.synchronize()


def _trace(script: str, top: int, *, warm: bool) -> dict[str, Any]:
    if warm:
        scope = runpy.run_path(script)
        if "prepare_profile" in scope:
            call = _prepare_workload(scope)
        else:
            fn = scope.get("profile_fn") or scope.get("baseline_fn") or scope.get(Path(script).stem)
            make_inputs = getattr(scope.get("TARGET"), "make_inputs", None)
            if not callable(fn) or not callable(make_inputs):
                msg = "A warm trace needs TARGET and a target function or prepare_profile()"
                raise ValueError(msg)
            inputs = make_inputs(1)[0]

            def call() -> object:
                return fn(*inputs)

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


def _try_compile(
    call: Callable[[], object],
    check_output: Callable[[Any, Any], object],
    n: int,
    top: int,
    device: int,
) -> dict[str, Any]:
    trial = {}
    try:
        expected = copy.deepcopy(call())
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        compiled = torch.compile(call)
        actual = compiled()
        torch.cuda.synchronize(device)
        trial["setup_s"] = round(time.perf_counter() - start, 4)
        check_output(actual, expected)
        del expected, actual
        trial["correct"] = True
        _warm(compiled)
        torch.cuda.reset_peak_memory_stats(device)
        eager_ms, compiled_ms = [], []
        for index in range(n):
            pair = ((call, eager_ms), (compiled, compiled_ms))
            for target, samples in pair if index % 2 == 0 else reversed(pair):
                samples.append(_elapsed_ms(target))
        return {
            **trial,
            "eager_ms": eager_ms,
            "compiled_ms": compiled_ms,
            "peak_allocated_mib_during_comparison": round(
                torch.cuda.max_memory_allocated(device) / 2**20, 2
            ),
            "profile": _collect_trace(compiled, top, steps=3, model=True),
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
        if try_compile:
            check_output = scope.get("assert_output", torch.testing.assert_close)
            report["compile"] = _try_compile(call, check_output, n, top, device)
        return report


def _gemm(
    time_kernel: Callable[..., float],
    fn: Callable[..., torch.Tensor],
    a: torch.Tensor,
    b: torch.Tensor,
) -> dict[str, Any]:
    ms = time_kernel(fn, [(a, b)], iters=_CALIBRATION_ITERS)
    flops = 2 * a.shape[0] * a.shape[1] * b.shape[1]
    return {"ms": round(ms, 5), "tflops": round(flops / ms / 1e9, 1)}


def _scaled_mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    one = torch.ones((), device=a.device)
    # F.scaled_mm exists only in recent torch; _scaled_mm runs on every fp8-capable release.
    return torch._scaled_mm(a, b.t(), scale_a=one, scale_b=one, out_dtype=torch.bfloat16)  # noqa: SLF001


def _calibrate(contract: str) -> dict[str, Any]:
    """Measure what this card reaches under the contract's timer.

    Bandwidth: a device memcpy rotated over buffers larger than twice the L2, as
    examples/copy_calibration.py does. Throughput: one square GEMM per dtype, FP32 with TF32 off.
    """
    timer = runpy.run_path(contract)
    time_kernel = timer["time_kernel"]
    properties = torch.cuda.get_device_properties(torch.cuda.current_device())
    copy_bytes = 2 * math.prod(_COPY_SHAPE) * 2
    k = timer["rotation_k"](copy_bytes)
    torch.manual_seed(0)
    xs = [(torch.randn(*_COPY_SHAPE, device="cuda", dtype=torch.bfloat16),) for _ in range(k)]
    copy_ms = time_kernel(torch.clone, xs, iters=_CALIBRATION_ITERS)
    del xs
    gemm: dict[str, object] = {"shape": [_GEMM_N] * 3, "iters": _CALIBRATION_ITERS}
    report = {
        "gpu": properties.name,
        "uuid": f"GPU-{properties.uuid}",
        "capability": [properties.major, properties.minor],
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "mem_gbs": round(copy_bytes / copy_ms / 1e6, 1),
        "copy": {
            "kernel": "torch.clone (device memcpy)",
            "shape": list(_COPY_SHAPE),
            "dtype": "bf16",
            "bytes": copy_bytes,
            "rotation_k": k,
            "ms": round(copy_ms, 5),
        },
        "gemm": gemm,
    }
    torch.set_float32_matmul_precision("highest")
    gemms = {
        "bf16": (torch.matmul, torch.bfloat16),
        "fp16": (torch.matmul, torch.float16),
        "fp32": (torch.matmul, torch.float32),
        "fp8": (_scaled_mm, torch.float8_e4m3fn),
    }
    for name, (fn, dtype) in gemms.items():
        result = {"error": "no FP8 tensor cores below sm_89"}
        if name != "fp8" or (properties.major, properties.minor) >= (8, 9):
            try:
                a, b = (torch.randn(_GEMM_N, _GEMM_N, device="cuda").to(dtype) for _ in range(2))
                result = _gemm(time_kernel, fn, a, b)
            except RuntimeError as error:
                result = {"error": f"{type(error).__name__}: {error}"[:500]}
            a = b = None
            torch.cuda.empty_cache()
        gemm[name] = result
        report[f"{name}_tflops"] = result.get("tflops")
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
