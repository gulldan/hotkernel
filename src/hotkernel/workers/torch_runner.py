"""Torch profiling, model trials and peak calibration in the workload's own Python environment."""

from __future__ import annotations

import copy
import json
import math
import re
import runpy
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import torch
from torch.profiler import ProfilerActivity, profile

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from hotkernel.workers.precision_search import _Task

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
_DOWNLOAD = re.compile(r"(?:download|post[ _-]?process(?:ing)?)(?:$|[:/ ._-])", re.IGNORECASE)
_MEMORY_EVENT = re.compile(r"\[?(?:CUDA )?(memcpy|memset)\b", re.IGNORECASE)
_TRANSFER = re.compile(r"\[?(?:CUDA )?memcpy (DtoH|HtoD|DtoD)\b", re.IGNORECASE)
_DIRECTIONS = {"dtoh": "DtoH", "htod": "HtoD", "dtod": "DtoD"}
_COPY_KERNEL = re.compile(r"\b(?:direct|b?float(?:8|16))_copy_kernel_cuda\b")
_CALLS = "hotkernel::profiled_calls"
_SYNC = re.compile(r"(?:cuda(?:Device|Stream|Event)|cu(?:Ctx|Stream|Event))Synchronize(?:_ptsz)?")
_MATERIALIZE = {"aten::copy_", "aten::_to_copy", "aten::clone"}
_VIEWS = {
    "aten::view",
    "aten::_unsafe_view",
    "aten::_reshape_alias",
    "aten::as_strided",
    "aten::permute",
    "aten::transpose",
    "aten::t",
    "aten::expand",
    "aten::slice",
    "aten::select",
    "aten::squeeze",
    "aten::unsqueeze",
}
_Costs = dict[str, dict[str, float]]


def _linked_kernels(event: Any) -> Iterator[Any]:  # noqa: ANN401 -- profiler event
    """Walk a CPU operation's CUDA launches, leaving nested scalar reads separate."""
    stack = [event]
    while stack:
        current = stack.pop()
        if current is not event and current.key == "aten::item":
            continue
        for kernel in getattr(current, "kernels", ()):
            if kernel.device >= 0 and 0 < kernel.duration < math.inf:
                yield kernel
        stack.extend(reversed(current.cpu_children))


def _copy_direction(name: str) -> str | None:
    match = _TRANSFER.match(name)
    return _DIRECTIONS[match[1].lower()] if match else None


def _record_device_event(totals: _Costs, name: str, calls: int, us: float) -> None:
    if memory := _MEMORY_EVENT.match(name):
        keys = ["memsets" if memory[1].lower() == "memset" else _copy_direction(name) or "other"]
    else:
        keys = ["kernels"]
        if kernel := _COPY_KERNEL.search(name):
            keys.append(kernel[0])
    for key in keys:
        row = totals.setdefault(key, {"calls": 0, "device_time_us": 0.0})
        row["calls"] += calls
        row["device_time_us"] += us


def _movement_group(name: str) -> str | None:
    if name in _MATERIALIZE:
        return "materializations"
    if name in _VIEWS:
        return "views"
    if _SYNC.fullmatch(name):
        return "synchronizations"
    return None


def _record_operation(groups: dict[str, _Costs], event: Any) -> None:  # noqa: ANN401 -- profiler event
    """Count the outer operation once, including a nested copy_ or as_strided."""
    key = event.key.partition(".")[0]
    group = _movement_group(key)
    if group is None:
        return
    parent = event.cpu_parent
    while parent is not None:
        if not parent.is_user_annotation:
            owner = _movement_group(parent.key.partition(".")[0])
            if owner == group or (group == "views" and owner == "materializations"):
                return
        parent = parent.cpu_parent
    cpu, device = event.cpu_time_total, event.device_time_total
    if not (0 <= cpu < math.inf and 0 <= device < math.inf) or (group == "views" and device):
        return
    row = groups[group].setdefault(key, {"calls_per_call": 0, "cpu_us_per_call": 0.0})
    row["calls_per_call"] += 1
    row["cpu_us_per_call"] += cpu
    if group == "materializations":
        row["device_us_per_call"] = row.get("device_us_per_call", 0.0) + device


def _device_group(name: str) -> str:
    if name in {"kernels", "memsets"}:
        return "device"
    if name in _DIRECTIONS.values() or name == "other":
        return "transfers"
    return "copy_kernels"


def _host_activity(prof: profile, groups: dict[str, _Costs]) -> int:
    """Count only calls inside the model, excluding profiler and worker synchronization."""
    events = prof.events()
    span = next(
        (e.time_range for e in events if e.key == _CALLS and str(e.device_type).endswith("CPU")),
        None,
    )
    if span is None:
        return 0
    groups.update(synchronizations={}, materializations={}, views={})
    calls = 0
    for event in events:
        if event.is_user_annotation or not str(event.device_type).endswith("CPU"):
            continue
        if span.start <= event.time_range.start and event.time_range.end <= span.end:
            calls += int(event.key in {"cudaMemcpy", "cudaMemcpyAsync", "cudaMemcpyAsync_ptsz"})
            _record_operation(groups, event)
    return calls


def _movement(prof: profile, activity: _Costs, steps: int) -> dict[str, Any]:
    groups: dict[str, _Costs] = {"device": {}, "transfers": {}, "copy_kernels": {}}
    for name, row in activity.items():
        groups[_device_group(name)][name] = {
            "calls_per_call": row["calls"],
            "device_us_per_call": row["device_time_us"],
        }
    calls = _host_activity(prof, groups)
    observed = sum(row["calls_per_call"] for row in groups["transfers"].values())
    for rows in groups.values():
        for costs in rows.values():
            for metric in costs:
                costs[metric] /= steps
    result: dict[str, Any] = {
        **groups,
        "note": (
            "Per model call. CPU times include child work and sync API overhead. "
            "Kernels include copy kernels. Copy operators can include transfers. Groups overlap. "
            "_to_copy can change device, layout or dtype. Views have no linked CUDA time."
        ),
    }
    if calls > observed:
        result["warning"] = (
            f"CUDA copy calls ({calls}) exceed recorded GPU copy events ({observed:g}). "
            "Verify transfer counts with Nsight Systems."
        )
    return result


def _append_operation(names: list[str], key: str) -> None:
    if len(names) >= _OP_LIMIT or not key.startswith("aten::"):
        return
    name = key.removeprefix("aten::").partition(".")[0][:48]
    if name and name not in names:
        names.append(name)


def _outer_calls(stage: Any) -> Iterator[Any]:  # noqa: ANN401 -- profiler event
    """Keep outer ATen calls in execution order, excluding their implementation details."""
    children = list(reversed(stage.cpu_children))
    while children:
        event = children.pop()
        if event.is_user_annotation:
            if not _ROUNDTRIP.match(event.key) and not _DOWNLOAD.match(event.key):
                children.extend(reversed(event.cpu_children))
        else:
            yield event


def _stage_operations(stage: Any, row: dict[str, Any]) -> None:  # noqa: ANN401 -- profiler event
    gpu = row["device_time_us"] > 0
    field = "gpu_operations" if gpu else "operations"
    names = row.get(field, [])
    for event in _outer_calls(stage):
        if len(names) >= _OP_LIMIT:
            break
        if gpu and not any(not _MEMORY_EVENT.match(k.name) for k in _linked_kernels(event)):
            continue
        _append_operation(names, event.key)
    if names:
        row[field] = names


def _roundtrip(stage: Any) -> dict[str, Any] | None:  # noqa: ANN401 -- profiler event
    """Pair transfers inside one annotation on one device. Tensor identity is unknown."""
    pending: dict[int, tuple[float, list[str]]] = {}
    pairs = 0
    dtoh = htod = 0.0
    operations: list[str] = []
    for event in _outer_calls(stage):
        key = getattr(event, "key", "")
        if key == "aten::item":
            continue
        if len(pending) == 1 and getattr(event, "device_time_total", None) == 0:
            _, names = next(iter(pending.values()))
            _append_operation(names, key)
        for kernel in _linked_kernels(event):
            direction = _copy_direction(kernel.name)
            if direction == "DtoH":
                pending[kernel.device] = kernel.duration, []
            elif direction == "HtoD" and kernel.device in pending:
                down, names = pending.pop(kernel.device)
                pairs += 1
                dtoh += down
                htod += kernel.duration
                for name in names:
                    _append_operation(operations, "aten::" + name)
    if not pairs:
        return None
    row = {"pairs": pairs, "dtoh_us": dtoh, "htod_us": htod}
    if operations:
        row["operations"] = operations
    return row


def _downloads(stage: Any) -> dict[str, Any] | None:  # noqa: ANN401 -- profiler event
    """Separate output downloads from individual scalar reads and bidirectional regions."""
    calls = 0
    total = 0.0
    for event in _outer_calls(stage):
        if event.key == "aten::item":
            continue
        for kernel in _linked_kernels(event):
            direction = _copy_direction(kernel.name)
            if direction == "HtoD":
                return None
            if direction == "DtoH":
                total += kernel.duration
                calls += 1
    return {"copies": calls, "dtoh_us": total} if calls else None


def _annotation_name(event: Any) -> str | None:  # noqa: ANN401 -- profiler event
    parent = getattr(event, "cpu_parent", None)
    while parent is not None:
        if parent.is_user_annotation and parent.key != _CALLS:
            return str(parent.key)
        parent = parent.cpu_parent
    return None


def _record_stage(
    groups: dict[str | None, dict[str, Any]],
    name: str | None,
    host_us: float,
    sample: dict[str, Any],
) -> None:
    row = groups.setdefault(name, {"name": name, "cpu_time_us": 0.0})
    row["cpu_time_us"] += host_us
    for key, value in sample.items():
        if key == "operations":
            row.setdefault(key, value)
        else:
            row[key] = row.get(key, 0) + value


def _pipeline_stages(
    prof: profile, stages: list[dict[str, Any]], top: int
) -> dict[str, list[dict[str, Any]]]:
    """Collect linked CPU, CUDA and transfer evidence before truncating each ranking."""
    limit = min(top, _STAGE_LIMIT)
    host = [dict(s) for s in sorted(stages, key=lambda row: -row["cpu_time_us"])[:limit]]
    annotated = {s["name"]: s for s in host}
    groups: dict[str, dict[str | None, dict[str, Any]]] = {
        "roundtrips": {},
        "downloads": {},
        "scalar_reads": {},
    }
    for event in prof.events():
        if str(event.device_type).endswith("CUDA"):
            continue
        if event.key == "aten::item" and not event.is_user_annotation:
            us = sum(
                k.duration for k in _linked_kernels(event) if _copy_direction(k.name) == "DtoH"
            )
            if us > 0:
                _record_stage(
                    groups["scalar_reads"],
                    _annotation_name(event),
                    event.cpu_time_total,
                    {"reads": 1, "dtoh_us": us},
                )
        if not event.is_user_annotation:
            continue
        if event.key in annotated:
            _stage_operations(event, annotated[event.key])
        if _ROUNDTRIP.match(event.key) and (pair := _roundtrip(event)) is not None:
            _record_stage(groups["roundtrips"], event.key, event.cpu_time_total, pair)
        elif _DOWNLOAD.match(event.key) and (copies := _downloads(event)) is not None:
            _record_stage(groups["downloads"], event.key, event.cpu_time_total, copies)
    return {
        "cpu_stages": host,
        **{
            key: sorted(rows.values(), key=lambda row: -row["cpu_time_us"])[:limit]
            for key, rows in groups.items()
        },
    }


def _collect_trace(  # noqa: C901, PLR0912 -- one pass that sorts every profiler row
    call: Callable[[], object], top: int, steps: int | None = None, *, model: bool = False
) -> dict[str, Any]:
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=True,
        with_flops=model,
    ) as prof:
        with torch.profiler.record_function(_CALLS) if model else nullcontext():
            for _ in range(steps or 1):
                call()
        torch.cuda.synchronize()
    kernels, ops, cpu, stages = [], [], [], []
    device_totals: _Costs = {}
    aten_ops = set()
    flops = 0
    for event in prof.key_averages(group_by_input_shape=steps is not None):
        if model and event.key == _CALLS:
            continue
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
            if 0 < us < math.inf and not is_annotation:
                kernels.append(row)
                if model:
                    _record_device_event(device_totals, event.key, int(event.count), us)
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
        result.update(
            cpu_ops=cpu[:top],
            stages=stages[:top],
            host_copies={k: v for k, v in device_totals.items() if k in {"HtoD", "DtoH"}},
            movement=_movement(prof, device_totals, steps or 1),
            **_pipeline_stages(prof, stages, top),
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


def _require_output_match(result: object) -> None:
    """Support assertion-style checks and explicit booleans without coercing tensors."""
    if result is False:
        msg = "assert_output returned False. The candidate failed the output check."
        raise AssertionError(msg)
    if result is not None and result is not True:
        msg = "assert_output must raise on mismatch and return None, or return a Python bool."
        raise TypeError(msg)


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
        _require_output_match(check_output(actual, expected))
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


def _device_metadata(device: int) -> dict[str, Any]:
    properties = torch.cuda.get_device_properties(device)
    return {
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
    }


def _workload_metadata(task: _Task) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    label = getattr(task, "label", None)
    if isinstance(label, str) and label.strip():
        metadata["workload"] = label.strip()[:80]
    if getattr(task, "serial_baseline", False) is True:
        metadata["serial_baseline"] = True
    reference = getattr(task, "reference_label", None)
    if reference is not None:
        if not isinstance(reference, str) or not reference.strip():
            msg = "reference_label must be a nonempty string"
            raise ValueError(msg)
        metadata["reference_label"] = reference.strip()[:80]
    tokens = getattr(task, "generated_tokens_per_sample", None)
    if tokens is not None:
        if type(tokens) is not int or tokens < 1:
            msg = "generated_tokens_per_sample must be a positive integer"
            raise ValueError(msg)
        if any(len(batch) != 1 for split in (task.development, task.heldout) for batch in split):
            msg = "Generation timing requires one prompt per batch"
            raise ValueError(msg)
        metadata["generated_tokens_per_sample"] = tokens
    return metadata


def _search_settings(
    task: _Task, settings: dict[str, Any], metadata: dict[str, Any]
) -> dict[str, Any]:
    settings = settings.copy()
    exact = getattr(task, "require_exact_agreement", False)
    if not isinstance(exact, bool):
        msg = "require_exact_agreement must be a boolean"
        raise TypeError(msg)
    if exact:
        metadata["min_agreement"] = settings["min_agreement"] = 1.0
    if settings["precisions"] is not None:
        return settings
    # The user's interpreter need not have HotKernel installed.
    arch = runpy.run_path(str(Path(__file__).resolve().parents[1] / "device" / "arch.py"))
    variants = getattr(task, "default_variants", None)
    if variants is not None:
        if not arch["valid_model_variants"](variants):
            msg = f"Choose distinct default_variants from {', '.join(arch['MODEL_PRECISIONS'])}"
            raise ValueError(msg)
        metadata["precision_source"] = "adapter"
        settings["precisions"] = list(variants)
    else:
        plan = arch["precision_plan"](
            metadata["device"]["sm"],
            compensated=getattr(task, "compensated_fp16", False) is True,
        )
        settings["precisions"] = plan["suggested"]
    return settings


def _optimize(script: str, top: int, settings: dict[str, Any]) -> dict[str, Any]:
    with torch.inference_mode():
        scope = runpy.run_path(script)
        prepare = scope.get("prepare_optimization")
        if not callable(prepare):
            msg = "Define prepare_optimization() with splits, prepare() and score()"
            raise TypeError(msg)
        task = prepare()
        device = torch.cuda.current_device()
        metadata = {**_device_metadata(device), **_workload_metadata(task)}
        settings = _search_settings(task, settings, metadata)
        search = runpy.run_path(str(Path(__file__).with_name("precision_search.py")))

        # A single multi-token replay already contains thousands of events. Stacking
        # several of them can overflow the trace buffers and hide device copies.
        steps = 1 if metadata.get("generated_tokens_per_sample", 1) > 1 else 3

        def trace(call: Callable[[], object]) -> dict[str, Any]:
            sample = _collect_trace(call, top, steps=steps, model=True)
            if warning := sample["movement"].get("warning"):
                sample = _collect_trace(call, top, steps=steps, model=True)
                sample["movement"]["previous_warning"] = warning
            return sample

        report = search["run_search"](
            task,
            **settings,
            synchronize=torch.cuda.synchronize,
            profile=trace,
            trace_finalist=trace,
        )
        return {**metadata, **report}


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
        _warm(call)
        torch.cuda.reset_peak_memory_stats(device)
        timing = [_elapsed_ms(call) for _ in range(n)]
        peak = round(torch.cuda.max_memory_allocated(device) / 2**20, 2)
        start = time.perf_counter()
        trace = _collect_trace(call, top, steps=3, model=True)
        report = {
            **_device_metadata(device),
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
    settings = {}
    if mode == "optimize":
        settings = json.loads(workload_args.pop(0))
    sys.path.insert(0, str(Path(script).parent))
    sys.argv = [script, *workload_args]
    if mode == "analyze":
        result = _analyze(script, int(top), int(samples), try_compile=compile_flag == "1")
    elif mode == "optimize":
        result = _optimize(script, int(top), settings)
    elif mode == "calibrate":
        result = _calibrate(script)
    else:
        result = _trace(script, int(top), warm=mode == "warm")
    print("HOTKERNEL_JSON " + json.dumps(result))  # noqa: T201 -- the server reads this line
