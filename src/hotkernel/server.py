"""hotkernel MCP server.

Tools (all return JSON-serialisable dicts; errors come back as {"error": ...} so the agent
can read them instead of crashing):

  gpu_info      what card is in this machine, driver, memory, power limit, SM count, derived peaks
  roofline      ridge point for this card; optionally where a kernel sits given flops/bytes
  calibrate     measure copy bandwidth and GEMM TFLOPS on this card and cache them for roofline
  bench         run a script n times, collect the JSON timing line it prints, return mean/std/min
  torch_trace   run a script under torch.profiler, return the top CUDA kernels by GPU time
  analyze_model measure a prepared model, profile hotspots, and optionally try torch.compile
  profile_tensorrt measure an engine with trtexec or read its timing and layer exports
  profile       run a command under Nsight Systems or Nsight Compute, return a parsed report
  memory_transfers read CUDA copy volumes and times from a saved Nsight Systems SQLite export
  top_kernels   read a saved profile report and return the n heaviest kernels
  disasm        PTX/SASS for a cubin/ptx file or a Triton-cache kernel via cuobjdump/nvdisasm
  verify        baseline vs candidate, interleaved, n runs each: speedup + verdict
                (faster / slower / inconclusive / incorrect / invalid)
  compare_hub   benchmark pinned Hugging Face kernels and compare their warmed CUDA traces
  record        write a verify result to results/<target>/ and append the LEADERBOARD row
  new_target    scaffold baseline + blank candidate + vendored contract from the user's function

Design rules:
  * hotkernel's own environment stays light (no torch). Anything that needs the user's
    PyTorch/Triton runs in the user's interpreter (HOTKERNEL_PYTHON or `python` on PATH).
  * every timing result carries n, mean, std, min and the exact command, so the agent can
    write an honest LEADERBOARD row ("measured, not claimed").
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from hotkernel import __version__
from hotkernel.device import calibration, info, specs
from hotkernel.device.calibration import calibrate
from hotkernel.device.info import gpu_info
from hotkernel.measurement import timing, verdict
from hotkernel.measurement.leaderboard import record
from hotkernel.measurement.timing import bench, verify
from hotkernel.profiling import torch_profiler
from hotkernel.profiling.disasm import disasm
from hotkernel.profiling.nsight import profile
from hotkernel.profiling.reports import top_kernels
from hotkernel.profiling.torch_profiler import torch_trace
from hotkernel.profiling.transfers import memory_transfers
from hotkernel.roofline import floors
from hotkernel.roofline.tool import roofline
from hotkernel.runtime import interpreter, process, toolchain
from hotkernel.targets import scaffold
from hotkernel.targets.scaffold import new_target

from .hub import HUB_KERNELS, candidate_script, compare_traces
from .trt_profile import summarize

if TYPE_CHECKING:
    from collections.abc import Callable

    from mcp.server.mcpserver import MCPServer

_INSTRUCTIONS = (
    "GPU kernel profiling tools for the card in this machine. Start with gpu_info, then "
    "bench(baseline, n>=5) for the number to beat, then torch_trace to find the dominant "
    "kernel, roofline to classify it (run calibrate once per card for measured peaks), "
    "disasm('triton-cache', kernel=...) to read its SASS. "
    "bench and torch_trace run the script with HOTKERNEL_PYTHON (your torch/Triton "
    "interpreter). profile needs nsys/ncu on PATH; without them use torch_trace. Every "
    "timing carries n/mean/std; report speedups only against the measured baseline. "
    "For a full PyTorch workload with prepare_profile(), start with analyze_model. "
    "For a TensorRT engine, use profile_tensorrt for latency and layer timings. "
    "For supported operations, compare_hub tries ready Hugging Face kernels first."
)


@functools.cache
def _mcp_server() -> MCPServer:
    from mcp.server.mcpserver import MCPServer  # noqa: PLC0415 -- the CLI skips the MCP runtime

    server = MCPServer("hotkernel", version=__version__, instructions=_INSTRUCTIONS)
    for func in _TOOLS:
        # Text-only results as before; dict[str, Any] hints would otherwise add structured output.
        server.tool(structured_output=False)(func)
    return server


def __getattr__(name: str) -> MCPServer:
    if name == "mcp":  # Keep hotkernel.server:mcp available to MCP loaders.
        return _mcp_server()
    raise AttributeError(name)


# --------------------------------------------------------------------------- tools


def profile_tensorrt(  # noqa: C901, PLR0911, PLR0913 -- one tool flow; returns are its errors
    engine: str = "",
    shapes: str = "",
    load_inputs: str = "",
    *,
    n: int = 40,
    top: int = 10,
    times_file: str = "",
    layers_file: str = "",
    out_dir: str = "results/profiles",
    timeout: int = process.DEFAULT_TIMEOUT,
) -> dict[str, Any]:
    """Measure a serialized engine with trtexec, or re-read a pair of saved exports.

    shapes and load_inputs use trtexec's name:value syntax. Layer timings are from a
    separate profiler pass. To re-rank a saved profile, pass times_file and layers_file.
    """
    if top < 1:
        return {"error": "top must be positive"}
    capture = {}
    try:
        if engine:
            if times_file or layers_file or n < verdict.MIN_RUNS or timeout <= 0:
                return {
                    "error": f"Use an engine with n >= {verdict.MIN_RUNS} and a positive timeout, "
                    "or two exports"
                }
            plan = Path(engine).expanduser().resolve()
            if not plan.is_file():
                return {"error": f"engine file not found: {plan}"}
            exe = toolchain.find_tool("trtexec")
            if exe is None:
                return {
                    "error": "Install TensorRT's trtexec or set HOTKERNEL_TOOL_DIRS to its bin "
                    "directory"
                }
            root = Path(out_dir).expanduser().resolve()
            root.mkdir(parents=True, exist_ok=True)
            directory = Path(tempfile.mkdtemp(prefix="trtexec-", dir=root))
            times, layers = directory / "times.json", directory / "layers.json"
            cmd = [
                exe,
                f"--loadEngine={plan}",
                f"--iterations={n}",
                "--duration=0",
                "--warmUp=250",
                "--separateProfileRun",
                f"--exportTimes={times}",
                f"--exportProfile={layers}",
            ]
            if shapes:
                cmd.append(f"--shapes={shapes}")
            if load_inputs:
                cmd.append(f"--loadInputs={load_inputs}")
            run = process.run_gpu(cmd, timeout=timeout)
            if run.get("returncode") != 0:
                return {"error": "trtexec failed", "detail": run}
            capture = {"engine": str(plan), "cmd": cmd, "profile_wall_s": run["wall_s"]}
        else:
            if not times_file or not layers_file or shapes or load_inputs:
                return {"error": "Supply an engine, or both times_file and layers_file"}
            times = Path(times_file).expanduser()
            layers = Path(layers_file).expanduser()
        return {**capture, **summarize(times, layers, top)}
    except (OSError, ValueError) as error:
        return {**capture, "error": str(error)}


# --------------------------------------------------------------------------- verify / record


def compare_hub(  # noqa: PLR0911, PLR0913 -- MCP tool arguments; each return is an error
    baseline: str,
    *,
    operation: str | None = None,
    n: int = 5,
    warmup: int = 1,
    args: list[str] | None = None,
    cwd: str | None = None,
    timeout: int = process.DEFAULT_TIMEOUT,
) -> dict[str, Any]:
    """Try the pinned Hub kernels for silu_and_mul or rmsnorm using the baseline's contract.

    The operation defaults to the baseline filename without _baseline.py. Install kernels
    in HOTKERNEL_PYTHON. Returns correctness and paired timings for each candidate plus
    warmed trace comparisons and a next diagnostic check. An unknown operation reports
    the supported operations.
    """
    base = Path(cwd or Path.cwd())
    target = (base / baseline).resolve()
    operation = operation or target.stem.removesuffix("_baseline")
    if operation not in HUB_KERNELS:
        return {
            "error": f"No Hub adapter for {operation!r}",
            "supported_operations": sorted(HUB_KERNELS),
        }
    if not target.is_file():
        return {"error": f"Baseline file not found: {target}"}
    if n < verdict.MIN_RUNS or warmup < 0:
        return {"error": f"Use n >= {verdict.MIN_RUNS} and warmup >= 0"}

    py = interpreter.python_or_error()
    if isinstance(py, dict):
        return py
    check_import = (
        "from importlib.util import find_spec\nraise SystemExit(find_spec('kernels') is None)"
    )
    probe = process.run([py, "-c", check_import], cwd=cwd, timeout=timeout)
    if "error" in probe:
        return probe
    if probe["returncode"]:
        return {"error": f"Install kernels>=0.19.1 in {py}, the HOTKERNEL_PYTHON interpreter."}

    attempts: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="hotkernel-hub-") as directory:
        scripts: dict[str, str] = {}
        for name, spec in HUB_KERNELS[operation].items():
            script = Path(directory) / f"{name}.py"
            script.write_text(candidate_script(target, operation, name), encoding="utf-8")
            scripts[name] = str(script)
            verification = timing.verify(
                str(script), str(target), n=n, warmup=warmup, args=args, cwd=cwd, timeout=timeout
            )
            attempts.append({"name": name, **spec.provenance(), "verification": verification})

        baseline_trace = torch_profiler.torch_trace(
            str(target), args=args, cwd=cwd, timeout=timeout, warm=True
        )
        for attempt in attempts:
            if attempt["verification"].get("verdict") in ("faster", "slower", "inconclusive"):
                trace = torch_profiler.torch_trace(
                    scripts[attempt["name"]], args=args, cwd=cwd, timeout=timeout, warm=True
                )
                attempt["trace"] = trace
                attempt["diagnosis"] = compare_traces(baseline_trace, trace)

    winner = min(
        (a for a in attempts if a["verification"].get("verdict") == "faster"),
        key=lambda a: a["verification"]["candidate"]["mean_ms"],
        default=None,
    )
    return {
        "status": "compared"
        if any("verdict" in a["verification"] for a in attempts)
        else "unavailable",
        "operation": operation,
        "baseline": str(target),
        "baseline_trace": baseline_trace,
        "candidates": attempts,
        "recommended": winner["name"] if winner is not None else None,
    }


def _model_roofline(
    device: str,
    flops_per_call: int,
    assumptions: object,
    sm: str | None = None,
    uuid: str | None = None,
) -> dict[str, Any]:
    """Peaks for the device the workload ran on, resolved as roofline() resolves them."""
    spec = specs.lookup(device)
    rows = info.gpu_info().get("gpus", []) if uuid is not None and uuid != "" else []
    row = next((r for r in rows if r.get("uuid") == uuid), None)
    measured, cache_file = calibration.cached_calibration(row)
    result = {
        "device_peaks": spec.as_dict() if spec else None,
        "sm": sm or (spec.sm if spec else None),
        "estimated_flops_for_profiled_ops": flops_per_call,
    }
    if cache_file:
        result["calibration_file"] = str(cache_file)
    if not isinstance(assumptions, dict):
        return {**result, "error": "ROOFLINE must be a dict"}
    dtype = assumptions.get("dtype")
    if not dtype:
        return result
    try:
        flops, min_bytes = None, None
        if "flops" in assumptions or "bytes" in assumptions:
            flops = float(assumptions.get("flops", -1))
            min_bytes = float(assumptions.get("bytes", 0))
            if not (
                math.isfinite(flops) and flops >= 0 and math.isfinite(min_bytes) and min_bytes > 0
            ):
                result["error"] = "ROOFLINE requires both nonnegative flops and positive bytes"
                return result
        estimate = floors.estimate(
            spec,
            flops,
            min_bytes,
            dtype,
            assumptions.get("measured_mem_gbs"),
            gpu=device,
            sm=sm,
            peak_tflops=assumptions.get("peak_tflops"),
            mem_gbs=assumptions.get("mem_gbs"),
            derived=row and row.get("derived_peaks"),
            measured=measured,
        )
        result["dtype_assumed"] = dtype
        result.update(
            {k: v for k, v in estimate.items() if k in ("missing_peaks", "sources", "note")}
        )
        for suffix in ("", "_measured"):
            peak = estimate.get(f"peak_tflops{suffix}")
            if peak and flops_per_call > 0:
                result[f"compute_floor_for_profiled_ops_ms{suffix}"] = round(
                    flops_per_call / (peak * 1e9), 6
                )
        if min_bytes is not None:
            result["declared_workload"] = estimate
    except (ValueError, TypeError) as error:
        result["error"] = str(error)
    return result


def _model_hub_candidates(aten_ops: set[str]) -> list[dict[str, Any]]:
    matches = []
    if "aten::rms_norm" in aten_ops:
        matches.append(("rmsnorm", "Check epsilon, weight, dtype and input shape."))
    if {"aten::silu", "aten::mul"} <= aten_ops:
        matches.append(
            ("silu_and_mul", "Check that SiLU feeds the multiply and uses a packed input.")
        )
    return [
        {
            "operation": operation,
            "check": check,
            "kernels": [entry.provenance() for entry in HUB_KERNELS[operation].values()],
        }
        for operation, check in matches
    ]


def analyze_model(  # noqa: PLR0913 -- each parameter is an MCP tool argument
    script: str,
    *,
    n: int = 20,
    top: int = 10,
    try_compile: bool = False,
    args: list[str] | None = None,
    cwd: str | None = None,
    timeout: int = process.DEFAULT_TIMEOUT,
) -> dict[str, Any]:
    """Run a repeatable single-GPU PyTorch inference workload in one interpreter.

    The script exports prepare_profile(), which prepares the model and representative inputs
    and returns a no-arg callable. Reports synchronized call latency, peak Torch VRAM,
    warmed CPU/CUDA hotspots, hardware peaks and compatible Hub kernel leads.
    try_compile adds a correctness check and interleaved timing against torch.compile.
    """
    if n < verdict.MIN_RUNS or top < 1:
        return {"error": f"Use n >= {verdict.MIN_RUNS} and top >= 1"}
    start = time.perf_counter()
    report = interpreter.run_torch_worker(
        "analyze", script, top, args=args, cwd=cwd, timeout=timeout, n=n, try_compile=try_compile
    )
    if "error" in report:
        return report

    trace = report["profile"]
    torch_profiler.shorten_profile_names(trace)
    samples = report.pop("samples_ms")
    report["latency"] = {
        **verdict.stats(samples),
        "p50_ms": round(statistics.median(samples), 5),
        "p95_ms": round(statistics.quantiles(samples, n=100, method="inclusive")[94], 5),
        "serial_calls_per_s": round(1000 / statistics.fmean(samples), 2),
    }
    report["roofline"] = _model_roofline(
        report["device"]["name"],
        trace["estimated_flops_per_call"],
        report.pop("roofline_assumptions"),
        report["device"].get("sm"),
        report["device"].get("uuid"),
    )
    report["hub_candidates"] = _model_hub_candidates(set(trace.pop("aten_ops")))
    checks = []
    if trace["tensor_copy_calls"]:
        checks.append("Inspect aten::copy_ input shapes and strides to identify avoidable copies.")
    if trace["kernels"]:
        name = trace["kernels"][0]["short_name"]
        checks.append(f"Use Nsight Compute on {name} for memory and compute counters.")
    checks.append("Use Nsight Systems to measure CPU launch gaps, transfers and overlap.")
    report["next_checks"] = checks
    if "compile" in report and "error" not in report["compile"]:
        trial = report["compile"]
        torch_profiler.shorten_profile_names(trial["profile"])
        trial["profile"].pop("aten_ops")
        trial["comparison"] = verdict.decide(
            trial.pop("eager_ms"),
            trial.pop("compiled_ms"),
            [True] * n,
            [True] * n,
            [],
        )
    report["time_to_report_s"] = round(time.perf_counter() - start, 3)
    return report


_TOOLS = (
    gpu_info,
    roofline,
    calibrate,
    bench,
    torch_trace,
    profile,
    top_kernels,
    memory_transfers,
    profile_tensorrt,
    disasm,
    verify,
    compare_hub,
    analyze_model,
    record,
    new_target,
)


def main() -> None:
    """Start the MCP server over stdio or dispatch a HotKernel CLI subcommand."""
    argv = sys.argv[1:]
    if argv[:1] == ["new"]:
        sys.exit(scaffold.main(argv[1:]))
    parser = argparse.ArgumentParser(
        prog="hotkernel", description="With no command, start the MCP server (stdio)."
    )
    parser.add_argument("-V", "--version", action="version", version=f"hotkernel {__version__}")
    commands = parser.add_subparsers(metavar="command")
    commands.add_parser("new", help="Scaffold a target from your function (see hotkernel new -h).")

    def command(
        name: str, tool: Callable[..., dict[str, Any]], text: str
    ) -> argparse.ArgumentParser:
        sub = commands.add_parser(name, help=text, description=text)
        sub.set_defaults(tool=tool)
        return sub

    hub = command("hub", compare_hub, "Compare pinned Hub kernels with a HotKernel target.")
    hub.add_argument("baseline")
    hub.add_argument("--operation", help="Defaults to the name of the baseline target.")
    hub.add_argument("-n", type=int, default=5, help="Number of measured pairs per candidate.")
    hub.add_argument("--warmup", type=int, default=1, help="Warmup pairs per candidate.")
    analyze = command("analyze", analyze_model, "Measure and profile a warmed PyTorch model.")
    analyze.add_argument("script", help="Python file exporting prepare_profile().")
    analyze.add_argument("-n", type=int, default=20, help="Number of measured calls.")
    analyze.add_argument("--top", type=int, default=10, help="Rows per profile table.")
    analyze.add_argument("--try-compile", action="store_true", help="Benchmark torch.compile.")
    trt = command("tensorrt", profile_tensorrt, "Profile an engine or read trtexec exports.")
    trt.add_argument("engine", nargs="?", default="")
    trt.add_argument("--shapes", default="", help="trtexec input shapes, e.g. input:1x3x224x224")
    trt.add_argument("--load-inputs", default="", help="trtexec input files, e.g. input:pixels.bin")
    trt.add_argument("-n", type=int, default=40, help="Minimum number of timed inferences")
    trt.add_argument("--top", type=int, default=10)
    trt.add_argument("--times", dest="times_file", default="", help="Saved --exportTimes JSON")
    trt.add_argument("--layers", dest="layers_file", default="", help="Saved --exportProfile JSON")
    trt.add_argument("--out-dir", default="results/profiles")
    transfers = command(
        "transfers", memory_transfers, "Read CUDA copy volumes and times by direction."
    )
    transfers.add_argument("sqlite_file", help="Nsight Systems SQLite export")
    cal = command(
        "calibrate",
        calibrate,
        "Measure copy bandwidth and GEMM TFLOPS on this GPU and cache them for roofline.",
    )
    cal.add_argument("--force", action="store_true", help="Measure again despite a cached result.")
    options = vars(parser.parse_args(argv))
    tool = options.pop("tool", None)
    if tool is None:
        _mcp_server().run()
        return
    result = tool(**options)
    print(json.dumps(result, indent=2))  # noqa: T201 -- CLI output
    sys.exit(int("error" in result or result.get("status") == "unavailable"))


if __name__ == "__main__":
    main()
