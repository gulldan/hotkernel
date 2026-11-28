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
import csv
import fcntl
import functools
import glob
import io
import json
import math
import os
import re
import shutil
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

from . import __version__, gpus, newtarget
from .hub import HUB_KERNELS, candidate_script, compare_traces
from .trt_profile import summarize

if TYPE_CHECKING:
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
_ToolFunc = TypeVar("_ToolFunc", bound=Callable[..., dict[str, Any]])
_TOOLS: list[Callable[..., dict[str, Any]]] = []


def _tool(func: _ToolFunc) -> _ToolFunc:
    _TOOLS.append(func)
    return func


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


_DEFAULT_TIMEOUT = 600
_MIN_RUNS = 2  # timed runs a sample std needs


# --------------------------------------------------------------------------- helpers

_PYTHON_HELP = (
    "Set HOTKERNEL_PYTHON to the interpreter that has your PyTorch (and Triton), for example "
    "~/venvs/mytorch/bin/python. Start the MCP server with "
    "`uv run --project /path/to/hotkernel hotkernel` from a checkout, "
    "or for the Claude Code plugin the 'Python with your PyTorch' option "
    "(`claude plugin configure hotkernel@hotkernel`), or an env entry in any other MCP client's "
    "config. hotkernel itself stays torch-free."
)


@functools.lru_cache(maxsize=1)
def _probe_torch_python() -> str | None:
    """Return the first python/python3 on PATH that imports torch, or None (probed once)."""
    for name in ("python3", "python"):
        exe = shutil.which(name)
        if exe is None:
            continue
        r = _run([exe, "-c", "import torch, sys; print(sys.executable)"], timeout=120)
        if "error" not in r and r["returncode"] == 0:
            out = str(r["stdout"]).strip()
            return out.splitlines()[-1] if out else exe
    return None


def _python_or_error() -> str | dict[str, Any]:
    """Return HOTKERNEL_PYTHON, else the first python on PATH that imports torch, else an error.

    An empty value or an unexpanded ${...} placeholder counts as unset.
    """
    env = (os.environ.get("HOTKERNEL_PYTHON") or "").strip()
    if env and not env.startswith("${"):
        return env
    found = _probe_torch_python()
    if found is not None:
        return found
    return {
        "error": "HOTKERNEL_PYTHON is not set and no python/python3 on PATH can import "
        "torch, so this tool cannot run the target. " + _PYTHON_HELP
    }


def _python() -> str:
    """Return a best-guess interpreter path, for finding Triton's bundled cuobjdump.

    Tools that run a target use _python_or_error() and fail loudly.
    """
    py = _python_or_error()
    return py if isinstance(py, str) else sys.executable


def _run(
    cmd: list[str],
    cwd: str | None = None,
    timeout: int = _DEFAULT_TIMEOUT,
    env: dict[str, Any] | None = None,
    max_out: int = 20000,
) -> dict[str, Any]:
    """Run a command and return the tail of its stdout and stderr.

    Each keeps max_out chars, so a chatty script cannot blow up the MCP response; tools that need
    whole files write them to disk.
    """
    t0 = time.perf_counter()
    try:
        p = subprocess.run(  # noqa: S603 -- argv list, no shell; running it is the tool's job
            cmd,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout,
            env={**os.environ, **(env or {})},
            check=False,
        )
    except FileNotFoundError:
        return {"error": f"executable not found: {cmd[0]}", "cmd": cmd}
    except subprocess.TimeoutExpired:
        return {"error": f"timed out after {timeout}s", "cmd": cmd}
    return {
        "cmd": cmd,
        "returncode": p.returncode,
        "stdout": p.stdout[-max_out:],
        "stderr": p.stderr[-max_out:],
        "wall_s": round(time.perf_counter() - t0, 3),
    }


def _run_gpu(
    cmd: list[str], cwd: str | None = None, timeout: int = _DEFAULT_TIMEOUT, max_out: int = 20000
) -> dict[str, Any]:
    """Run a command that times or profiles the GPU, as _run does.

    With HOTKERNEL_LOCK set it first takes an exclusive flock on that file, so everyone who
    points it at the same file runs one at a time (`flock <file> <cmd>` takes the same lock).
    """
    lock = os.environ.get("HOTKERNEL_LOCK", "").strip()
    if not lock:
        return _run(cmd, cwd=cwd, timeout=timeout, max_out=max_out)
    with Path(lock).expanduser().open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        return _run(cmd, cwd=cwd, timeout=timeout, max_out=max_out)


def _last_json_line(text: str) -> dict[str, Any] | None:
    for raw in reversed(text.splitlines()):
        line = raw.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue
    return None


@functools.lru_cache(maxsize=4)
def _triton_bin_dir(py: str) -> Path | None:
    """Return the Triton wheel's bundled ptxas/cuobjdump/nvdisasm directory, or None.

    With it a machine with torch+Triton can read SASS without a CUDA toolkit. The package is
    located where that interpreter imports it from (venv, --user, dist-packages or .pth link).
    """
    r = _run([py, "-c", "import triton; print(triton.__file__)"], timeout=120)
    if "error" in r or r["returncode"] != 0 or not r["stdout"].strip():
        return None
    d = Path(r["stdout"].strip().splitlines()[-1]).parent / "backends" / "nvidia" / "bin"
    return d if d.is_dir() else None


_TOOL_GLOBS: dict[str, list[str]] = {
    # apt installs under /opt/nvidia; `dpkg-deb -x` into ~/opt/nvidia keeps the same layout
    # one level down.
    "nsys": [
        "/opt/nvidia/nsight-systems/*/bin",
        "/opt/nvidia/nsight-systems-cli/*/bin",
        "~/opt/nvidia/opt/nvidia/nsight-systems/*/bin",
        "~/opt/nvidia/opt/nvidia/nsight-systems-cli/*/bin",
        "/usr/local/cuda/bin",
        "/usr/local/cuda-*/bin",
    ],
    "ncu": [
        "/opt/nvidia/nsight-compute/*",
        "~/opt/nvidia/opt/nvidia/nsight-compute/*",
        "/usr/local/cuda/bin",
        "/usr/local/cuda-*/bin",
    ],
    "cuobjdump": ["/usr/local/cuda/bin", "/usr/local/cuda-*/bin"],
}
_TOOL_GLOBS["nvdisasm"] = _TOOL_GLOBS["cuobjdump"]
_TOOL_GLOBS["trtexec"] = ["/opt/tensorrt/bin", "/usr/src/tensorrt/bin"]


def _find_tool(name: str) -> str | None:
    """Find an NVIDIA tool; the newest version wins when several exist.

    PATH first, then HOTKERNEL_TOOL_DIRS, then the Triton wheel (for cuobjdump/nvdisasm),
    then the usual Nsight/CUDA install locations.
    """
    path = shutil.which(name)
    if path is not None:
        return path
    dirs: list[Path] = [
        Path(d) for d in os.environ.get("HOTKERNEL_TOOL_DIRS", "").split(os.pathsep) if d
    ]
    if name in ("cuobjdump", "nvdisasm", "ptxas"):
        tb = _triton_bin_dir(_python())
        if tb:
            dirs.append(tb)
    for pattern in _TOOL_GLOBS.get(name, []):
        # Path.glob takes only relative patterns; these are absolute.
        found = glob.glob(str(Path(pattern).expanduser()))  # noqa: PTH207
        dirs += [Path(p) for p in sorted(found, reverse=True)]
    for d in dirs:
        p = d / name
        if p.is_file():
            return str(p)
    return None


def _which_or_error(name: str) -> str | dict[str, Any]:
    path = _find_tool(name)
    if path is not None:
        return path
    hint = {
        "nsys": "Nsight Systems: `apt install nsight-systems-<ver>` from NVIDIA's "
        "CUDA apt repo (or `dpkg-deb -x` the .deb under ~/opt/nvidia).",
        "ncu": "Nsight Compute: `apt install nsight-compute-<ver>` from NVIDIA's "
        "CUDA apt repo (or `dpkg-deb -x` the .deb under ~/opt/nvidia).",
    }.get(
        name,
        "It ships with the CUDA toolkit; Triton wheels also bundle cuobjdump/nvdisasm "
        "(set HOTKERNEL_PYTHON to the interpreter that has Triton).",
    )
    return {
        "error": f"{name} not found on PATH, HOTKERNEL_TOOL_DIRS, or the usual install dirs. "
        f"{hint} Or set HOTKERNEL_TOOL_DIRS to the directory that holds {name}.",
        "fallback": "torch_trace works without Nsight" if name in ("nsys", "ncu") else None,
    }


# --------------------------------------------------------------------------- tools


@_tool
def gpu_info() -> dict[str, Any]:
    """Identify the GPU(s) in this machine via nvidia-smi and the CUDA driver.

    nvidia-smi gives name, driver, memory, power limit, compute capability (as an SM target)
    and max SM clock. The driver adds the SM count, clocks, bus width and L2, and the bandwidth
    and FP32 peaks that follow from them. tensor_types lists the types the SM's tensor cores
    take, each with its accumulate types. Known cards also get their roofline table entry.
    """
    q = "name,driver_version,memory.total,power.limit,compute_cap,clocks.max.sm,uuid"
    r = _run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"])
    if "error" in r or r["returncode"] != 0:
        return {"error": "nvidia-smi failed", "detail": r}
    facts = {f["uuid"]: f for f in gpus.device_facts()}
    gpus_out = []
    for row in csv.reader(io.StringIO(r["stdout"].strip())):
        if len(row) < len(q.split(",")) - 1:  # uuid, the last field, may be missing
            continue
        name, sm = row[0].strip(), gpus.cuda_arch(row[4])
        uuid = row[6].strip() if row[6:] else None
        spec = gpus.lookup(name)
        fact = facts.get(uuid or "", {})
        gpus_out.append(
            {
                "name": name,
                "driver": row[1].strip(),
                "memory_mib": _num(row[2]),
                "power_limit_w": _num(row[3]),
                "compute_cap": row[4].strip(),
                "sm": sm,
                "max_sm_clock_mhz": _num(row[5]),
                "uuid": uuid,
                **{k: v for k, v in fact.items() if k != "uuid"},
                "derived_peaks": gpus.derived_peaks({**fact, "sm": sm}) if fact else None,
                "tensor_types": gpus.tensor_types(sm),
                "roofline_entry": spec.as_dict() if spec else None,
            }
        )
    return {"gpus": gpus_out, "platform": sys.platform}


def _workload_device() -> dict[str, Any]:
    cards = gpu_info().get("gpus", [])
    masked = "CUDA_VISIBLE_DEVICES" in os.environ
    if len(cards) == 1 and cards[0].get("sm") and not masked:
        return cards[0]
    # CUDA ordinals can be reordered by the driver and by CUDA_VISIBLE_DEVICES.
    py = _python_or_error()
    if isinstance(py, str):
        probe = (
            "import json, torch; "
            "p = torch.cuda.get_device_properties(torch.cuda.current_device()); "
            "print(json.dumps({'name': p.name, 'sm': f'sm_{p.major}{p.minor}', "
            "'uuid': f'GPU-{p.uuid}'}))"
        )
        run = _run([py, "-c", probe], timeout=30)
        if run.get("returncode") == 0:
            device = _last_json_line(run["stdout"])
            if device is not None and device.get("name") and device.get("sm"):
                uuid = device.get("uuid")
                return next((c for c in cards if uuid and c.get("uuid") == uuid), device)
    if len(cards) == 1 and not masked:
        return cards[0]
    return {"error": "Cannot identify the active CUDA device. Pass arch='sm_...' or a GPU name."}


# torch.__version__ without importing torch; the wheel metadata drops the +cuXXX build tag.
_TORCH_VERSION = (
    "import importlib.util, pathlib, re; spec = importlib.util.find_spec('torch'); "
    "text = (pathlib.Path(spec.origin).parent / 'version.py').read_text(); "
    "print(re.search(r\"__version__ = '([^']+)'\", text)[1])"
)


# Raised whenever calibrate() measures something an older cache lacks, so it measures again.
_CALIBRATION_FORMAT = 2


def _calibration_file(row: dict[str, Any], py: str) -> Path | None:
    """Return where calibrate() caches this GPU's peaks, or None if py has no torch.

    One file per GPU UUID, driver, torch version and power limit, under XDG_CACHE_HOME or
    ~/.cache.
    """
    r = _run([py, "-c", _TORCH_VERSION], timeout=60)
    if "error" in r or r["returncode"] != 0 or not r["stdout"].strip():
        return None
    key = f"{row['uuid']}_{row['driver']}_torch{r['stdout'].strip()}_{row['power_limit_w']}W"
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return cache / "hotkernel" / ("calibration_" + re.sub(r"[^\w.+-]", "_", key) + ".json")


def _cached_calibration(row: dict[str, Any] | None) -> tuple[dict[str, Any] | None, Path | None]:
    """Return calibrate()'s cached result for this GPU and its file, or (None, None)."""
    if row is None or not row.get("uuid") or "driver" not in row:
        return None, None
    py = _python_or_error()
    path = _calibration_file(row, py) if isinstance(py, str) else None
    if path is None or not path.is_file():
        return None, None
    return json.loads(path.read_text()), path


@_tool
def roofline(  # noqa: PLR0913 -- each parameter is an MCP tool argument
    gpu: str = "",
    flops: float | None = None,
    bytes: float | None = None,  # noqa: A002 -- the MCP argument name
    *,
    dtype: str = "bf16",
    measured_mem_gbs: float | None = None,
    arch: str = "",
    peak_tflops: float | None = None,
    mem_gbs: float | None = None,
) -> dict[str, Any]:
    """Estimate time from work and traffic on the active CUDA device.

    Pass the kernel's flops and bytes moved (bench()/verify() return them as roofline_inputs)
    to get the bound, the attainable TFLOPS and attainable_ms. Rates come from peak_tflops (for
    dtype) and mem_gbs when passed, else the spec sheet for known cards, else the device
    attributes (bandwidth and FP32). After calibrate() has run on the active device, its copy
    bandwidth and GEMM TFLOPS give attainable_ms_measured, the floor a kernel can realistically
    get within 10% of; measured_mem_gbs overrides the measured bandwidth. `sources` says where
    each number came from. For offline estimates pass a GPU name or arch such as 'sm_89' or
    '12.1'; an SM identifies an instruction set, not a model's peaks. dtype: fp64 | fp32 | tf32
    | fp16 | bf16 | fp8 | mxfp8 | fp6 | mxfp6 | nvfp4 | mxfp4 | int8 | int4. `precisions` gives
    every type the device runs, with its peak, its source and, for the given flops and bytes,
    the floors and attainable_ms the same work would have in it (traffic scaled by element
    width, block scales included): what lowering the precision could win.
    """
    gpu_arch = gpus.cuda_arch(gpu)
    sm = gpus.cuda_arch(arch) if arch else gpu_arch
    if arch and sm is None:
        return {"error": f"Invalid CUDA architecture {arch!r}. Use 'sm_89' or '8.9'."}
    if gpu_arch is not None:
        if sm != gpu_arch:
            return {"error": f"Conflicting CUDA architectures: {sm} and {gpu_arch}"}
        gpu = ""
    device = None
    if not gpu and sm is None:
        device = _workload_device()
        if "error" in device:
            return device
        gpu, sm = str(device["name"]), device.get("sm")
    measured, calibration = _cached_calibration(device)
    try:
        out = gpus.roofline(
            gpus.lookup(gpu),
            flops,
            bytes,
            dtype,
            measured_mem_gbs,
            gpu=gpu or None,
            sm=sm,
            peak_tflops=peak_tflops,
            mem_gbs=mem_gbs,
            derived=device and device.get("derived_peaks"),
            measured=measured,
        )
    except ValueError as e:
        return {"error": str(e)}
    if measured is not None:
        out["calibration_file"] = str(calibration)
    return out


@_tool
def calibrate(*, force: bool = False) -> dict[str, Any]:  # noqa: PLR0911 -- each early return is an error
    """Measure what this card reaches under the repo's timer and cache it for roofline().

    Times a streaming device copy and a large GEMM in every type torch runs on the active CUDA
    device in HOTKERNEL_PYTHON: fp64, fp32 (TF32 off), tf32, fp16, bf16, int8, fp8, and the
    block-scaled mxfp8, nvfp4 and mxfp4. Each low-precision result is checked against the fp32
    product of its exact inputs before its rate counts; a type this torch or GPU cannot run is
    reported as unsupported with the reason. A cached result for the same GPU, driver, torch
    version and power limit is returned unless force=True or it predates these types.
    """
    py = _python_or_error()
    if isinstance(py, dict):
        return py
    row = _workload_device()
    if "error" in row:
        return row
    if not row.get("uuid") or "driver" not in row:
        return {"error": "nvidia-smi does not list the active CUDA device", "device": row}
    path = _calibration_file(row, py)
    if path is None:
        return {"error": f"{py} cannot report its torch version. " + _PYTHON_HELP}
    cached = json.loads(path.read_text()) if path.is_file() and not force else {}
    if cached.get("format") == _CALIBRATION_FORMAT:
        return {**cached, "cached": True, "calibration_file": str(path)}
    result = _run_torch_worker(
        "calibrate", str(_CONTRACT), 0, args=None, cwd=None, timeout=_DEFAULT_TIMEOUT
    )
    if "error" in result:
        return result
    result.update(
        format=_CALIBRATION_FORMAT,
        driver=row["driver"],
        power_limit_w=row["power_limit_w"],
        measured_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2))
    return {**result, "cached": False, "calibration_file": str(path)}


@_tool
def bench(  # noqa: PLR0913 -- each parameter is an MCP tool argument
    script: str,
    *,
    n: int = 5,
    args: list[str] | None = None,
    cwd: str | None = None,
    timeout: int = _DEFAULT_TIMEOUT,
    warmup: int = 1,
) -> dict[str, Any]:
    """Run a Python script n times in the user's interpreter and aggregate its timing.

    Contract: the script prints one JSON line to stdout containing at least {"ms": <float>}
    and optionally {"ok": <bool>} for a correctness check. A run that prints ok=false counts as
    a sample (all_ok is then false); a run without the JSON line is an error. Returns mean/sample
    std/min over the n timed runs plus every raw sample, so a LEADERBOARD row can cite n and seed.
    """
    if n < 1 or warmup < 0:
        return {"error": "Use n >= 1 and warmup >= 0"}
    py = _python_or_error()
    if isinstance(py, dict):
        return py
    cmd = [py, script, *(args or [])]
    runs = []
    for i in range(warmup + n):
        r = _run_target(cmd, cwd, timeout)
        if "error" in r:
            return {
                "error": f"script failed on run {i}: {r['error']}",
                "cmd": cmd,
                "detail": {k: v for k, v in r.items() if k != "error"},
            }
        if i >= warmup:
            runs.append(r)
    raw = [r["json"] for r in runs]
    return {
        "cmd": cmd,
        "warmup": warmup,
        **_stats([r["ms"] for r in runs]),
        "all_ok": all(r["ok"] for r in runs),
        "samples": raw,
        "roofline_inputs": {k: raw[0].get(k) for k in ("min_bytes", "flops") if k in raw[0]},
    }


_TORCH_RUNNER = Path(__file__).resolve().with_name("torch_runner.py")
_SCRIPT_RUNNER = Path(__file__).resolve().with_name("script_runner.py")
_CONTRACT = Path(__file__).resolve().with_name("templates") / "contract.py"


def _run_torch_worker(  # noqa: PLR0913 -- forwards the tool's arguments
    mode: str,
    script: str,
    top: int,
    *,
    args: list[str] | None,
    cwd: str | None,
    timeout: int,
    n: int = 0,
    try_compile: bool = False,
) -> dict[str, Any]:
    py = _python_or_error()
    if isinstance(py, dict):
        return py
    cmd = [
        py,
        str(_TORCH_RUNNER),
        mode,
        script,
        str(top),
        str(n),
        str(int(try_compile)),
        *(args or []),
    ]
    run = _run_gpu(cmd, cwd=cwd, timeout=timeout, max_out=1_000_000)
    if "error" in run:
        return run
    if run["returncode"] != 0:
        label = {"analyze": "model analysis failed", "calibrate": "calibration failed"}.get(
            mode, "script failed under torch.profiler"
        )
        detail = {**run, "stdout": run["stdout"][-2000:], "stderr": run["stderr"][-4000:]}
        return {"error": label, "detail": detail}
    marker = "HOTKERNEL_JSON "
    for line in reversed(run["stdout"].splitlines()):
        if line.startswith(marker):
            return {**json.loads(line[len(marker) :]), "cmd": run["cmd"], "worker_s": run["wall_s"]}
    return {"error": "no profiler output found", "stdout_tail": run["stdout"][-2000:]}


def _shorten_profile_names(trace: dict[str, Any]) -> None:
    for entry in trace.get("kernels", []):
        entry["short_name"] = _short_kernel_name(entry["name"])
        entry["name"] = entry["name"][:160]


@_tool
def torch_trace(  # noqa: PLR0913 -- each parameter is an MCP tool argument
    script: str,
    *,
    top: int = 15,
    args: list[str] | None = None,
    cwd: str | None = None,
    timeout: int = _DEFAULT_TIMEOUT,
    warm: bool = False,
) -> dict[str, Any]:
    """Report CUDA kernels and PyTorch ops by device time in the user's interpreter.

    With warm=True, profile eight calls after setup and warmup. The script exports
    prepare_profile() returning a no-arg callable, or TARGET and baseline_fn, profile_fn,
    or a function named after the file. The default profiles the full script.
    """
    out = _run_torch_worker(
        "warm" if warm else "full", script, top, args=args, cwd=cwd, timeout=timeout
    )
    if "error" in out:
        return out
    _shorten_profile_names(out)
    out["note"] = (
        "Warm trace of repeated calls on the prepared inputs. Use verify() for timing."
        if warm
        else "Whole-script trace includes setup, reference, correctness checks and warmup. "
        "Use verify() for timing."
    )
    return out


@_tool
def profile(  # noqa: C901, PLR0911, PLR0912, PLR0913 -- two linear tool flows, one per profiler
    cmd: list[str],
    *,
    tool: str = "nsys",
    out_dir: str = "results/profiles",
    cwd: str | None = None,
    timeout: int = _DEFAULT_TIMEOUT,
    ncu_kernel_regex: str = "",
    ncu_launch_count: int = 20,
    ncu_cache_control: str = "all",
) -> dict[str, Any]:
    """Run a command under Nsight Systems or Nsight Compute and summarize its kernels.

    tool='nsys' or tool='ncu'; returns the path of the report plus a parsed kernel summary.
    nsys gives the per-kernel time breakdown; ncu gives per-kernel metrics (achieved occupancy,
    DRAM throughput, SM throughput) and is much slower, so use ncu_kernel_regex to target one
    kernel. ncu_cache_control: 'all' (ncu's default) flushes the caches before every replay
    pass, a cold-cache view; 'none' leaves them as the previous pass did, a warm-L2 view, as
    when the kernel's input was written just before. Neither is a steady stream: time a
    streaming kernel with verify().
    """
    if ncu_cache_control not in ("all", "none"):
        return {"error": f"ncu_cache_control must be 'all' or 'none', got {ncu_cache_control!r}"}
    # out_dir is relative to cwd (the directory the command runs in); report paths come back
    # absolute so the agent can pass them straight to top_kernels() or read them.
    if cmd and cmd[0] in ("python", "python3"):
        py = _python_or_error()  # the interpreter that has the user's torch, not PATH's
        if isinstance(py, dict):
            return py
        runner = [str(_SCRIPT_RUNNER)] if cmd[1:2] and cmd[1].endswith(".py") else []
        cmd = [py, *runner, *cmd[1:]]  # see script_runner.py for why a script goes through it
    base = Path(cwd) if cwd is not None and cwd != "" else Path.cwd()
    out = Path(out_dir) if Path(out_dir).is_absolute() else base / out_dir
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S") + "-" + os.urandom(6).hex()
    if tool == "nsys":
        exe = _which_or_error("nsys")
        if isinstance(exe, dict):
            return exe
        rep = str(out / f"nsys-{stamp}")
        r = _run_gpu(
            [
                exe,
                "profile",
                "--trace=cuda,nvtx",
                "--sample=none",
                "--cpuctxsw=none",
                "-o",
                rep,
                "--force-overwrite",
                "true",
                *cmd,
            ],
            cwd=cwd,
            timeout=timeout,
        )
        if "error" in r or r["returncode"] != 0:
            return {"error": "nsys profile failed", "detail": r}
        # --output <base> makes nsys write <base>_cuda_gpu_kern_sum.csv itself, so a long kernel
        # list is never cut by the stdout tail we keep.
        stats = _run(
            [
                exe,
                "stats",
                "--report",
                "cuda_gpu_kern_sum",
                "--format",
                "csv",
                "--force-export",
                "true",
                "--output",
                rep,
                rep + ".nsys-rep",
            ],
            cwd=cwd,
            timeout=timeout,
        )
        if "error" in stats or stats["returncode"] != 0:
            return {"error": "nsys stats failed", "detail": stats, "report": rep + ".nsys-rep"}
        csv_path = rep + ".kern_sum.csv"
        written = Path(rep + "_cuda_gpu_kern_sum.csv")
        if written.exists():
            written.replace(csv_path)
        else:  # older nsys that ignored --output: fall back to captured stdout
            Path(csv_path).write_text(stats["stdout"])
        parsed = top_kernels(csv_path, 10)
        return {
            "tool": "nsys",
            "nsys": exe,
            "report": rep + ".nsys-rep",
            "summary_csv": csv_path,
            "profile_wall_s": r["wall_s"],
            "top": parsed.get("kernels"),
            "n_kernels_total": parsed.get("n_kernels_total"),
            "total_gpu_time_ns": parsed.get("total_gpu_time_ns"),
            "memory_transfers": memory_transfers(rep + ".sqlite"),
            "note": "kernel times include the whole script (setup, reference, correctness "
            "check, warmup) as well as the timed calls. The target times itself "
            "under protocol 3 (rotated buffers, no L2 flush), so the timed kernel's "
            "per-call duration should match bench()/verify(), which are the numbers "
            "that count",
        }
    if tool == "ncu":
        exe = _which_or_error("ncu")
        if isinstance(exe, dict):
            return exe
        rep = str(out / f"ncu-{stamp}")
        ncu_cmd = [
            exe,
            "--set",
            "basic",
            "--launch-count",
            str(ncu_launch_count),
            "--cache-control",
            ncu_cache_control,
            "-o",
            rep,
            "--force-overwrite",
        ]
        if ncu_kernel_regex:
            ncu_cmd += ["--kernel-name", f"regex:{ncu_kernel_regex}"]
        r = _run_gpu([*ncu_cmd, *cmd], cwd=cwd, timeout=timeout)
        if "error" in r:
            return r
        if "ERR_NVGPUCTRPERM" in (r["stdout"] + r["stderr"]):
            return {
                "error": "ncu ran but the driver refused GPU performance-counter access "
                "(ERR_NVGPUCTRPERM). This is a one-time driver setting, not a hotkernel bug.",
                "fix": {
                    "linux": "/etc/modprobe.d/nvidia.conf: options nvidia "
                    "NVreg_RestrictProfilingToAdminUsers=0, then reboot (or run ncu as root).",
                    "docs": "https://developer.nvidia.com/ERR_NVGPUCTRPERM",
                },
                "fallback": "profile(tool='nsys') and torch_trace work without this permission.",
                "detail": r,
            }
        report = _ncu_report(rep)
        if r["returncode"] != 0 or report is None:
            return {"error": "ncu failed", "detail": r}
        # --log-file makes ncu write the CSV itself; a details page is one row per metric per
        # launch (hundreds of KB for a few launches) and would not survive the stdout tail.
        csv_path = rep + ".details.csv"
        imp = _run(
            [
                exe,
                "--import",
                report,
                "--csv",
                "--page",
                "details",
                "--log-file",
                csv_path,
            ],
            cwd=cwd,
            timeout=timeout,
        )
        if "error" in imp or imp["returncode"] != 0 or not Path(csv_path).exists():
            return {"error": "ncu --import failed", "detail": imp, "report": report}
        parsed = top_kernels(csv_path, 10, tool="ncu")
        return {
            "tool": "ncu",
            "report": report,
            "details_csv": csv_path,
            "top": parsed.get("kernels"),
            "parse_error": parsed.get("error"),
            "note": "ncu replays each kernel and by default flushes the caches before "
            "every pass, so duration_us here is not comparable with bench()/verify() "
            "(protocol 3: rotated buffers, no flush); use ncu for throughput %, "
            "occupancy and registers, verify() for time",
        }
    return {"error": f"unknown tool '{tool}', use 'nsys' or 'ncu'"}


def _ncu_report(rep: str) -> str | None:
    """Return the report `ncu -o rep` wrote: .ncu-rep, or .ncu-repz (Nsight Compute 2026.3)."""
    return next((rep + ext for ext in (".ncu-rep", ".ncu-repz") if Path(rep + ext).exists()), None)


def _num(s: str | None) -> float | None:
    if s is None:
        return None
    s = s.strip().replace(",", "")
    if s in ("", "n/a", "N/A", "-"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _short_kernel_name(name: str) -> str:
    """Shorten a demangled kernel name to the kernel's own identifier.

    'void at::native::elementwise_kernel<(int)128, ...>(int, T3)' -> 'elementwise_kernel';
    Triton names ('rmsnorm_fwd_kernel') come back unchanged.
    """
    junk = {"void", "std", "type", "enable_if", "internal", "anonymous", "namespace"}
    # identifiers (with namespaces) that open a template or call: the first non-junk one is
    # the kernel; cuBLAS names start with `std::enable_if<...>::type internal::gemvx::kernel<`.
    for cand in re.findall(r"((?:[A-Za-z_]\w*::)*[A-Za-z_]\w*)\s*[<(]", name):
        parts = str(cand).split("::")
        if parts[-1] in junk or parts[0] == "std":
            continue
        return "::".join(parts[-2:]) if parts[-1] == "kernel" and len(parts) > 1 else parts[-1]
    return name.strip()[:60]


def _top_kernels_nsys(p: Path, n: int) -> dict[str, Any]:
    """Parse `nsys stats --report cuda_gpu_kern_sum --format csv` output.

    Verified against nsys 2026.1.3:
    header 'Time (%),Total Time (ns),Instances,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name'
    preceded by free-text 'Generating SQLite...' / 'Processing ...' lines.
    """
    lines = p.read_text().splitlines()
    start = next(
        (i for i, line in enumerate(lines) if line.startswith(("Time (%)", '"Time (%)"'))), None
    )
    if start is None:
        return {"error": "could not find the nsys cuda_gpu_kern_sum header row", "head": lines[:5]}
    rows = list(csv.DictReader(io.StringIO("\n".join(lines[start:]))))
    out = []
    for r in rows[:n]:
        full = r.get("Name") or ""
        row = {
            "name": full[:160],
            "short_name": _short_kernel_name(full),
            "time_pct": _num(r.get("Time (%)")) or 0.0,
            "total_ns": _num(r.get("Total Time (ns)")) or 0.0,
            "calls": int(_num(r.get("Instances")) or 0),
            "avg_ns": _num(r.get("Avg (ns)")) or 0.0,
        }
        for key, col in (
            ("med_ns", "Med (ns)"),
            ("min_ns", "Min (ns)"),
            ("max_ns", "Max (ns)"),
            ("std_ns", "StdDev (ns)"),
        ):
            v = _num(r.get(col))
            if v is not None:
                row[key] = v
        out.append(row)
    total_ns = sum(_num(r.get("Total Time (ns)")) or 0.0 for r in rows)
    return {
        "tool": "nsys",
        "source": str(p),
        "n_kernels_total": len(rows),
        "total_gpu_time_ns": total_ns,
        "kernels": out,
    }


# Metric names as printed by `ncu --import <rep> --csv --page details` for --set basic.
_NCU_METRICS = {
    "Duration": "duration",
    "Achieved Occupancy": "achieved_occupancy_pct",
    "Theoretical Occupancy": "theoretical_occupancy_pct",
    "DRAM Throughput": "dram_throughput_pct",
    "Memory Throughput": "memory_throughput_pct",
    "Compute (SM) Throughput": "sm_throughput_pct",
    "L1/TEX Cache Throughput": "l1_throughput_pct",
    "L2 Cache Throughput": "l2_throughput_pct",
    "Registers Per Thread": "registers_per_thread",
    "Static Shared Memory Per Block": "static_smem_per_block",
    "Dynamic Shared Memory Per Block": "dynamic_smem_per_block",
    "Waves Per SM": "waves_per_sm",
    "SM Frequency": "sm_frequency",
    "DRAM Frequency": "dram_frequency",
    "Elapsed Cycles": "elapsed_cycles",
}
_DURATION_TO_US = {
    "nsecond": 1e-3,
    "ns": 1e-3,
    "usecond": 1.0,
    "us": 1.0,
    "msecond": 1e3,
    "ms": 1e3,
    "second": 1e6,
    "s": 1e6,
}


_BOUND_PCT = 60  # % of peak memory or SM throughput that makes a kernel memory or compute bound


def _bound_hint(m: dict[str, Any]) -> str:
    """Name what limits a launch: the SMs or the busiest memory unit, DRAM, L2 or L1.

    Not DRAM alone: narrow accesses can saturate L2 or L1 while DRAM idles.
    """
    units = {k: m.get(f"{k.lower()}_throughput_pct") for k in ("DRAM", "L2", "L1")}
    unit, mem = max(((u, v) for u, v in units.items() if v is not None), key=lambda x: x[1])
    sm = m["sm_throughput_pct"]
    if max(mem, sm) < _BOUND_PCT:
        return f"latency (neither memory nor SM above {_BOUND_PCT}% of peak)"
    if mem < sm:
        return "compute"
    return "memory" if unit == "DRAM" else f"memory ({unit} {mem:.0f}%)"


def _top_kernels_ncu(p: Path, n: int) -> dict[str, Any]:
    """Parse the long-format CSV that `ncu --import <rep> --csv --page details` prints.

    One row per (kernel launch, metric) with columns ID, Kernel Name, Block Size, Grid Size,
    Section Name, Metric Name, Metric Unit, Metric Value. Written against the documented format
    and a synthetic fixture (tests/); not yet verified on hardware because ncu needs the
    performance-counter permission (ERR_NVGPUCTRPERM) that profile() reports.
    """
    lines = p.read_text().splitlines()
    start = next(
        (i for i, line in enumerate(lines) if '"Metric Name"' in line or "Metric Name" in line),
        None,
    )
    if start is None:
        return {
            "error": "could not find the ncu details CSV header (no 'Metric Name' column)",
            "head": lines[:5],
        }
    rows = list(csv.DictReader(io.StringIO("\n".join(lines[start:]))))
    launches: dict[str, dict[str, Any]] = {}
    for r in rows:
        lid = r.get("ID") or r.get("﻿ID") or ""
        full = r.get("Kernel Name") or ""
        k = launches.setdefault(
            lid,
            {
                "id": lid,
                "name": full[:160],
                "short_name": _short_kernel_name(full),
                "block_size": r.get("Block Size"),
                "grid_size": r.get("Grid Size"),
                "device": r.get("Device"),
                "cc": r.get("CC"),
                "metrics": {},
            },
        )
        mname = (r.get("Metric Name") or "").strip()
        unit = (r.get("Metric Unit") or "").strip()
        val = _num(r.get("Metric Value"))
        rule = (r.get("Rule Name") or "").strip()
        if rule and not mname:  # ncu's own advice rows: keep them, agents find them useful
            k.setdefault("hints", []).append(
                {
                    "rule": rule,
                    "type": r.get("Rule Type"),
                    "estimated_speedup_pct": _num(r.get("Estimated Speedup")),
                    "text": (r.get("Rule Description") or "").strip()[:400],
                }
            )
            continue
        if not mname or val is None:
            continue
        key = _NCU_METRICS.get(mname)
        if key == "duration":
            k["duration_us"] = round(val * _DURATION_TO_US.get(unit, 1.0), 4)
        elif key is not None:
            k["metrics"][key] = val
            if unit and key not in (
                "dram_throughput_pct",
                "memory_throughput_pct",
                "sm_throughput_pct",
                "achieved_occupancy_pct",
                "theoretical_occupancy_pct",
                "l1_throughput_pct",
                "l2_throughput_pct",
            ):
                k["metrics"][key + "_unit"] = unit
    out = sorted(launches.values(), key=lambda k: -(k.get("duration_us") or 0.0))[:n]
    for k in out:
        m = k["metrics"]
        if m.get("dram_throughput_pct") is not None and m.get("sm_throughput_pct") is not None:
            k["bound_hint"] = _bound_hint(m)
    return {
        "tool": "ncu",
        "source": str(p),
        "n_launches": len(launches),
        "kernels": out,
        "hints_note": "`hints` are ncu's own rules with its estimated speedups; the estimates "
        "assume the named limiter is the only one and run high for "
        "memory-bound kernels (a 'partial last wave' rule can claim 30% on a "
        "kernel already at 85% of DRAM bandwidth). Treat them as leads, verify() "
        "decides.",
    }


@_tool
def top_kernels(summary_csv: str, n: int = 10, tool: str = "nsys") -> dict[str, Any]:
    """Read a saved profile CSV (from profile()) and return the n heaviest kernels.

    tool='nsys': cuda_gpu_kern_sum CSV -> share of GPU time, calls, avg/med/min/max/std ns.
    tool='ncu': details CSV -> per-launch duration, achieved occupancy, DRAM / SM throughput %,
    registers per thread, and a memory/compute/latency hint.
    """
    p = Path(summary_csv)
    if not p.exists():
        return {"error": f"no such file: {summary_csv}"}
    if tool == "nsys":
        return _top_kernels_nsys(p, n)
    if tool == "ncu":
        return _top_kernels_ncu(p, n)
    return {"error": f"unknown tool '{tool}', use 'nsys' or 'ncu'"}


@_tool
def memory_transfers(sqlite_file: str) -> dict[str, Any]:
    """Group CUDA memcpy events in an Nsight Systems SQLite export by GPU and direction.

    Total copy time sums individual event durations, including any overlap.
    """
    path = Path(sqlite_file).expanduser().resolve()
    try:
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            tables = {
                name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
            }
            if "CUPTI_ACTIVITY_KIND_MEMCPY" not in tables:
                if "TARGET_INFO_SESSION_START_TIME" in tables:
                    return {"sqlite_file": str(path), "copies": []}
                return {
                    "error": "Expected an Nsight Systems SQLite export",
                    "sqlite_file": str(path),
                }
            labels = {}
            if "ENUM_CUDA_MEMCPY_OPER" in tables:
                labels = dict(db.execute("SELECT id, label FROM ENUM_CUDA_MEMCPY_OPER"))
            rows = db.execute("""
                SELECT deviceId, copyKind, count(*), sum(bytes), sum(end - start)
                FROM CUPTI_ACTIVITY_KIND_MEMCPY
                GROUP BY deviceId, copyKind ORDER BY sum(bytes) DESC, deviceId, copyKind
            """)
            copies = [
                {
                    "device_id": dev,
                    "kind": kind,
                    "direction": labels.get(kind),
                    "events": count,
                    "bytes": size,
                    "sum_duration_ms": round(ns / 1e6, 6),
                }
                for dev, kind, count, size, ns in rows
            ]
    except (OSError, sqlite3.Error) as error:
        return {"error": str(error), "sqlite_file": str(path)}
    return {"sqlite_file": str(path), "copies": copies}


@_tool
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
    timeout: int = _DEFAULT_TIMEOUT,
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
            if times_file or layers_file or n < _MIN_RUNS or timeout <= 0:
                return {
                    "error": f"Use an engine with n >= {_MIN_RUNS} and a positive timeout, "
                    "or two exports"
                }
            plan = Path(engine).expanduser().resolve()
            if not plan.is_file():
                return {"error": f"engine file not found: {plan}"}
            exe = _find_tool("trtexec")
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
            run = _run_gpu(cmd, timeout=timeout)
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


@_tool
def disasm(
    target: str, level: str = "sass", kernel: str = "", max_lines: int = 1500
) -> dict[str, Any]:
    """Disassemble a kernel.

    target is a .cubin/.ptx/.so/executable path, or 'triton-cache' to search ~/.triton/cache (and
    TRITON_CACHE_DIR) for the most recent kernel whose name contains `kernel`. level: 'sass'
    (via cuobjdump -sass) or 'ptx' (cuobjdump -ptx / the .ptx file). A real kernel is 500-3000
    SASS lines; max_lines<=0 returns all of them. A kernel named exactly `kernel` wins over
    longer names that contain it; the next newest matches, such as other specializations of the
    same kernel, come back in `other_matches`; pass one as target to read it.
    """
    others: list[str] = []
    if target == "triton-cache":
        roots = [Path(os.environ.get("TRITON_CACHE_DIR", Path.home() / ".triton" / "cache"))]
        cands: list[Path] = []
        for root in roots:
            if root.exists():
                ext = "*.cubin" if level == "sass" else "*.ptx"
                cands += [p for p in root.rglob(ext) if kernel in p.stem]
        cands = [p for p in cands if p.stem == kernel] or cands  # foo before foo_rows
        if not cands:
            return {
                "error": f"no cached Triton {level} found for kernel '{kernel}'",
                "searched": [str(r) for r in roots],
            }
        cands.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        path, others = cands[0], [str(p) for p in cands[1:11]]
    else:
        path = Path(target)
        if not path.exists():
            return {"error": f"no such file: {target}"}
    if level == "ptx" and path.suffix == ".ptx":
        text = path.read_text()
    else:
        exe = _which_or_error("cuobjdump")
        if isinstance(exe, dict):
            return exe
        flag = "-sass" if level == "sass" else "-ptx"
        # SASS for a real kernel is hundreds of KB; keep all of it, max_lines trims below.
        r = _run([exe, flag, str(path)], max_out=50_000_000)
        if "error" in r or r["returncode"] != 0:
            return {"error": "cuobjdump failed", "detail": r}
        text = r["stdout"]
    lines = text.splitlines()
    keep = len(lines) if max_lines <= 0 else max_lines
    return {
        "path": str(path),
        "level": level,
        "n_lines": len(lines),
        "text": "\n".join(lines[:keep]),
        "truncated": len(lines) > keep,
        **(
            {"note": f"showing {keep} of {len(lines)} lines; pass max_lines=0 for all"}
            if len(lines) > keep
            else {}
        ),
        **(
            {
                "other_matches": others,
                "match_note": "several cached kernels match; this is the newest, "
                "other_matches lists the next newest",
            }
            if others
            else {}
        ),
    }


# --------------------------------------------------------------------------- verify / record


def _nvidia_smi_state(gpu: str | None = None, gpu_uuid: str | None = None) -> dict[str, Any]:
    """Read what a LEADERBOARD row has to cite from nvidia-smi.

    Card, driver, power limit, and the clock/temperature at the moment of the measurement.
    """
    q = "name,driver_version,power.limit,clocks.sm,temperature.gpu,uuid,compute_cap"
    r = _run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"], timeout=30)
    unknown = {"gpu": gpu, "driver": None, "power_limit_w": None}
    if "error" in r or r["returncode"] != 0:
        return unknown
    rows = [
        [c.strip() for c in row]
        for row in csv.reader(io.StringIO(r["stdout"]))
        if len(row) >= len(q.split(","))
    ]
    if gpu_uuid is not None and gpu_uuid != "":
        wanted = gpu_uuid.lower().removeprefix("gpu-")
        rows = [row for row in rows if row[5].lower().removeprefix("gpu-") == wanted]
    elif gpu is not None and gpu != "":
        rows = [row for row in rows if row[0] == gpu]
    if len(rows) != 1:
        return unknown
    row = rows[0]
    return {
        "gpu": row[0],
        "sm": gpus.cuda_arch(row[6]),
        "driver": row[1],
        "power_limit_w": _num(row[2]),
        "sm_clock_mhz": _num(row[3]),
        "temperature_c": _num(row[4]),
    }


def _run_target(cmd: list[str], cwd: str | None, timeout: int) -> dict[str, Any]:
    """Run a contract script once.

    A JSON line with ok=false and a non-zero exit is a valid 'incorrect' result, not a crash;
    no JSON line at all is an error.
    """
    r = _run_gpu(cmd, cwd=cwd, timeout=timeout)
    if "error" in r:
        return r
    j = _last_json_line(r["stdout"])
    if j is None or "ms" not in j:
        return {
            "error": f"script exited {r['returncode']} without a JSON line carrying 'ms'",
            "stdout_tail": r["stdout"][-2000:],
            "stderr_tail": r["stderr"][-2000:],
        }
    return {"ms": float(j["ms"]), "ok": bool(j.get("ok", True)), "json": j, "wall_s": r["wall_s"]}


def _stats(xs: list[float]) -> dict[str, Any]:
    n = len(xs)
    return {
        "n": n,
        "mean_ms": round(statistics.fmean(xs), 5),
        "std_ms": round(statistics.stdev(xs), 5) if n > 1 else 0.0,
        "min_ms": round(min(xs), 5),
        "max_ms": round(max(xs), 5),
        "samples_ms": [round(x, 5) for x in xs],
    }


def _decide(
    b: list[float], c: list[float], b_ok: list[bool], c_ok: list[bool], mismatch: list[str]
) -> dict[str, Any]:
    """Apply the verdict rules, kept free of I/O so they can be unit-tested.

    invalid     the two scripts do not measure the same thing, or the baseline fails itself
    incorrect   any candidate run printed ok=false (no speedup is reported)
    faster/slower   |mean_b - mean_c| > 2 * sqrt(std_b^2/n + std_c^2/n)  (sample std)
    inconclusive    otherwise: the difference is inside the noise, run again or change more
    """
    out = {
        "baseline": _stats(b),
        "candidate": _stats(c),
        "baseline_all_ok": all(b_ok),
        "candidate_all_ok": all(c_ok),
        "contract_mismatch": mismatch,
    }
    if mismatch:
        out.update(
            verdict="invalid",
            speedup=None,
            reason="baseline and candidate disagree on "
            + ", ".join(mismatch)
            + "; a candidate must hand its function to the baseline's run() and keep "
            "its target, shapes, rotation, derived inputs, dtype, iters, seed, "
            "tolerances or exact mode, edge cases, reference and timing, on the same GPU",
        )
        return out
    if not all(b_ok):
        out.update(
            verdict="invalid",
            speedup=None,
            reason="the baseline failed its own correctness check; fix the target first",
        )
        return out
    if not all(c_ok):
        out.update(
            verdict="incorrect",
            speedup=None,
            reason=f"candidate printed ok=false in {c_ok.count(False)} of {len(c_ok)} runs; "
            "no speedup is reported for incorrect output",
        )
        return out
    n = min(len(b), len(c))
    sb, sc = out["baseline"]["std_ms"], out["candidate"]["std_ms"]
    delta = out["baseline"]["mean_ms"] - out["candidate"]["mean_ms"]
    threshold = 2.0 * math.sqrt(sb**2 / n + sc**2 / n)
    significant = abs(delta) > threshold
    speedup = out["baseline"]["mean_ms"] / out["candidate"]["mean_ms"]
    verdict = ("faster" if delta > 0 else "slower") if significant else "inconclusive"
    out.update(
        speedup=round(speedup, 4),
        delta_ms=round(delta, 5),
        threshold_ms=round(threshold, 5),
        significant=significant,
        verdict=verdict,
        reason=(
            f"candidate mean {out['candidate']['mean_ms']:.4f} ms vs baseline "
            f"{out['baseline']['mean_ms']:.4f} ms; |delta| {abs(delta):.4f} ms "
            f"{'>' if significant else '<='} 2*SE {threshold:.4f} ms (n={n})"
        ),
    )
    return out


@_tool
def verify(  # noqa: PLR0913 -- each parameter is an MCP tool argument
    candidate: str,
    baseline: str,
    *,
    n: int = 7,
    warmup: int = 2,
    args: list[str] | None = None,
    cwd: str | None = None,
    timeout: int = _DEFAULT_TIMEOUT,
) -> dict[str, Any]:
    """Decide whether a candidate script beats the baseline script.

    Both follow the bench contract (print one JSON line with "ms" and "ok"). Runs them
    interleaved (baseline, candidate, baseline, candidate, ...) warmup+n times each, back to
    back on the same card, discards the warmup pairs, and returns mean/std/min for both plus a
    verdict:
    'faster' or 'slower' when |mean_b - mean_c| > 2*sqrt(std_b^2/n + std_c^2/n),
    'inconclusive' otherwise, 'incorrect' if the candidate printed ok=false in any run (then no
    speedup is reported), 'invalid' if the two scripts disagree on target, shape(s), rotation,
    derive/inputs, dtype, iters, seed, rtol/atol, exact, cases, reference, protocol/timing or
    GPU, or the baseline fails its own check. Needs n >= 2. Also records gpu, driver, power
    limit, timestamp and the exact commands. Pass the result to record().
    """
    if n < _MIN_RUNS or warmup < 0:
        return {"error": f"Use n >= {_MIN_RUNS} and warmup >= 0"}
    py = _python_or_error()
    if isinstance(py, dict):
        return py
    b_cmd = [py, baseline, *(args or [])]
    c_cmd = [py, candidate, *(args or [])]
    t0 = time.perf_counter()
    runs: dict[str, list[dict[str, Any]]] = {"baseline": [], "candidate": []}
    for i in range(warmup + n):
        for label, cmd in (("baseline", b_cmd), ("candidate", c_cmd)):
            r = _run_target(cmd, cwd, timeout)
            if "error" in r:
                return {
                    "error": f"{label} failed on run {i}: {r['error']}",
                    "cmd": cmd,
                    "detail": {k: v for k, v in r.items() if k != "error"},
                }
            if i >= warmup:
                runs[label].append(r)
    b_json, c_json = runs["baseline"][0]["json"], runs["candidate"][0]["json"]
    # The candidate must measure the same thing the same way: same inputs, iteration count,
    # seed, correctness bar, and timing protocol (a candidate timed under an older protocol, or
    # checked with looser tolerances, is not comparable, whatever its number says).
    mismatch = [
        k
        for k in (
            "shape",
            "dtype",
            "iters",
            "seed",
            "protocol",
            "timing",
            "target",
            "shapes",
            "rotate",
            "rtol",
            "atol",
            "reference",
            "derive",
            "inputs",
            "exact",
            "cases",
        )
        if k in b_json and b_json.get(k) != c_json.get(k)
    ]
    mismatch.extend(
        k
        for k in ("gpu", "sm", "gpu_uuid")
        if k in b_json and k in c_json and b_json[k] != c_json[k]
    )
    out = _decide(
        [r["ms"] for r in runs["baseline"]],
        [r["ms"] for r in runs["candidate"]],
        [r["ok"] for r in runs["baseline"]],
        [r["ok"] for r in runs["candidate"]],
        mismatch,
    )
    out.update(
        {
            "n": n,
            "warmup": warmup,
            "order": "interleaved baseline/candidate",
            "cmds": {"baseline": b_cmd, "candidate": c_cmd},
            "cwd": cwd,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "wall_s": round(time.perf_counter() - t0, 1),
            "contract": {
                k: b_json.get(k)
                for k in (
                    "shape",
                    "dtype",
                    "iters",
                    "seed",
                    "protocol",
                    "timing",
                    "rotation_k",
                    "rotation_bytes",
                    "l2_bytes",
                    "torch",
                )
                if k in b_json
            },
            # What to pass to roofline(): the target's own traffic floor and nominal flop count.
            "roofline_inputs": {k: b_json.get(k) for k in ("min_bytes", "flops") if k in b_json},
            "candidate_extra": {
                k: v for k, v in c_json.items() if k not in b_json and k not in ("ms", "ok")
            },
            "note": "speedup = this call's baseline mean / candidate mean and moves with the "
            "baseline's run-to-run noise (a few %); to rank hypotheses against each other "
            "compare candidate mean_ms, which is what record() uses for keep",
            **_nvidia_smi_state(b_json.get("gpu"), b_json.get("gpu_uuid")),
            **{k: b_json[k] for k in ("sm", "gpu_uuid") if k in b_json},
        }
    )
    return out


@_tool
def compare_hub(  # noqa: PLR0911, PLR0913 -- MCP tool arguments; each return is an error
    baseline: str,
    *,
    operation: str | None = None,
    n: int = 5,
    warmup: int = 1,
    args: list[str] | None = None,
    cwd: str | None = None,
    timeout: int = _DEFAULT_TIMEOUT,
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
    if n < _MIN_RUNS or warmup < 0:
        return {"error": f"Use n >= {_MIN_RUNS} and warmup >= 0"}

    py = _python_or_error()
    if isinstance(py, dict):
        return py
    check_import = (
        "from importlib.util import find_spec\nraise SystemExit(find_spec('kernels') is None)"
    )
    probe = _run([py, "-c", check_import], cwd=cwd, timeout=timeout)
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
            verification = verify(
                str(script), str(target), n=n, warmup=warmup, args=args, cwd=cwd, timeout=timeout
            )
            attempts.append({"name": name, **spec.provenance(), "verification": verification})

        baseline_trace = torch_trace(str(target), args=args, cwd=cwd, timeout=timeout, warm=True)
        for attempt in attempts:
            if attempt["verification"].get("verdict") in ("faster", "slower", "inconclusive"):
                trace = torch_trace(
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
    spec = gpus.lookup(device)
    rows = gpu_info().get("gpus", []) if uuid is not None and uuid != "" else []
    row = next((r for r in rows if r.get("uuid") == uuid), None)
    measured, calibration = _cached_calibration(row)
    result = {
        "device_peaks": spec.as_dict() if spec else None,
        "sm": sm or (spec.sm if spec else None),
        "estimated_flops_for_profiled_ops": flops_per_call,
    }
    if calibration:
        result["calibration_file"] = str(calibration)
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
        estimate = gpus.roofline(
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


@_tool
def analyze_model(  # noqa: PLR0913 -- each parameter is an MCP tool argument
    script: str,
    *,
    n: int = 20,
    top: int = 10,
    try_compile: bool = False,
    args: list[str] | None = None,
    cwd: str | None = None,
    timeout: int = _DEFAULT_TIMEOUT,
) -> dict[str, Any]:
    """Run a repeatable single-GPU PyTorch inference workload in one interpreter.

    The script exports prepare_profile(), which prepares the model and representative inputs
    and returns a no-arg callable. Reports synchronized call latency, peak Torch VRAM,
    warmed CPU/CUDA hotspots, hardware peaks and compatible Hub kernel leads.
    try_compile adds a correctness check and interleaved timing against torch.compile.
    """
    if n < _MIN_RUNS or top < 1:
        return {"error": f"Use n >= {_MIN_RUNS} and top >= 1"}
    start = time.perf_counter()
    report = _run_torch_worker(
        "analyze", script, top, args=args, cwd=cwd, timeout=timeout, n=n, try_compile=try_compile
    )
    if "error" in report:
        return report

    trace = report["profile"]
    _shorten_profile_names(trace)
    samples = report.pop("samples_ms")
    report["latency"] = {
        **_stats(samples),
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
        _shorten_profile_names(trial["profile"])
        trial["profile"].pop("aten_ops")
        trial["comparison"] = _decide(
            trial.pop("eager_ms"),
            trial.pop("compiled_ms"),
            [True] * n,
            [True] * n,
            [],
        )
    report["time_to_report_s"] = round(time.perf_counter() - start, 3)
    return report


_LEADERBOARD_INTRO = """# Leaderboard

Every row below is generated by the `record()` tool from the JSON logs in `results/<target>/`;
each call rebuilds the whole table from those files, so it can always be reproduced from the
raw data and nobody edits it by hand. Each log is one `verify()` result: baseline and candidate
run interleaved on the stated card, n runs each after warmup, same shape, same dtype, same
power limit, timed by the target's baseline (protocol 3: inputs rotate over buffers larger than
twice the L2, no flush; the `timing` field in each log says so). The Speedup cell is filled
only when the verdict was `faster` (the gap beat 2 * sqrt(std_b^2/n + std_c^2/n) and every
candidate run passed the correctness check); otherwise it says `no gain`, `incorrect` or
`invalid`. Speedup is relative to the baseline script in `examples/`, never to a vendor
library. The log link holds every sample, the exact commands, driver, clock and temperature.

"""
_LEADERBOARD_COLUMNS = (
    "| Target | GPU | Power | Baseline mean ms (n) | Candidate mean ms (n) | Speedup | "
    "What changed | Date | Commit | Who |\n"
    "|--------|-----|-------|----------------------|-----------------------|---------|"
    "--------------|------|--------|-----|\n"
)
_SUPERSEDED_INTRO = """
## Superseded, not counted

Logs kept under `results/<target>/superseded-<reason>/`. They were measured under an earlier
timing protocol and are not comparable with the table above; they stay so nothing disappears.

"""


def _speedup_cell(v: dict[str, Any]) -> str:
    verdict = v.get("verdict")
    if verdict == "faster" and v.get("speedup"):
        return f"{v['speedup']:.2f}x"
    if verdict in ("slower", "inconclusive"):
        return "no gain"
    return str(verdict)  # incorrect / invalid


def _leaderboard_row(payload: dict[str, Any], log_path: Path, base: Path) -> str:
    v = payload["verify"]
    b, c = v["baseline"], v["candidate"]
    power = f"{v['power_limit_w']:.0f} W" if v.get("power_limit_w") else ""
    rel_log = log_path.relative_to(base).as_posix()
    what = " ".join((payload.get("note") or "").replace("|", "/").split())
    what = f"{what} ([log]({rel_log}))" if what else f"[log]({rel_log})"
    stamp = payload.get("recorded_at") or ""
    date = f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}" if len(stamp) >= len("YYYYMMDD") else ""
    return (
        f"| {payload.get('target', '')} | {v.get('gpu') or ''} | {power} | "
        f"{b['mean_ms']:.4f} ({b['n']}) | {c['mean_ms']:.4f} ({c['n']}) | {_speedup_cell(v)} | "
        f"{what} | {date} | {payload.get('commit', '')} | {payload.get('who', '')} |\n"
    )


def _read_record(p: Path) -> dict[str, Any] | None:
    """Return a record() log, or None for any other JSON that happens to live under results/."""
    try:
        d = json.loads(p.read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    v = d.get("verify") if isinstance(d, dict) else None
    if isinstance(v, dict) and "target" in d and {"verdict", "baseline", "candidate"} <= set(v):
        return d
    return None


def _rebuild_leaderboard(base: Path) -> dict[str, Any]:
    """Regenerate LEADERBOARD.md from the record() logs under results/.

    Current rows come from results/<target>/*.json, sorted by target then time;
    results/<target>/superseded-*/*.json are listed separately and not counted.
    """
    current: list[tuple[str, str, str]] = []
    superseded: list[tuple[str, str, str]] = []
    results = base / "results"
    if results.is_dir():
        for tdir in sorted(p for p in results.iterdir() if p.is_dir()):
            for p in sorted(tdir.glob("*.json")):
                d = _read_record(p)
                if d is not None:
                    current.append(
                        (
                            d.get("target", ""),
                            d.get("recorded_at", ""),
                            _leaderboard_row(d, p, base),
                        )
                    )
            for sdir in sorted(p for p in tdir.glob("superseded*") if p.is_dir()):
                reason = sdir.name.removeprefix("superseded").strip("-_ ") or "superseded"
                for p in sorted(sdir.glob("*.json")):
                    d = _read_record(p)
                    if d is not None:
                        superseded.append(
                            (
                                d.get("target", ""),
                                d.get("recorded_at", ""),
                                f"| {reason} " + _leaderboard_row(d, p, base),
                            )
                        )
    text = _LEADERBOARD_INTRO + _LEADERBOARD_COLUMNS + "".join(r for _, _, r in sorted(current))
    if superseded:
        text += (
            _SUPERSEDED_INTRO
            + "| Reason "
            + _LEADERBOARD_COLUMNS.replace("\n|--", "\n|--------|--", 1)
            + "".join(r for _, _, r in sorted(superseded))
        )
    (base / "LEADERBOARD.md").write_text(text)
    return {"rows": len(current), "superseded_rows": len(superseded)}


@_tool
def record(  # noqa: C901, PLR0912, PLR0915 -- one log write and its keep/revert advice
    target: str,
    verify_result: dict[str, Any] | str,
    note: str = "",
    who: str = "",
    cwd: str | None = None,
) -> dict[str, Any]:
    """Write a verify() result to results/<target>/ and regenerate LEADERBOARD.md.

    The log is results/<target>/<timestamp>.json; the table is rebuilt from every log under
    results/, so it is always reproducible from the raw files. The Speedup cell is filled only
    when the verdict is 'faster'; otherwise it says 'no gain', 'incorrect' or 'invalid'. Call it
    after every verify(), win or lose; never edit LEADERBOARD.md by hand. `note` is the one-line
    "what changed"; `who` says honestly who produced the candidate, e.g. 'agent:<model> running
    kernel-speedrun unattended' or 'hand-written by <who> during tool bring-up'.
    """
    if isinstance(verify_result, str):
        try:
            verify_result = json.loads(verify_result)
        except json.JSONDecodeError as e:
            return {"error": f"verify_result is not JSON: {e}"}
    v = verify_result
    if not isinstance(v, dict) or not {"verdict", "baseline", "candidate"} <= set(v):
        return {
            "error": "verify_result must be the object returned by verify() "
            "(it needs verdict, baseline and candidate)"
        }
    base = Path(cwd) if cwd is not None and cwd != "" else Path.cwd()
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", target).strip("_") or "target"
    stamp = time.strftime("%Y%m%d-%H%M%S")
    log_dir = base / "results" / safe
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{stamp}.json"
    for i in range(1, 1000):  # two records in the same second must not overwrite each other
        if not log_path.exists():
            break
        log_path = log_dir / f"{stamp}-{i}.json"
    git = _run(["git", "rev-parse", "--short", "HEAD"], cwd=str(base), timeout=30)
    commit = git["stdout"].strip() if git.get("returncode") == 0 else ""
    # The verdict is relative to the baseline, so once a good candidate exists every later
    # variant is still 'faster'. `keep` therefore compares the candidate mean with the best
    # earlier 'faster' row that has the same `who` (the agent's own rows in this run; the
    # prompt puts the run id in `who`). All comparisons use the same card model and power limit.
    # The all-time best for this target and device is reported too, but
    # its code may belong to another run, so it never drives the advice.
    best_same_who: tuple[float, str] | None = None
    best_all: tuple[float, str] | None = None
    for p in sorted(log_dir.glob("*.json")):
        d = _read_record(p)
        if d is None or d["verify"].get("verdict") != "faster":
            continue
        previous = d["verify"]
        if any(previous.get(key) != v.get(key) for key in ("gpu", "power_limit_w")):
            continue
        if previous.get("sm") and v.get("sm") and previous["sm"] != v["sm"]:
            continue
        c_ms, rel = float(previous["candidate"]["mean_ms"]), p.relative_to(base).as_posix()
        if best_all is None or c_ms < best_all[0]:
            best_all = (c_ms, rel)
        if d.get("who") == who and (best_same_who is None or c_ms < best_same_who[0]):
            best_same_who = (c_ms, rel)
    this_ms = v["candidate"]["mean_ms"]
    improved = v["verdict"] == "faster" and (best_same_who is None or this_ms < best_same_who[0])
    payload = {
        "target": target,
        "note": note,
        "who": who,
        "commit": commit,
        "recorded_at": stamp,
        "verify": v,
    }
    log_path.write_text(json.dumps(payload, indent=1) + "\n")
    counts = _rebuild_leaderboard(base)
    noise = 2.0 * float(v["candidate"].get("std_ms") or 0.0)
    timed = v["verdict"] in ("faster", "inconclusive", "slower")
    equivalent = (
        not improved and timed and best_same_who is not None and this_ms - best_same_who[0] <= noise
    )
    if improved:
        advice = (
            "keep this change: lowest candidate mean among your rows so far "
            "(compare candidate mean_ms between hypotheses, not speedups; the speedup "
            "moves with the baseline's noise)"
        )
    elif equivalent and v["verdict"] == "faster":
        advice = (
            f"same as your best within noise ({this_ms:.4f} vs {best_same_who[0]:.4f} ms, "
            f"2*std {noise:.4f} ms): a re-run or an equivalent change; nothing to revert, "
            "but it does not count as an improvement"
        )
    elif equivalent:
        advice = (
            f"matches your best within noise ({this_ms:.4f} vs {best_same_who[0]:.4f} ms, "
            f"2*std {noise:.4f} ms) but the verdict against the baseline is "
            f"'{v['verdict']}'; nothing to revert. If this is a re-run of the kept code, "
            "the earlier win did not reproduce"
        )
    elif v["verdict"] == "faster" and best_same_who is not None:
        advice = (
            f"revert to your own best ({best_same_who[0]:.4f} ms, {best_same_who[1]}); "
            "this row is faster than the baseline but not better than that"
        )
    else:
        advice = "revert or fix the candidate; this row is not a win"
    return {
        "log": str(log_path),
        "leaderboard": str(base / "LEADERBOARD.md"),
        "row": _leaderboard_row(payload, log_path, base).strip(),
        "verdict": v["verdict"],
        "speedup_cell": _speedup_cell(v),
        "candidate_mean_ms": this_ms,
        "keep": improved,
        "improved_on_best": improved,
        "equivalent_to_best": equivalent,
        "previous_best_candidate_ms": best_same_who[0] if best_same_who else None,
        "previous_best_log": best_same_who[1] if best_same_who else None,
        "previous_best_scope": "rows with the same author, GPU model and power limit",
        "all_time_best_candidate_ms": best_all[0] if best_all else None,
        "all_time_best_log": best_all[1] if best_all else None,
        "all_time_best_note": "For this GPU model and power limit. The log identifies the "
        "candidate command and may belong to another run.",
        "advice": advice,
        **counts,
    }


@_tool
def new_target(  # noqa: PLR0913 -- each parameter is an MCP tool argument
    target: str,
    from_: str,
    shape: str,
    *,
    dtype: str = "bf16",
    extra: list[str] | None = None,
    rotate: list[str] | None = None,
    out_dir: str = ".",
    flops: int | None = None,
    iters: int = 50,
    seed: int = 0,
    rtol: float | None = None,
    atol: float | None = None,
    force: bool = False,
    reference: str | None = None,
    derive: str | None = None,
    inputs: list[str] | str | None = None,
    min_bytes: int | None = None,
    exact: bool = False,
) -> dict[str, Any]:
    """Scaffold a target from the user's own PyTorch function so the loop can run on it.

    Writes <out_dir>/<target>_baseline.py (the function as the baseline plus the Target
    definition: inputs, seed, fp32 reference, dtype-default tolerances, rotation, timer),
    <out_dir>/<target>_candidate.py (the file to edit; starts as the baseline) and the vendored
    _hotkernel_contract.py (protocol 3) they import, so they run in HOTKERNEL_PYTHON without
    hotkernel installed there. from_: 'torch.nn.functional:gelu' or './mykernels.py:fused';
    shape: the primary input x, e.g. '4096x8192'; extra: more inputs in call order like
    ['w:8192', 'b:8192'] (random tensors of the same dtype); rotate: inputs that stream through
    memory (default ['x']); flops: nominal flops per call for roofline(); reference: a different
    'module:function' to run in fp32 as the reference when the baseline cannot run in fp32
    (a backend-forced SDPA call, a bf16-only library kernel). For inputs randn cannot draw (a
    quantized weight): derive: a 'module:function' from the dict of raw random tensors to the
    dict of tensors the call takes, in call order; inputs: the names it returns, e.g.
    ['x', 'w_q', 'scales'] or 'x,w_q,scales', which become the candidate's signature; reference
    is then required and gets the derived inputs as they are (it must do its own fp32 math);
    min_bytes: the bytes one call must read (one weight layout), which sizes the rotation K.
    exact: require bit-for-bit equality with the reference instead of tolerances.
    Same as the CLI `hotkernel new`. Then bench() the baseline and verify() the blank candidate
    (expect 'inconclusive') before changing anything.
    """
    return newtarget.new_target(
        target,
        from_,
        shape,
        dtype=dtype,
        extra=extra,
        rotate=rotate,
        out_dir=out_dir,
        flops=flops,
        iters=iters,
        seed=seed,
        rtol=rtol,
        atol=atol,
        force=force,
        reference=reference,
        derive=derive,
        inputs=inputs,
        min_bytes=min_bytes,
        exact=exact,
    )


def main() -> None:
    """Start the MCP server over stdio or dispatch a HotKernel CLI subcommand."""
    argv = sys.argv[1:]
    if argv[:1] == ["new"]:
        sys.exit(newtarget.main(argv[1:]))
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
