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
import functools
import io
import json
import math
import os
import re
import sqlite3
import statistics
import sys
import tempfile
import time
from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING, Any

from hotkernel import __version__
from hotkernel.device import calibration, info, specs
from hotkernel.device.calibration import calibrate
from hotkernel.device.info import gpu_info
from hotkernel.measurement import timing, verdict
from hotkernel.measurement.leaderboard import record
from hotkernel.measurement.timing import bench, verify
from hotkernel.roofline import floors
from hotkernel.roofline.tool import roofline
from hotkernel.runtime import interpreter, parsing, process, toolchain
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


def _shorten_profile_names(trace: dict[str, Any]) -> None:
    for entry in trace.get("kernels", []):
        entry["short_name"] = _short_kernel_name(entry["name"])
        entry["name"] = entry["name"][:160]


def torch_trace(  # noqa: PLR0913 -- each parameter is an MCP tool argument
    script: str,
    *,
    top: int = 15,
    args: list[str] | None = None,
    cwd: str | None = None,
    timeout: int = process.DEFAULT_TIMEOUT,
    warm: bool = False,
) -> dict[str, Any]:
    """Report CUDA kernels and PyTorch ops by device time in the user's interpreter.

    With warm=True, profile eight calls after setup and warmup. The script exports
    prepare_profile() returning a no-arg callable, or TARGET and baseline_fn, profile_fn,
    or a function named after the file. The default profiles the full script.
    """
    out = interpreter.run_torch_worker(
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


def profile(  # noqa: C901, PLR0911, PLR0912, PLR0913 -- two linear tool flows, one per profiler
    cmd: list[str],
    *,
    tool: str = "nsys",
    out_dir: str = "results/profiles",
    cwd: str | None = None,
    timeout: int = process.DEFAULT_TIMEOUT,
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
        py = interpreter.python_or_error()  # the interpreter that has the user's torch, not PATH's
        if isinstance(py, dict):
            return py
        runner = [str(interpreter.SCRIPT_RUNNER)] if cmd[1:2] and cmd[1].endswith(".py") else []
        cmd = [py, *runner, *cmd[1:]]  # see script_runner.py for why a script goes through it
    base = Path(cwd) if cwd is not None and cwd != "" else Path.cwd()
    out = Path(out_dir) if Path(out_dir).is_absolute() else base / out_dir
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S") + "-" + os.urandom(6).hex()
    if tool == "nsys":
        exe = toolchain.which_or_error("nsys")
        if isinstance(exe, dict):
            return exe
        rep = str(out / f"nsys-{stamp}")
        r = process.run_gpu(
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
        stats = process.run(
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
        exe = toolchain.which_or_error("ncu")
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
        r = process.run_gpu([*ncu_cmd, *cmd], cwd=cwd, timeout=timeout)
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
        imp = process.run(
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
            "time_pct": parsing.num(r.get("Time (%)")) or 0.0,
            "total_ns": parsing.num(r.get("Total Time (ns)")) or 0.0,
            "calls": int(parsing.num(r.get("Instances")) or 0),
            "avg_ns": parsing.num(r.get("Avg (ns)")) or 0.0,
        }
        for key, col in (
            ("med_ns", "Med (ns)"),
            ("min_ns", "Min (ns)"),
            ("max_ns", "Max (ns)"),
            ("std_ns", "StdDev (ns)"),
        ):
            v = parsing.num(r.get(col))
            if v is not None:
                row[key] = v
        out.append(row)
    total_ns = sum(parsing.num(r.get("Total Time (ns)")) or 0.0 for r in rows)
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
        val = parsing.num(r.get("Metric Value"))
        rule = (r.get("Rule Name") or "").strip()
        if rule and not mname:  # ncu's own advice rows: keep them, agents find them useful
            k.setdefault("hints", []).append(
                {
                    "rule": rule,
                    "type": r.get("Rule Type"),
                    "estimated_speedup_pct": parsing.num(r.get("Estimated Speedup")),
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
        exe = toolchain.which_or_error("cuobjdump")
        if isinstance(exe, dict):
            return exe
        flag = "-sass" if level == "sass" else "-ptx"
        # SASS for a real kernel is hundreds of KB; keep all of it, max_lines trims below.
        r = process.run([exe, flag, str(path)], max_out=50_000_000)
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
    _shorten_profile_names(trace)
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
        _shorten_profile_names(trial["profile"])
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
