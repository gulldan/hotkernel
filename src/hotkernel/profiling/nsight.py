"""Run a command under Nsight Systems or Nsight Compute and parse what it wrote."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

from hotkernel.profiling import reports, transfers
from hotkernel.runtime import interpreter, process, toolchain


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
    when the kernel's input was written just before. Neither is a steady stream, and ncu also
    locks the clocks (--clock-control: base before Nsight Compute 2026.1, boost from 2026.1):
    compare times with verify().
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
        parsed = reports.top_kernels(csv_path, 10)
        return {
            "tool": "nsys",
            "nsys": exe,
            "report": rep + ".nsys-rep",
            "summary_csv": csv_path,
            "profile_wall_s": r["wall_s"],
            "top": parsed.get("kernels"),
            "n_kernels_total": parsed.get("n_kernels_total"),
            "total_gpu_time_ns": parsed.get("total_gpu_time_ns"),
            "memory_transfers": transfers.memory_transfers(rep + ".sqlite"),
            "note": "kernel times include the whole script (setup, reference, correctness "
            "check, warmup) as well as the timed calls. The target times itself "
            "under protocol 4 (rotated buffers, no L2 flush), so the timed kernel's "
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
                    "linux": "From driver R610, give your user read access to the "
                    "/dev/nvidia-caps profiler nodes (profiler-device, profiler-context); from "
                    "R565, CAP_PERFMON also grants access. The legacy route, options nvidia "
                    "NVreg_RestrictProfilingToAdminUsers=0 in a .conf under /etc/modprobe.d, "
                    "then rebuild the initrd if needed and reboot, will be removed. Or run ncu "
                    "as root.",
                    "docs": "https://developer.nvidia.com/nvidia-development-tools-solutions-"
                    "err_nvgpuctrperm-permission-issue-performance-counters",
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
        parsed = reports.top_kernels(csv_path, 10, tool="ncu")
        return {
            "tool": "ncu",
            "report": report,
            "details_csv": csv_path,
            "top": parsed.get("kernels"),
            "parse_error": parsed.get("error"),
            "note": "ncu replays each kernel, by default flushes the caches before every "
            "pass and locks the clocks (--clock-control: base before Nsight Compute 2026.1, "
            "boost from 2026.1), so duration_us here is not comparable with bench()/verify() "
            "(protocol 4: rotated buffers, no flush, clocks as they run); use ncu for "
            "throughput %, occupancy and registers, verify() for time",
        }
    return {"error": f"unknown tool '{tool}', use 'nsys' or 'ncu'"}


def _ncu_report(rep: str) -> str | None:
    """Return the report `ncu -o rep` wrote: .ncu-rep, or .ncu-repz (Nsight Compute 2025.4)."""
    return next((rep + ext for ext in (".ncu-rep", ".ncu-repz") if Path(rep + ext).exists()), None)
