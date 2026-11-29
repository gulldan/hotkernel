"""Run a command under Nsight Systems or Nsight Compute and parse what it wrote."""

from __future__ import annotations

import os
import re
import sys
import time
from pathlib import Path
from typing import Any

from hotkernel.device import calibration, info
from hotkernel.profiling import reports, transfers
from hotkernel.runtime import interpreter, parsing, process, toolchain

TIMED_RANGE = "hotkernel:timed"  # the NVTX range a hotkernel target opens around its timed loop

# The sections behind Compute Triage decisions 1-5: launch, occupancy, issue, warp stalls,
# pipes and memory tables, named one by one rather than added to a --set.
_TRIAGE_SECTIONS = (
    "SpeedOfLight",
    "LaunchStats",
    "Occupancy",
    "WarpStateStats",
    "SchedulerStats",
    "MemoryWorkloadAnalysis_Tables",
    "ComputeWorkloadAnalysis",
)
# What Triage reads beyond those sections. DRAM bytes go by either name, or by none on a device
# without DRAM counters; profile() requests only the names this device's ncu lists, because
# ncu aborts the whole profile on a metric it cannot find.
_TRIAGE_METRICS = (
    "dram__bytes_read.sum",
    "dram__bytes_write.sum",
    "dram__bytes_op_read.sum",
    "dram__bytes_op_write.sum",
    "lts__t_sector_hit_rate.pct",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
    "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum",
    "l1tex__data_pipe_lsu_wavefronts_mem_shared.sum",
    "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum",
    "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum",
    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
)
_DEVICE_CHIP = re.compile(r"^Device .+ \((\w+)\)\s*$", re.MULTILINE)
_METRIC_NAME = re.compile(r"^(\w+__\w+)\s", re.MULTILINE)
_OFFERED: dict[tuple[str, str], frozenset[str]] = {}
_MISSING_METRIC = "Failed to find metric"  # ncu 2025.3.1 to 2026.4; it then profiles nothing
_PAGES = {
    "details": ("--page", "details"),
    "raw": ("--page", "raw", "--print-units", "base"),  # raw scales units even with --csv
    "source": ("--page", "source", "--print-source", "sass"),
    "lines": ("--page", "source", "--print-source", "cuda,sass"),
}
_NSYS_NOTE = (
    "top covers the whole script: setup, reference, correctness check, warmup and the timed "
    "calls. timed, when the target opened the hotkernel:timed NVTX range, holds only the kernels "
    "launched inside it, the timed loop: their per-call avg_ns should match bench()/verify() "
    "(rotated buffers, no L2 flush), which are the numbers that count. "
    "nsys_cuda_graph_trace='node' lists the kernels inside CUDA Graphs one by one; nsys warns "
    "this may cause significant runtime overhead. 'graph' is the cheap view, in which kernels "
    "launched by a graph are missing from top"
)
_NCU_NOTE = (
    "ncu replays each kernel, serializes launches and by default flushes the caches before "
    "every pass (ncu_cache_control='none' keeps them). ncu_clock_control='none' leaves the "
    "clocks as they run, as verify() does; 'base' or 'boost' (Nsight Compute 2025.4+) lock them, "
    "ncu's own default (base before 2026.1, boost from 2026.1). duration_us is still ncu's: "
    "verify() decides time, ncu says why. memory_share_measured_pct divides min_bytes by that "
    "replayed duration_us; above 100% means part of min_bytes stayed in L2 during the replay "
    "(writes not yet written back when the kernel ended, or warm data with "
    "ncu_cache_control='none'). verify()'s share_of_measured_gbs is the steady-state number"
)


def profile(  # noqa: PLR0913 -- one keyword per profiler option the agent may set
    cmd: list[str],
    *,
    tool: str = "nsys",
    out_dir: str = "results/profiles",
    cwd: str | None = None,
    timeout: int = process.DEFAULT_TIMEOUT,
    ncu_kernel_regex: str = "",
    ncu_launch_count: int = 20,
    ncu_cache_control: str = "all",
    ncu_clock_control: str = "none",
    ncu_triage: bool = False,
    ncu_source: bool = False,
    nsys_cuda_graph_trace: str = "node",
) -> dict[str, Any]:
    """Run a command under Nsight Systems or Nsight Compute and summarize its kernels.

    tool='nsys': per-kernel GPU time. `top` covers the whole script; `timed` only the kernels
    launched inside the target's hotkernel:timed NVTX range, the timed loop.
    nsys_cuda_graph_trace='node' (default) counts the kernels inside CUDA Graphs, at some
    tracing overhead; 'graph' is cheaper and hides them.

    tool='ncu': per-launch metrics, slow, so aim it with ncu_kernel_regex. By default --set
    basic: duration, SM/memory throughput %, occupancy, registers, a bound_hint and ncu's own
    rule hints. ncu_triage=True collects what NVIDIA's Compute Triage Guide reads and returns
    per launch the top 3 warp stalls, issue active %, DRAM bytes and traffic_ratio (DRAM bytes
    / the target's min_bytes), L2 hit rate, sectors per request, bank conflict share,
    local-memory sectors, tensor pipe %, the occupancy limiter, waves_per_sm and the triage
    decision with NVIDIA's thresholds. It requests only the metrics this device's ncu offers;
    metrics_absent lists the rest (DRAM bytes, on a device without DRAM counters). ncu_source=True
    (implies ncu_triage) adds the 10 SASS instructions with the most stall samples, their stall
    reason and source line (kernels built with -lineinfo; Triton keeps line info).
    Both modes give each launch memory_share_measured_pct: the target's min_bytes over ncu's
    duration_us, in % of calibrate()'s measured bandwidth (memory_share_source says how, or why
    it is unknown). Where ncu has no DRAM metrics, its memory % covers only L1 and L2, so this
    share decides bound_hint and the triage instead, and neither says latency without it.
    ncu_clock_control: 'none' (default) leaves the clocks as they run, as verify() does, so
    durations compare with nsys and verify(); 'base' or 'boost' (Nsight Compute 2025.4+) lock
    them, ncu's own default.
    ncu_cache_control: 'all' (ncu's default) flushes the caches before every replay pass, a
    cold-cache view; 'none' leaves them as the previous pass did, a warm-L2 view. Compare
    times with verify().
    """
    for name, value, allowed in (
        ("tool", tool, ("nsys", "ncu")),
        ("ncu_cache_control", ncu_cache_control, ("all", "none")),
        ("ncu_clock_control", ncu_clock_control, ("none", "base", "boost")),
        ("nsys_cuda_graph_trace", nsys_cuda_graph_trace, ("node", "graph")),
    ):
        if value not in allowed:
            return {"error": f"{name} must be {' or '.join(map(repr, allowed))}, got {value!r}"}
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
    exe = toolchain.which_or_error(tool)
    if isinstance(exe, dict):
        return exe
    rep = str(out / f"{tool}-{time.strftime('%Y%m%d-%H%M%S')}-{os.urandom(6).hex()}")
    if tool == "nsys":
        nsys_cmd = [
            exe,
            "profile",
            "--trace=cuda,nvtx",
            "--sample=none",
            "--cpuctxsw=none",
            f"--cuda-graph-trace={nsys_cuda_graph_trace}",
            "-o",
            rep,
            "--force-overwrite",
            "true",
        ]
        return _nsys([*nsys_cmd, *cmd], rep, cwd, timeout)
    pages = ("raw", "source") if ncu_source else ("raw",) if ncu_triage else ("details",)
    collect = ["--set", "basic"]
    if pages != ("details",):
        sections = (*_TRIAGE_SECTIONS, *(("SourceCounters",) if ncu_source else ()))
        collect = [*(a for s in sections for a in ("--section", s))]
        offered = _offered_metrics(exe)  # base names: the part before the first "."
        metrics = [m for m in _TRIAGE_METRICS if offered is None or m.split(".")[0] in offered]
        collect += ["--metrics", ",".join(metrics)] if metrics else []
        collect += ["--import-source", "yes"] if ncu_source else []
    ncu_cmd = [
        exe,
        *collect,
        "--launch-count",
        str(ncu_launch_count),
        "--cache-control",
        ncu_cache_control,
        "--clock-control",
        ncu_clock_control,
        "-o",
        rep,
        "--force-overwrite",
    ]
    if ncu_kernel_regex:
        ncu_cmd += ["--kernel-name", f"regex:{ncu_kernel_regex}"]
    return _ncu([*ncu_cmd, *cmd], rep, pages, cwd, timeout)


def _nsys(nsys_cmd: list[str], rep: str, cwd: str | None, timeout: int) -> dict[str, Any]:
    exe = nsys_cmd[0]
    r = process.run_gpu(nsys_cmd, cwd=cwd, timeout=timeout)
    if "error" in r or r["returncode"] != 0:
        return {"error": "nsys profile failed", "detail": r}
    # --output <base> makes nsys write <base>_<report>.csv itself, so a long kernel list is
    # never cut by the stdout tail we keep.
    stats = process.run(
        [
            exe,
            "stats",
            "--report",
            "cuda_gpu_kern_sum",
            "--report",
            "nvtx_kern_sum",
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
    out = {
        "tool": "nsys",
        "nsys": exe,
        "report": rep + ".nsys-rep",
        "summary_csv": csv_path,
        "profile_wall_s": r["wall_s"],
        "top": parsed.get("kernels"),
        "n_kernels_total": parsed.get("n_kernels_total"),
        "total_gpu_time_ns": parsed.get("total_gpu_time_ns"),
        "memory_transfers": transfers.memory_transfers(rep + ".sqlite"),
        "note": _NSYS_NOTE,
    }
    timed = reports.timed_kernels(rep + "_nvtx_kern_sum.csv", 10, TIMED_RANGE)
    if timed is not None:
        out["timed"] = timed
    return out


def _ncu(
    ncu_cmd: list[str], rep: str, pages: tuple[str, ...], cwd: str | None, timeout: int
) -> dict[str, Any]:
    exe = ncu_cmd[0]
    version = re.search(r"Version (\S+)", process.run([exe, "--version"]).get("stdout", ""))
    ncu_version = version[1] if version else None
    r = process.run_gpu(ncu_cmd, cwd=cwd, timeout=timeout)
    ours = ncu_cmd[: ncu_cmd.index("-o")]
    if "--metrics" in ours and _MISSING_METRIC in r.get("stdout", "") + r.get("stderr", ""):
        i = ours.index("--metrics")  # the device query could not tell: once more, sections only
        r = process.run_gpu([*ncu_cmd[:i], *ncu_cmd[i + 2 :]], cwd=cwd, timeout=timeout)
    if "error" in r:
        return r
    if "ERR_NVGPUCTRPERM" in (r["stdout"] + r["stderr"]):
        return {
            "error": "ncu ran but the driver refused GPU performance-counter access "
            "(ERR_NVGPUCTRPERM). This is a one-time driver setting, not a hotkernel bug.",
            "fix": {
                "linux": "From driver R610, write 'DeviceFileModify: 0' into "
                "/proc/driver/nvidia/capabilities/{profiler-device,profiler-context,trace-device} "
                "(otherwise nvidia-modprobe resets the node mode when CUDA starts), then give "
                "your user read access to their /dev/nvidia-caps nodes "
                "(setfacl -m u:<user>:r,m::r). "
                "From R565, CAP_PERFMON is meant to grant access too. The legacy route, "
                "options nvidia "
                "NVreg_RestrictProfilingToAdminUsers=0 in a .conf under /etc/modprobe.d, "
                "then rebuild the initrd if needed and reboot, will be removed. Or run ncu "
                "as root.",
                "docs": "https://developer.nvidia.com/nvidia-development-tools-solutions-"
                "err_nvgpuctrperm-permission-issue-performance-counters",
            },
            "fallback": "profile(tool='nsys') and torch_trace work without this permission.",
            "ncu_version": ncu_version,
            "detail": r,
        }
    report = _ncu_report(rep)
    if r["returncode"] != 0 or report is None:
        return {"error": "ncu failed", "detail": r}
    page = pages[0]
    csv_path = f"{rep}.{page}.csv"
    failed = _ncu_import(exe, report, csv_path, page, timeout)
    if failed is not None:
        return {"error": "ncu --import failed", "detail": failed, "report": report}
    target = parsing.last_json_line(r["stdout"]) or {}
    stated = target.get("min_bytes")
    min_bytes = float(stated) if isinstance(stated, int | float) else None
    gbs = None
    if min_bytes is not None:
        gbs = calibration.measured_gbs(info.pick(info.gpu_readings(), target), target)
    parse = reports.ncu_raw_kernels if page == "raw" else reports.ncu_details_kernels
    parsed = parse(csv_path, 10, min_bytes, gbs)
    out = {
        "tool": "ncu",
        "ncu_version": ncu_version,
        "report": report,
        f"{page}_csv": csv_path,
        "top": parsed.get("kernels"),
        "parse_error": parsed.get("error"),
        "note": _NCU_NOTE,
    }
    if page == "raw":
        ran = r["cmd"][: r["cmd"].index("-o")]
        asked = ran[ran.index("--metrics") + 1].split(",") if "--metrics" in ran else []
        out["metrics_absent"] = [m for m in _TRIAGE_METRICS if m not in asked]
    if "source" in pages:
        sass_csv, lines_csv = f"{rep}.source.csv", f"{rep}.lines.csv"
        failed = _ncu_import(exe, report, sass_csv, "source", timeout)
        if failed is not None:
            out["source_error"] = failed
            return out
        _ncu_import(exe, report, lines_csv, "lines", timeout)  # no line info: no line names
        out["source_csv"] = sass_csv
        out["hot_instructions"] = reports.hot_instructions(sass_csv, lines_csv)
    return out


def _offered_metrics(exe: str) -> frozenset[str] | None:
    """Return the metric base names this ncu offers on every device here, or None if unknown.

    Neither query needs counter permission or runs on the GPU: `--query-metrics-collection
    device` names each device's chip, `--query-metrics --chips` lists that chip's metrics.
    The lists are cached per ncu binary and chip.
    """
    devices = process.run([exe, "--query-metrics-collection", "device"], max_out=sys.maxsize)
    chips = set(_DEVICE_CHIP.findall(devices.get("stdout", "")))
    for chip in chips - {c for e, c in _OFFERED if e == exe}:
        listed = process.run([exe, "--query-metrics", "--chips", chip.lower()], max_out=sys.maxsize)
        names = frozenset(_METRIC_NAME.findall(listed.get("stdout", "")))
        if not names:
            return None
        _OFFERED[exe, chip] = names
    offered = [_OFFERED[exe, c] for c in chips]
    return offered[0].intersection(*offered[1:]) if offered else None


def _ncu_import(
    exe: str, report: str, csv_path: str, page: str, timeout: int
) -> dict[str, Any] | None:
    """Write one page of a saved report as CSV to csv_path; return the failed run, or None.

    --log-file makes ncu write the CSV itself; a details page is one row per metric per launch
    (hundreds of KB for a few launches) and would not survive the stdout tail.
    """
    imp = process.run(
        [exe, "--import", report, "--csv", *_PAGES[page], "--log-file", csv_path], timeout=timeout
    )
    if "error" in imp or imp["returncode"] != 0 or not Path(csv_path).exists():
        return imp
    return None


def _ncu_report(rep: str) -> str | None:
    """Return the report `ncu -o rep` wrote: .ncu-rep, or .ncu-repz (Nsight Compute 2025.4)."""
    return next((rep + ext for ext in (".ncu-rep", ".ncu-repz") if Path(rep + ext).exists()), None)
