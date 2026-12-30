"""Profiling: Nsight report parsing, ncu runs, script launching, copies and disassembly."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import struct
import sys
import tempfile
import types
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from hotkernel.device import calibration, info
from hotkernel.profiling import disasm as disasm_module
from hotkernel.profiling import nsight
from hotkernel.profiling.disasm import disasm, sass_summary
from hotkernel.profiling.reports import short_kernel_name, top_kernels
from hotkernel.profiling.transfers import memory_transfers
from hotkernel.runtime import interpreter, process, toolchain

# Shape of `ncu --import <rep> --csv --page details` (Nsight Compute 2026.2.1): one row per
# (launch, metric), plus rule rows with an empty metric name.
_NCU_HEADER = (
    '"ID","Process ID","Process Name","Host Name","Kernel Name","Context","Stream",'
    '"Block Size","Grid Size","Device","CC","Section Name","Metric Name","Metric Unit",'
    '"Metric Value","Rule Name","Rule Type","Rule Description","Estimated Speedup Type",'
    '"Estimated Speedup"'
)


def _ncu_row(  # noqa: PLR0913, PLR0917 -- one argument per CSV column
    lid: str,
    name: str,
    section: str,
    metric: str,
    unit: str,
    value: str,
    rule: tuple[str, str, str, str] = ("", "", "", ""),
) -> str:
    return (
        f'"{lid}","4242","python","127.0.0.1","{name}","1","7","(1024, 1, 1)","(4096, 1, 1)",'
        f'"0","12.0","{section}","{metric}","{unit}","{value}","{rule[0]}","{rule[1]}",'
        f'"{rule[2]}","local","{rule[3]}"'
    )


NCU_FIXTURE = (
    "\n".join(
        [
            "==PROF== some free text ncu may print before the table",
            _NCU_HEADER,
            _ncu_row(
                "0",
                "rmsnorm_fwd_kernel",
                "GPU Speed Of Light Throughput",
                "DRAM Throughput",
                "%",
                "78.12",
            ),
            _ncu_row(
                "0",
                "rmsnorm_fwd_kernel",
                "GPU Speed Of Light Throughput",
                "Duration",
                "us",
                "95.30",
            ),
            _ncu_row(
                "0",
                "rmsnorm_fwd_kernel",
                "GPU Speed Of Light Throughput",
                "Compute (SM) Throughput",
                "%",
                "22.50",
            ),
            _ncu_row("0", "rmsnorm_fwd_kernel", "Occupancy", "Achieved Occupancy", "%", "61.20"),
            _ncu_row(
                "0",
                "rmsnorm_fwd_kernel",
                "Launch Statistics",
                "Registers Per Thread",
                "register/thread",
                "32",
            ),
            _ncu_row(
                "0",
                "rmsnorm_fwd_kernel",
                "Occupancy",
                "",
                "",
                "",
                (
                    "AchievedOccupancy",
                    "OPT",
                    "The difference between theoretical and achieved occupancy ...",
                    "14.25",
                ),
            ),
            _ncu_row(
                "1",
                "void at::native::elementwise_kernel<(int)128, (int)4, ...>(int, T3)",
                "GPU Speed Of Light Throughput",
                "Duration",
                "nsecond",
                "1,234.50",
            ),
            _ncu_row(
                "1",
                "void at::native::elementwise_kernel<(int)128, (int)4, ...>(int, T3)",
                "GPU Speed Of Light Throughput",
                "DRAM Throughput",
                "%",
                "12.00",
            ),
            _ncu_row(
                "1",
                "void at::native::elementwise_kernel<(int)128, (int)4, ...>(int, T3)",
                "GPU Speed Of Light Throughput",
                "Compute (SM) Throughput",
                "%",
                "9.00",
            ),
        ]
    )
    + "\n"
)


def test_ncu_details_parse(tmp_path: Path) -> None:
    p = tmp_path / "ncu.details.csv"
    p.write_text(NCU_FIXTURE)
    out = top_kernels(str(p), 10, tool="ncu")
    assert "error" not in out, out
    assert out["n_launches"] == 2
    first, second = out["kernels"]
    assert first["name"] == "rmsnorm_fwd_kernel"
    assert first["short_name"] == "rmsnorm_fwd_kernel"
    assert first["duration_us"] == 95.3
    assert first["metrics"]["dram_throughput_pct"] == 78.12
    assert first["metrics"]["sm_throughput_pct"] == 22.5
    assert first["metrics"]["achieved_occupancy_pct"] == 61.2
    assert first["metrics"]["registers_per_thread"] == 32
    assert first["bound_hint"] == "memory"
    assert first["hints"][0]["rule"] == "AchievedOccupancy"
    assert first["hints"][0]["estimated_speedup_pct"] == 14.25
    assert second["short_name"] == "elementwise_kernel"
    assert second["duration_us"] == pytest.approx(1.2345)  # "1,234.50" nsecond
    assert second["bound_hint"].startswith("latency")


@pytest.mark.parametrize(
    ("throughput", "hint"),
    [
        # (DRAM, SM, L1, L2) throughput %: the SOLBottleneck rule of ncu's SpeedOfLight.py
        (
            ("25.11", "34.12", "39.23", "80.01"),
            "memory (L2 80%), close to the limit (>= 80% of peak)",
        ),
        (
            ("20.00", "41.00", "91.60", "30.00"),
            "memory (L1 92%), close to the limit (>= 80% of peak)",
        ),
        (("85.00", "30.00", "40.00", "70.00"), "memory, close to the limit (>= 80% of peak)"),
        (("20.00", "88.00", "70.00", "40.00"), "compute, close to the limit (>= 80% of peak)"),
        (("70.00", "40.00", "30.00", "20.00"), "memory"),
        (("20.00", "75.00", "30.00", "64.00"), "compute"),
        (("20.00", "30.00", "40.00", "65.00"), "memory (L2 65%)"),
        (
            ("65.00", "70.00", "30.00", "20.00"),
            "balanced (memory 65% and SM 70%, within 10 points)",
        ),
        (
            ("55.00", "62.00", "30.00", "20.00"),
            "balanced (memory 55% and SM 62%, within 10 points)",
        ),
        (("20.00", "30.00", "40.00", "50.00"), "latency (neither memory nor SM above 60% of peak)"),
    ],
)
def test_ncu_bound_hint_names_the_busiest_unit(
    tmp_path: Path, throughput: tuple[str, str, str, str], hint: str
) -> None:
    metrics = ("DRAM Throughput", "Compute (SM) Throughput", "L1/TEX Cache Throughput")
    rows = [("Duration", "us", "12.70")] + [
        (metric, "%", value)
        for metric, value in zip((*metrics, "L2 Cache Throughput"), throughput, strict=True)
    ]
    p = tmp_path / "ncu.details.csv"
    sol = "GPU Speed Of Light Throughput"
    p.write_text("\n".join([_NCU_HEADER, *(_ncu_row("0", "k", sol, *r) for r in rows)]) + "\n")
    (kernel,) = top_kernels(str(p), 10, tool="ncu")["kernels"]
    assert kernel["bound_hint"] == hint


def test_ncu_bound_hint_without_a_dram_unit(tmp_path: Path) -> None:
    sol = "GPU Speed Of Light Throughput"
    rows = [("Compute (SM) Throughput", "%", "30.00"), ("L2 Cache Throughput", "%", "70.00")]
    p = tmp_path / "ncu.details.csv"
    p.write_text("\n".join([_NCU_HEADER, *(_ncu_row("0", "k", sol, *r) for r in rows)]) + "\n")
    (kernel,) = top_kernels(str(p), 10, tool="ncu")["kernels"]
    assert kernel["bound_hint"] == "memory (L2 70%)"  # GPUs such as GB10 report no DRAM unit


def test_ncu_details_missing_header(tmp_path: Path) -> None:
    p = tmp_path / "junk.csv"
    p.write_text("nothing,here\n1,2\n")
    assert "error" in top_kernels(str(p), 5, tool="ncu")


# Raw page as `ncu --import <rep> --csv --page raw --print-units base` writes it: a header of
# exact metric names, a units row, one row per launch. Launch 0 is 60 columns of NVIDIA's own
# sharedBankConflicts sample report (transposeCoalesced, RTX A4500); launch 1 is made up, with
# the dram__bytes_op_* names RTX 50 GPUs use and the bytes-per-sector column newer ncu collects.
_RAW = Path(__file__).parent / "fixtures" / "ncu_raw.csv"
_TRANSPOSE_MIN_BYTES = 2 * 8192 * 8192 * 4  # an 8192x8192 fp32 transpose reads and writes it once


def test_ncu_raw_page_gives_the_compute_triage(tmp_path: Path) -> None:
    out = nsight.reports.ncu_raw_kernels(str(_RAW), 10, _TRANSPOSE_MIN_BYTES)
    assert out["n_launches"] == 2
    transpose, gather = out["kernels"]  # longest first
    assert (transpose["short_name"], transpose["duration_us"]) == ("transposeCoalesced", 1420.832)
    assert transpose["sm_frequency_mhz"] == 1050
    m = transpose["metrics"]
    assert (m["dram_bytes"], m["traffic_ratio"]) == (268457472 + 265940992, 1.0)
    assert (m["l2_hit_rate_pct"], m["sectors_per_request"], m["bank_conflict_pct"]) == (
        50.04,
        4.0,
        92.0,
    )
    assert (m["local_sectors"], m["tensor_pipe_pct"], m["issue_active_pct"]) == (0, 0, 7.09)
    assert [s["reason"] for s in transpose["top_stalls"]] == [
        "mio_throttle",
        "long_scoreboard",
        "barrier",
    ]  # selected and not_selected are issue states, not stalls
    assert transpose["top_stalls"][0]["share_pct"] == 53.8
    assert transpose["occupancy_limiter"] == "warps (6 blocks per SM)"
    assert transpose["bound_hint"] == "memory (L1 90%), close to the limit (>= 80% of peak)"
    triage = transpose["triage"]
    assert triage["decision"] == "5"  # memory at 90%, but bank conflicts are a fix, not a limit
    assert "2: SM 23% vs memory 90%: memory-heavy, >= 80%: near the limit" in triage["checks"]
    assert any(c.startswith("5: bank conflicts are 92%") for c in triage["checks"])
    assert any(c.startswith("3: mio_throttle is 54% of stall cycles") for c in triage["checks"])

    g = gather["metrics"]
    assert (g["dram_bytes"], g["load_bytes_per_sector"], g["local_sectors"]) == (
        10485760,
        8.0,
        8192,
    )
    assert "bank_conflict_pct" not in g  # no shared-memory wavefronts at all
    assert gather["occupancy_limiter"] == "registers (5 blocks per SM)"
    assert gather["triage"]["decision"] == "3"
    checks = "\n".join(gather["triage"]["checks"])
    for expected in (
        "1: waves_per_sm 0.24 < 1: partial resident wave, SM coverage unknown",
        "2: SM 12% vs memory 21%: both < 60%: latency-limited",
        "2: issue active 6% < 20%",
        "3: theoretical occupancy 50%, limited by registers",
        "5: global loads use 8.0 of 32 bytes per sector",
        "5: 8192 local-memory sectors",
    ):
        assert expected in checks
    assert "sectors per global load request" not in checks  # bytes per sector decides instead
    assert gather["bound_hint"].startswith("latency")
    tight = nsight.reports.ncu_raw_kernels(str(_RAW), 10, 4 * 1024 * 1024)["kernels"][1]
    assert tight["metrics"]["traffic_ratio"] == 2.5
    assert "5: DRAM moved 2.5x min_bytes" in "\n".join(tight["triage"]["checks"])
    saved = top_kernels(str(_RAW), 1, tool="ncu")  # a raw CSV re-read: no min_bytes there
    assert [k["short_name"] for k in saved["kernels"]] == ["transposeCoalesced"]
    assert "traffic_ratio" not in saved["kernels"][0]["metrics"]
    bare = tmp_path / "no_dram.csv"  # a GPU without DRAM counters (GB10): no bytes, no ratio
    bare.write_text(_RAW.read_text().replace("dram__bytes_", "other__bytes_"))
    k = nsight.reports.ncu_raw_kernels(str(bare), 1, _TRANSPOSE_MIN_BYTES)["kernels"][0]
    assert "dram_bytes" not in k["metrics"]
    assert "traffic_ratio" not in k["metrics"]


def test_short_grid_respects_missing_dram_and_conflicting_waves() -> None:
    launch = {
        "grid_blocks": 16,
        "sm_count": 48,
        "sm_throughput_pct": 10,
        "memory_throughput_pct": 20,
    }
    assert nsight.reports._triage(launch, [], None)["decision"] is None
    measured = {**launch, "dram_throughput_pct": 20}
    assert nsight.reports._triage(measured, [], None)["decision"] == "1"
    conflicting = {**measured, "waves_per_sm": 2}
    assert nsight.reports._triage(conflicting, [], None)["decision"] == "3"


def test_ncu_triage_reaches_decision_7_only_without_a_fix() -> None:
    near = {"sm_throughput_pct": 30.0, "memory_throughput_pct": 88.0, "waves_per_sm": 40.0}
    assert nsight.reports._triage(near, [], None)["decision"] == "7"
    assert nsight.reports._triage({**near, "local_sectors": 64.0}, [], None)["decision"] == "5"
    # Without bytes per sector (older ncu), 8 sectors per request may be ideal 64-bit loads
    # (NVIDIA's addConstDouble sample); 24 is more than even 128-bit loads need.
    wide = nsight.reports._triage({**near, "sectors_per_request": 8.0}, [], None)
    assert wide["decision"] == "7"
    assert "uncoalesced if the loads are 32-bit" in wide["checks"][-1]
    assert (
        nsight.reports._triage({**near, "sectors_per_request": 24.0}, [], None)["decision"] == "5"
    )
    writer = nsight.reports._triage({**near, "load_bytes_per_sector": 0.0}, [], None)
    assert writer["decision"] == "7"  # no global loads (a randn kernel): nothing to coalesce
    balanced = {"sm_throughput_pct": 70.0, "memory_throughput_pct": 64.0}
    assert nsight.reports._triage(balanced, [], None)["decision"] == "4+5"
    compute = {"sm_throughput_pct": 75.0, "memory_throughput_pct": 30.0, "tensor_pipe_pct": 70.0}
    out = nsight.reports._triage({**compute, "issue_active_pct": 5.0}, [], None)
    assert out["decision"] == "4"
    assert "4: tensor pipe 70%: high pressure" in out["checks"]
    assert not any(c.startswith("2: issue active") for c in out["checks"])  # tensor kernels
    odd = {**compute, "l1_throughput_pct": 104.0, "threads_per_block": 100.0}
    assert nsight.reports._launch_checks(odd) == [
        "0: l1_throughput_pct 104.0% is outside 0-100%: check how the metrics were collected",
        "1: 100 threads per block is not a multiple of 32",
    ]


def test_hot_instructions_rank_sass_by_stall_samples() -> None:
    # NVIDIA's sharedBankConflicts sample report again: eight of its SASS rows, and the source
    # lines they belong to from the cuda,sass view; the same launch twice counts once.
    sass = _FIXTURES / "ncu_source_sass.csv"
    lines = _FIXTURES / "ncu_source_cuda_sass.csv"
    with tempfile.TemporaryDirectory() as d:
        twice = Path(d) / "twice.csv"
        twice.write_text(sass.read_text() * 2)
        (kernel,) = nsight.reports.hot_instructions(str(twice), str(lines), 3)
        no_lines = nsight.reports.hot_instructions(str(sass), str(Path(d) / "missing.csv"))
    assert (kernel["kernel"], kernel["stall_samples"]) == ("transposeCoalesced", 36443)
    sts, lds, ldg = kernel["instructions"]
    assert sts == {
        "address": "0x7fd4a325d3b0",
        "sass": "STS [R21.X4], R2",
        "stall_samples": 13082,
        "share_pct": 35.9,
        "top_stall": "long_sb",  # the stall lands on the consumer of the load before it
        "top_stall_pct": 65,
        "line": "sharedBankConflicts.cu:88 "
        "tile[threadIdx.y + i][threadIdx.x] = idata[indexIn + i * width];",
    }
    assert (lds["top_stall"], lds["line"].split()[0]) == ("barrier", "sharedBankConflicts.cu:95")
    assert (ldg["sass"], ldg["top_stall"], ldg["top_stall_pct"]) == ("LDG.E R2, [R2.64]", "mio", 89)
    every = no_lines[0]["instructions"]
    assert len(every) == 7  # the NOP had no samples
    assert "line" not in every[0]


def _fake_tool(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, body: str) -> Path:
    """Stand in for nsys or ncu with a Python body run on argv `a`; log each argv."""
    log = tmp_path / "argv.jsonl"
    script = tmp_path / "fake_tool.py"
    script.write_text(
        "import json, sys\n"
        "from pathlib import Path\n"
        "a = sys.argv[1:]\n"
        f"with open({str(log)!r}, 'a') as f:\n"
        "    f.write(json.dumps(a) + '\\n')\n" + body
    )
    exe = tmp_path / "tool"
    exe.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n')
    exe.chmod(0o700)
    monkeypatch.setattr(toolchain, "find_tool", lambda _name: str(exe))
    return log


# Base names of every metric profile() may request, as `ncu --query-metrics --chips` lists them.
_TRIAGE_BASES = {m.split(".")[0] for m in nsight._TRIAGE_METRICS}
_DRAM_OP = {"dram__bytes_op_read", "dram__bytes_op_write"}


def _target_run(line: dict[str, Any]) -> str:
    """Return the fake ncu's profiled run: print a target's JSON line, write the report."""
    return (
        f"    print(json.dumps({line!r}))\n"
        "    Path(a[a.index('-o') + 1] + '.ncu-repz').write_bytes(b'')\n"
    )


_NO_PERMISSION = "    print('==ERROR== ERR_NVGPUCTRPERM - The user does not have permission')\n"


def _fake_ncu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    has: frozenset[str] = frozenset(_TRIAGE_BASES - _DRAM_OP),
    raw: str = _RAW.read_text(),
    run: str = _target_run({"ms": 1.4, "min_bytes": _TRANSPOSE_MIN_BYTES}),
) -> Path:
    """Stand in for Nsight Compute 2025.4+, which writes .ncu-repz reports.

    The device offers the metric base names in `has`; like ncu, a run that asks for any other
    fails with "Failed to find metric". An import writes the fixture of its page.
    """
    pages = {
        "details": NCU_FIXTURE,
        "raw": raw,
        "sass": (_FIXTURES / "ncu_source_sass.csv").read_text(),
        "cuda,sass": (_FIXTURES / "ncu_source_cuda_sass.csv").read_text(),
    }
    monkeypatch.setattr(info, "gpu_readings", list)  # no calibrate() result unless a test adds one
    return _fake_tool(
        tmp_path,
        monkeypatch,
        f"has = {sorted(has)!r}\n"
        "asked = a[a.index('--metrics') + 1].split(',') if '--metrics' in a else []\n"
        "if '--version' in a:\n"
        "    print('Version 2025.3.1.0 (build 36398880) (public-release)')\n"
        "elif '--import' in a:\n"
        "    view = a[a.index('--print-source') + 1] if '--print-source' in a else None\n"
        f"    page = view or a[a.index('--page') + 1]\n"
        f"    Path(a[a.index('--log-file') + 1]).write_text({pages!r}[page])\n"
        "elif '--query-metrics-collection' in a:\n"
        "    print('Device NVIDIA Test GPU (TC102)')\n"
        "    print('device__attribute_architecture   Counter      Chip architecture')\n"
        "elif '--query-metrics' in a:\n"
        "    print('Chip ' + a[a.index('--chips') + 1])\n"
        "    print('Metric Name    Metric Type     Metric Unit     Metric Description')\n"
        "    print('\\n'.join(f'{n}   Counter   byte   # of something' for n in has))\n"
        "elif missing := [m for m in asked if m.split('.')[0] not in has]:\n"
        "    print('==ERROR== Failed to find metric ' + missing[0])\n"
        "    print('==ERROR== The application returned an error code (9).')\n"
        "else:\n" + run,
    )


def test_ncu_profile_reads_compressed_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = _fake_ncu(tmp_path, monkeypatch)
    out = nsight.profile(["true"], tool="ncu", out_dir=str(tmp_path / "profiles"))
    assert out["report"].endswith(".ncu-repz"), out
    imported = json.loads(log.read_text().splitlines()[-1])
    assert imported[imported.index("--import") + 1] == out["report"]
    assert out["top"][0]["name"] == "rmsnorm_fwd_kernel"
    rep = out["report"].removesuffix(".ncu-repz")
    Path(rep + ".ncu-rep").write_bytes(b"")
    assert nsight._ncu_report(rep) == rep + ".ncu-rep"
    assert nsight._ncu_report(rep + "-missing") is None


def test_ncu_cache_control_reaches_ncu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    log = _fake_ncu(tmp_path, monkeypatch)
    out_dir = str(tmp_path / "profiles")
    bad = nsight.profile(["true"], tool="ncu", out_dir=out_dir, ncu_cache_control="some")
    assert "'all' or 'none'" in bad["error"]
    bad = nsight.profile(["true"], tool="ncu", out_dir=out_dir, ncu_clock_control="max")
    assert "'none' or 'base' or 'boost'" in bad["error"]
    assert not log.exists()  # rejected before ncu runs
    for mode in ("all", "none"):
        nsight.profile(["true"], tool="ncu", out_dir=out_dir, ncu_cache_control=mode)
        argv = json.loads(log.read_text().splitlines()[-2])  # the run, before its --import
        assert argv[argv.index("--cache-control") + 1] == mode
        assert argv[argv.index("--clock-control") + 1] == "none"  # clocks as verify() sees them
    nsight.profile(["true"], tool="ncu", out_dir=out_dir, ncu_clock_control="base")
    argv = json.loads(log.read_text().splitlines()[-2])
    assert argv[argv.index("--clock-control") + 1] == "base"


def test_ncu_triage_and_source_command_lines_and_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = _fake_ncu(tmp_path, monkeypatch)
    out = nsight.profile(["true"], tool="ncu", out_dir=str(tmp_path / "profiles"), ncu_triage=True)
    device, chip, version, run, raw = (json.loads(line) for line in log.read_text().splitlines())
    assert device == ["--query-metrics-collection", "device"]
    assert chip == ["--query-metrics", "--chips", "tc102"]
    assert version == ["--version"]
    assert "--set" not in run
    assert [run[i + 1] for i, a in enumerate(run) if a == "--section"] == [
        "SpeedOfLight",
        "LaunchStats",
        "Occupancy",
        "WarpStateStats",
        "SchedulerStats",
        "MemoryWorkloadAnalysis_Tables",
        "ComputeWorkloadAnalysis",
    ]
    metrics = run[run.index("--metrics") + 1].split(",")
    assert metrics[:2] == ["dram__bytes_read.sum", "dram__bytes_write.sum"]
    assert "lts__t_sector_hit_rate.pct" in metrics
    assert out["metrics_absent"] == ["dram__bytes_op_read.sum", "dram__bytes_op_write.sum"]
    assert "--import-source" not in run
    assert raw[raw.index("--page") + 1 :][:3] == ["raw", "--print-units", "base"]
    assert out["ncu_version"] == "2025.3.1.0"
    assert out["raw_csv"].endswith(".raw.csv")
    top = out["top"][0]
    assert top["metrics"]["traffic_ratio"] == 1.0  # min_bytes from the target's JSON line
    assert not any(key.startswith("memory_share") for key in top["metrics"])  # DRAM decides
    assert top["triage"]["decision"] == "5"
    assert "hot_instructions" not in out

    out = nsight.profile(["true"], tool="ncu", out_dir=str(tmp_path / "p2"), ncu_source=True)
    device, _, run, *imports = (json.loads(line) for line in log.read_text().splitlines()[-6:])
    assert device == ["--query-metrics-collection", "device"]  # the chip's list is cached
    assert run[run.index("--import-source") + 1] == "yes"
    assert "SourceCounters" in run
    assert [a[a.index("--page") + 1 :][:3] for a in imports] == [
        ["raw", "--print-units", "base"],
        ["source", "--print-source", "sass"],
        ["source", "--print-source", "cuda,sass"],
    ]
    (kernel,) = out["hot_instructions"]
    assert kernel["instructions"][0]["line"].startswith("sharedBankConflicts.cu:88")


def test_ncu_without_counter_permission(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_ncu(tmp_path, monkeypatch, run=_NO_PERMISSION)
    out = nsight.profile(["true"], tool="ncu", out_dir=str(tmp_path / "p"), ncu_triage=True)
    assert "ERR_NVGPUCTRPERM" in out["error"]
    assert out["ncu_version"] == "2025.3.1.0"
    assert out["detail"]["cmd"][-1] == "true"
    assert "/dev/nvidia-caps" in out["fix"]["linux"]


def test_ncu_triage_requests_only_the_metrics_the_device_lists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    no_dram = frozenset(b for b in _TRIAGE_BASES if not b.startswith("dram__"))
    log = _fake_ncu(tmp_path, monkeypatch, has=no_dram)
    out = nsight.profile(["true"], tool="ncu", out_dir=str(tmp_path / "p"), ncu_triage=True)
    assert "error" not in out, out
    run = json.loads(log.read_text().splitlines()[3])
    metrics = run[run.index("--metrics") + 1].split(",")
    assert metrics == [m for m in nsight._TRIAGE_METRICS if not m.startswith("dram__")]
    assert out["metrics_absent"] == [m for m in nsight._TRIAGE_METRICS if m.startswith("dram__")]


def test_ncu_triage_drops_its_metrics_once_when_the_metric_query_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = _fake_ncu(tmp_path, monkeypatch, has=frozenset())  # ncu lists nothing for the chip
    out = nsight.profile(["true"], tool="ncu", out_dir=str(tmp_path / "p"), ncu_triage=True)
    _, _, _, failed, rerun, imported = (json.loads(x) for x in log.read_text().splitlines())
    assert failed[failed.index("--metrics") + 1].split(",") == list(nsight._TRIAGE_METRICS)
    assert "--metrics" not in rerun
    assert "SpeedOfLight" in rerun
    assert "--import" in imported
    assert out["metrics_absent"] == list(nsight._TRIAGE_METRICS)
    assert out["top"][0]["triage"]["decision"] == "5"


def test_memory_share_from_min_bytes_duration_and_calibration() -> None:
    share = nsight.reports.memory_share(636.13, 134234112, 223.0)
    assert share["memory_share_measured_pct"] == 94.6
    assert share["memory_share_source"].startswith(
        "min_bytes / ncu duration_us = 211.0 GB/s, against calibrate()'s 223.0 GB/s. "
    )
    assert "above 100% means part of min_bytes stayed in L2" in share["memory_share_source"]
    uncalibrated = nsight.reports.memory_share(636.13, 134234112, None)
    assert uncalibrated == {
        "memory_share_measured_pct": None,
        "memory_share_source": "unknown: calibrate() has not measured this GPU",
    }
    unstated = nsight.reports.memory_share(636.13, None, 223.0)["memory_share_source"]
    assert unstated.startswith("unknown: no min_bytes")


# A Triton rmsnorm (4096x8192 bf16) live on a GPU whose ncu has no DRAM metrics: ncu's memory
# throughput covers L1 and L2 only, while the kernel streams at ~95% of the measured bandwidth.
_NO_DRAM_LINE = {
    "ms": 0.64,
    "min_bytes": 134234112,
    "read_bytes": 67125248,
    "write_bytes": 67108864,
    "gpu_uuid": "GPU-1",
}
_NO_DRAM_RATES = {"read_gbs": 235.0, "write_gbs": 198.0, "copy_gbs": 223.0}
_NO_DRAM_RAW = (
    '"ID","Kernel Name","gpu__time_duration.sum",'
    '"sm__throughput.avg.pct_of_peak_sustained_elapsed",'
    '"gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed",'
    '"lts__throughput.avg.pct_of_peak_sustained_elapsed",'
    '"l1tex__throughput.avg.pct_of_peak_sustained_active","launch__waves_per_multiprocessor",'
    '"smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio"\n'
    '"","","ns","%","%","%","%","",""\n'
    '"0","rmsnorm_fwd_kernel","636130","3.41","10.64","10.64","6.14","21.33","5.2"\n'
)


def _no_dram_details(tmp_path: Path, dram: str | None = None) -> str:
    rows = [
        ("Duration", "us", "636.13"),
        ("Memory Throughput", "%", "10.64"),
        ("L1/TEX Cache Throughput", "%", "6.14"),
        ("L2 Cache Throughput", "%", "10.64"),
        ("Compute (SM) Throughput", "%", "3.41"),
        *([("DRAM Throughput", "%", dram)] if dram is not None else []),
    ]
    p = tmp_path / "details.csv"
    sol = "GPU Speed Of Light Throughput"
    p.write_text("\n".join([_NCU_HEADER, *(_ncu_row("0", "k", sol, *r) for r in rows)]) + "\n")
    return str(p)


def test_without_dram_metrics_the_measured_share_decides_the_bound(tmp_path: Path) -> None:
    details = _no_dram_details(tmp_path)
    (k,) = nsight.reports.ncu_details_kernels(details, 10, 134234112, 223.0)["kernels"]
    assert k["metrics"]["memory_share_measured_pct"] == 94.6
    assert k["bound_hint"] == (
        "memory (95% of the measured bandwidth), close to the limit (>= 80% of peak)"
    )
    (k,) = nsight.reports.ncu_details_kernels(details, 10, 134234112, None)["kernels"]
    assert k["bound_hint"].startswith("unknown: ncu has no DRAM metrics on this device")
    assert k["metrics"]["memory_share_source"] == "unknown: calibrate() has not measured this GPU"
    with_dram = _no_dram_details(tmp_path, "10.60")
    (k,) = nsight.reports.ncu_details_kernels(with_dram, 10, 134234112, 223.0)["kernels"]
    assert k["bound_hint"].startswith("latency")  # DRAM at 10.6% of peak is evidence
    assert "memory_share_measured_pct" not in k["metrics"]  # DRAM decides: no share beside it

    raw = tmp_path / "raw.csv"
    raw.write_text(_NO_DRAM_RAW)
    (k,) = nsight.reports.ncu_raw_kernels(str(raw), 10, 134234112, 223.0)["kernels"]
    assert k["triage"]["decision"] == "7"
    assert (
        "2: SM 3% vs memory 95% (of the measured bandwidth, no DRAM metrics): memory-heavy, "
        ">= 80%: near the limit" in k["triage"]["checks"]
    )
    (k,) = nsight.reports.ncu_raw_kernels(str(raw), 10, 134234112, None)["kernels"]
    assert k["triage"]["decision"] is None
    assert "run calibrate()" in k["triage"]["next"]
    assert not k["bound_hint"].startswith("latency")


def test_ncu_profile_without_dram_metrics_on_live_numbers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    no_dram = frozenset(b for b in _TRIAGE_BASES if not b.startswith("dram__"))
    _fake_ncu(tmp_path, monkeypatch, has=no_dram, raw=_NO_DRAM_RAW, run=_target_run(_NO_DRAM_LINE))
    monkeypatch.setattr(info, "gpu_readings", lambda: [{"uuid": "GPU-1", "gpu": "GPU"}])
    monkeypatch.setattr(
        calibration,
        "cached_calibration",
        lambda row: (_NO_DRAM_RATES, tmp_path) if row else (None, None),
    )
    out = nsight.profile(["true"], tool="ncu", out_dir=str(tmp_path / "p"), ncu_triage=True)
    (k,) = out["top"]
    assert "dram__bytes_read.sum" in out["metrics_absent"]
    assert k["metrics"]["memory_share_measured_pct"] == 94.6  # against copy: 223 > 214.9 split
    assert k["bound_hint"].startswith("memory (95% of the measured bandwidth), close to the limit")
    assert k["triage"]["decision"] == "7"


# `nsys stats --format csv` files from nsys 2026.5.2 on an RTX 4090 (2025.3.2 writes the same
# columns): a script with setup and reference kernels outside, and 50 relu calls inside, the
# NVTX range hotkernel:timed.
_KERN_SUM = (Path(__file__).parent / "fixtures" / "nsys_cuda_gpu_kern_sum.csv").read_text()
_NVTX_KERN_SUM = (Path(__file__).parent / "fixtures" / "nsys_nvtx_kern_sum.csv").read_text()


def _fake_nsys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, nvtx: str) -> Path:
    return _fake_tool(
        tmp_path,
        monkeypatch,
        "if a[0] == 'profile':\n"
        "    Path(a[a.index('-o') + 1] + '.nsys-rep').write_bytes(b'')\n"
        "else:\n"
        "    out = a[a.index('--output') + 1]\n"
        f"    Path(out + '_cuda_gpu_kern_sum.csv').write_text({_KERN_SUM!r})\n"
        f"    Path(out + '_nvtx_kern_sum.csv').write_text({nvtx!r})\n",
    )


def test_nsys_traces_graph_nodes_and_reports_the_timed_range(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = _fake_nsys(tmp_path, monkeypatch, _NVTX_KERN_SUM)
    out = nsight.profile(["true"], out_dir=str(tmp_path / "p"))
    run, stats = (json.loads(line) for line in log.read_text().splitlines())
    assert "--cuda-graph-trace=node" in run
    assert [stats[i + 1] for i, a in enumerate(stats) if a == "--report"] == [
        "cuda_gpu_kern_sum",
        "nvtx_kern_sum",
    ]
    assert (out["top"][0]["calls"], out["n_kernels_total"]) == (53, 3)  # the whole script
    timed = out["timed"]
    assert (timed["range"], timed["range_instances"], timed["n_kernels_total"]) == (
        "hotkernel:timed",
        1,
        1,
    )
    (kernel,) = timed["kernels"]
    assert (kernel["short_name"], kernel["calls"], kernel["time_pct"]) == (
        "vectorized_elementwise_kernel",
        50,
        100.0,
    )
    assert kernel["avg_ns"] == 151718.8
    nsight.profile(["true"], out_dir=str(tmp_path / "p"), nsys_cuda_graph_trace="graph")
    assert "--cuda-graph-trace=graph" in json.loads(log.read_text().splitlines()[-2])
    bad = nsight.profile(["true"], out_dir=str(tmp_path / "p"), nsys_cuda_graph_trace="all")
    assert "'node' or 'graph'" in bad["error"]


def test_nsys_without_the_timed_range(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_nsys(tmp_path, monkeypatch, "")  # nsys writes an empty file when there is no NVTX
    out = nsight.profile(["true"], out_dir=str(tmp_path / "p"))
    assert out["top"][0]["calls"] == 53
    assert "timed" not in out
    p = tmp_path / "domain.csv"  # a range in a 'hotkernel' domain prints without the colon
    p.write_text(_NVTX_KERN_SUM.replace(":hotkernel:timed", "hotkernel:timed"))
    assert nsight.reports.timed_kernels(str(p), 5, "hotkernel:timed") is not None
    assert nsight.reports.timed_kernels(str(p), 5, "other") is None


def test_profiled_scripts_run_without_calling_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "helper.py").write_text("NAME = 'helper next to the script'\n")
    script = tmp_path / "target.py"
    script.write_text(
        "import json, platform, subprocess, sys\n"
        "from helper import NAME\n"
        "def no_file(*a, **k):\n"
        "    raise AssertionError('platform.architecture shelled out')\n"
        "subprocess.Popen = no_file\n"
        "print(json.dumps([__name__, sys.argv, platform.architecture()[0], NAME]))\n"
        "sys.exit(3)\n"
    )
    r = process.run([sys.executable, str(interpreter.SCRIPT_RUNNER), str(script), "--n", "5"])
    assert r["returncode"] == 3, r["stderr"]  # the target's exit code survives
    name, argv, bits, helper = json.loads(r["stdout"])
    assert (name, argv, helper) == (
        "__main__",
        [str(script), "--n", "5"],
        "helper next to the script",
    )
    assert bits.endswith("bit")
    # profile() sends `python <script>.py` through the runner and leaves other commands alone.
    monkeypatch.setenv("HOTKERNEL_PYTHON", sys.executable)
    log = _fake_ncu(tmp_path, monkeypatch)
    for python_cmd in (["python", "t.py", "--n", "5"], ["python", "-c", "pass"]):
        nsight.profile(python_cmd, tool="ncu", out_dir=str(tmp_path / "profiles"))
        argv = json.loads(log.read_text().splitlines()[-2])
        runner = [str(interpreter.SCRIPT_RUNNER)] if python_cmd[1] == "t.py" else []
        assert argv[-len(python_cmd) - len(runner) :] == [sys.executable, *runner, *python_cmd[1:]]


def test_short_kernel_name() -> None:
    assert (
        short_kernel_name("void at::native::elementwise_kernel<(int)128, (int)4>(int, T3)")
        == "elementwise_kernel"
    )
    assert short_kernel_name("rmsnorm_fwd_kernel") == "rmsnorm_fwd_kernel"
    assert (
        short_kernel_name(
            "std::enable_if<!lib::_typeConvert<T>::exists, void>::type "
            "lib::fused_add_rms_norm_kernel<T>(T *)"
        )
        == "fused_add_rms_norm_kernel"
    )
    assert (
        short_kernel_name(
            "void vectorized_elementwise_kernel<4, CUDAFunctorOnSelf_add<BFloat16>>(int)"
        )
        == "vectorized_elementwise_kernel"
    )
    assert (
        short_kernel_name(
            "void at::native::(anonymous namespace)::cunn_SoftMaxForwardReg<8, float, float, "
            "float, at::native::(anonymous namespace)::SoftMaxForwardEpilogue>(float*, const "
            "float*, int)"
        )
        == "cunn_SoftMaxForwardReg"
    )
    assert (
        short_kernel_name(
            "void std::enable_if<(!(false)), void>::type internal::gemvx::kernel<int, int, "
            "__nv_bfloat16, __nv_bfloat16, __nv_bfloat16, float, false, true, true, false, 7, "
            "false, cublasGemvParamsEx<...>>(T13)"
        )
        == "gemvx::kernel"
    )


def test_nsys_memory_transfers(tmp_path: Path) -> None:
    path = tmp_path / "copy #1.sqlite"
    assert "error" in memory_transfers(str(path))
    assert not path.exists()
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            CREATE TABLE TARGET_INFO_SESSION_START_TIME(start INTEGER);
            CREATE TABLE ENUM_CUDA_MEMCPY_OPER(id INTEGER, label TEXT);
            INSERT INTO ENUM_CUDA_MEMCPY_OPER VALUES(2, 'Device-to-Host');
        """)
        assert memory_transfers(str(path))["copies"] == []
        db.executescript("""
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(deviceId, copyKind, bytes, start, end);
            INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES
                (0, 2, 128, 0, 800000), (0, 2, 256, 100000, 400000), (1, 2, 128, 0, 100000);
        """)
    copies = memory_transfers(str(path))["copies"]
    assert copies[0] == {
        "device_id": 0,
        "kind": 2,
        "direction": "Device-to-Host",
        "events": 2,
        "bytes": 384,
        "sum_duration_ms": 1.1,
    }
    assert copies[1]["device_id"] == 1
    assert copies[1]["events"] == 1


def test_disasm_prefers_the_exact_kernel_and_lists_other_matches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def cached(directory: str, name: str, mtime: int) -> Path:
        p = tmp_path / directory / f"{name}.ptx"
        p.parent.mkdir()
        p.write_text(f"// {directory}/{name}\n")
        os.utime(p, (mtime, mtime))
        return p

    oldest = cached("a", "foo", 100)
    cached("b", "foo_rows", 300)  # newest, but only contains the name
    newer = cached("c", "foo", 200)  # another specialization of foo
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    out = disasm("cache", level="ptx", kernel="foo")
    assert out["path"] == str(newer)
    assert out["match"]["cache"] == "triton"
    assert [m["path"] for m in out["other_matches"]] == [str(oldest)]
    assert out["n_matches"] == 2
    out = disasm("cache", level="ptx", kernel="foo_r")
    assert out["path"].endswith("foo_rows.ptx")
    assert "other_matches" not in out


def _elf(*functions: str) -> bytes:
    """Build a 64-bit ELF whose .symtab holds one FUNC symbol per name, plus one data object."""
    names = [*functions, "a_global_buffer"]
    strtab = b"\0" + b"".join(n.encode() + b"\0" for n in names)
    symtab, offset = b"\0" * 24, 1
    for n in names:
        kind = 0x11 if n == "a_global_buffer" else 0x12  # STB_GLOBAL | STT_OBJECT or STT_FUNC
        symtab += struct.pack("<IBBHQQ", offset, kind, 0, 0, 0, 0)
        offset += len(n) + 1
    shoff = 64 + len(strtab) + len(symtab)
    header = b"\x7fELF\x02\x01\x01" + b"\0" * 9
    header += struct.pack("<HHIQQQIHHHHHH", 2, 190, 1, 0, 0, shoff, 0, 64, 0, 0, 64, 3, 0)
    sections = b"\0" * 64
    sections += struct.pack("<IIQQQQIIQQ", 0, 2, 0, 0, 64 + len(strtab), len(symtab), 2, 0, 8, 24)
    sections += struct.pack("<IIQQQQIIQQ", 0, 3, 0, 0, 64, len(strtab), 0, 0, 1, 0)
    return header + strtab + symtab + sections


def test_disasm_searches_every_kernel_cache(  # noqa: PLR0915 -- one cache of each kind
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def write(path: Path, data: bytes, mtime: int) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        os.utime(path, (mtime, mtime))
        return path

    triton = tmp_path / "triton"
    for digest, warps, mtime in (("H1", 4, 100), ("H2", 8, 200)):
        write(triton / digest / "gemm_kernel.cubin", _elf("gemm_kernel"), mtime)
        meta = {"num_warps": warps, "num_stages": 3, "maxnreg": None, "shared": 36912}
        meta["tensordesc_meta"] = [{"block_size": [128, 64]}, {"block_size": [1, 1, 2, 2, 256]}]
        (triton / digest / "gemm_kernel.json").write_text(json.dumps(meta))
    write(tmp_path / "cute" / "cutlass___call___my_gemm.sm_121a.cubin", _elf("k"), 300)
    tilelang = tmp_path / "tilelang" / "0.1.16" / "cuda-binaries" / "abc"
    write(tilelang / "kernel.cubin", _elf("tl_gemm_kernel"), 400)
    (tilelang / "metadata.json").write_text('{"format": "tilelang.cuda-binary-cache.v1"}')
    ext = write(
        tmp_path / "ext" / "py312_cu132" / "myext" / "myext.so",
        _elf("_Z28__device_stub__Z8ext_gemmPfPf", "_Z8ext_gemmPf"),
        500,
    )
    (tmp_path / "cutile").mkdir()
    blob = _elf("tile_gemm_I128")
    with closing(sqlite3.connect(tmp_path / "cutile" / "cache.db")) as db, db:
        db.execute(
            "CREATE TABLE cache (key TEXT PRIMARY KEY, blob BLOB NOT NULL, "
            "blob_size INTEGER NOT NULL, atime REAL NOT NULL, metadata TEXT)"
        )
        db.execute(
            "INSERT INTO cache VALUES ('k1', ?, ?, 600.0, ?)",
            (blob, len(blob), json.dumps({"kernel_names": ["tile_gemm_I128"]})),
        )
    for var, sub in (
        ("TRITON_CACHE_DIR", "triton"),
        ("CUTE_DSL_DUMP_DIR", "cute"),
        ("TILELANG_CACHE_DIR", "tilelang"),
        ("CUDA_TILE_CACHE_DIR", "cutile"),
        ("TORCH_EXTENSIONS_DIR", "ext"),
    ):
        monkeypatch.setenv(var, str(tmp_path / sub))
    cuobjdump = tmp_path / "cuobjdump"
    cuobjdump.write_text('#!/bin/sh\necho "$1 $(basename "$2") $(wc -c < "$2" | tr -d " ")"\n')
    cuobjdump.chmod(0o700)
    monkeypatch.setattr(toolchain, "which_or_error", lambda _name: str(cuobjdump))

    out = disasm("cache", kernel="gemm")
    assert [(m["cache"], m["kernel"]) for m in [out["match"], *out["other_matches"]]] == [
        ("cutile", "tile_gemm_I128"),
        ("torch-extensions", "_Z8ext_gemmPf"),
        ("tilelang", "tl_gemm_kernel"),
        ("cute-dsl", "cutlass___call___my_gemm.sm_121a"),
        ("triton", "gemm_kernel"),
        ("triton", "gemm_kernel"),
    ]
    assert out["text"] == f"-sass kernel.cubin {len(blob)}"  # the BLOB, copied out of SQLite
    assert out["sass_summary"]["note"].startswith("no tensor-core instructions")
    assert out["match"]["path"] == f"{tmp_path / 'cutile' / 'cache.db'}#k1"
    assert not list(Path(tempfile.gettempdir()).glob("hotkernel-cutile-*/kernel.cubin"))
    newest, older = out["other_matches"][-2:]
    assert (newest["num_warps"], older["num_warps"]) == (8, 4)
    assert newest["tensordesc_blocks"] == [[128, 64], [1, 1, 2, 2, 256]]
    assert "maxnreg" not in newest
    assert newest["mtime"] > older["mtime"]

    assert out["n_matches"] == 6
    exact = disasm("cache", kernel="gemm_kernel")  # the exact name wins over tl_gemm_kernel
    assert [m["cache"] for m in [exact["match"], *exact["other_matches"]]] == ["triton"] * 2
    only = disasm("cache", kernel="tl_gemm_kernel")
    assert only["match"]["cache"] == "tilelang"
    assert "other_matches" not in only
    assert "a_global_buffer" not in json.dumps(disasm("cache", kernel="a_global"))
    picked = disasm(older["path"])  # one Triton config out of several with the same name
    assert picked["text"].startswith("-sass gemm_kernel.cubin")
    assert "match" not in picked
    assert disasm(f"{tmp_path / 'cutile' / 'cache.db'}#nope")["error"].startswith("no such file")
    ptx = disasm("cache", kernel="gemm", level="ptx")  # TileLang and cuTile keep no PTX
    assert (ptx["match"]["cache"], ptx["text"]) == (
        "torch-extensions",
        f"-ptx myext.so {ext.stat().st_size}",
    )
    assert "other_matches" not in ptx
    assert "sass_summary" not in ptx
    missing = disasm("cache", kernel="no_such_kernel")
    assert "no cached sass" in missing["error"]
    assert missing["searched"]["cutile"] == str(tmp_path / "cutile")


# Lines of cuobjdump -sass cut from real kernels, a few per opcode family. sm_121a (CUDA 13.0):
# a CUTLASS Function line that names MMA_Atom, a Triton nvfp4 GEMM, a TIRx bf16 GEMM, a cuTile
# kernel that spills. sm_89, sm_90a, sm_100a and sm_120a: Triton 3.9 kernels compiled without
# running them and read with its cuobjdump 13.1 (GEMMs with cp.async or TMA, rmsnorm, softmax,
# int8 and fp8 dequantization, a GEMM capped at 128 registers), and CUDA 13.0 nvcc kernels (TMA
# and bulk copies, a block reduction, MUFU, int8 quantization, a stack array, register pressure).
_FIXTURES = Path(__file__).parent / "fixtures"


def _kernels(fixture: str) -> dict[str, str]:
    """Split a fixture into the SASS of each `Function : name` it holds."""
    parts = re.split(
        r"^\s*Function : (\S+)\n", (_FIXTURES / fixture).read_text(), flags=re.MULTILINE
    )
    return dict(zip(parts[1::2], parts[2::2], strict=True))


@pytest.mark.parametrize(
    ("sass", "ops", "types", "local"),
    [
        (
            "sass_sm121a.txt",
            {"OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X": 2, "HMMA.16816.F32.BF16": 2},
            {"nvfp4": 2, "bf16": 2},
            {"STL": 2, "LDL": 2},
        ),
        (
            "sass_sm89.txt",
            {"HMMA.16816.F32.BF16": 1, "QMMA.16832.F32.E4M3.E4M3": 1},
            {"bf16": 1, "fp8": 1},
            {"STL": 2, "LDL": 3},
        ),
        ("sass_sm90a.txt", {"HGMMA.64x128x16.F32.BF16": 1}, {"bf16": 1}, {"STL": 1, "LDL": 2}),
        ("sass_sm100a.txt", {"UTCHMMA": 2}, {"fp16/bf16/tf32": 2}, {"STL": 2, "LDL": 2}),
        ("sass_sm120a.txt", {"HMMA.16816.F32.BF16": 1}, {"bf16": 1}, {"STL": 0, "LDL": 0}),
    ],
)
def test_sass_summary_counts_tensor_core_ops_types_and_local_memory(
    sass: str, ops: dict[str, int], types: dict[str, int], local: dict[str, int]
) -> None:
    text = (_FIXTURES / sass).read_text()
    out = sass_summary(text)
    assert (out["tensor_core_ops"], out["tensor_core_types"]) == (ops, types)
    assert out["local_memory_ops"] == local
    assert out["facts"][2] == f"local memory: {sum(local.values())} ops"
    assert "resources" not in out
    assert "source_lines" not in out
    plain = sass_summary(text.replace("MMA", "FMUL"))
    assert plain["tensor_core_ops"] == {}
    assert plain["note"].startswith(
        "no tensor-core instructions: the math runs on CUDA cores or is emulated"
    )
    width_note = "access_width_bits is the bits one thread moves per instruction: it shows"
    assert (width_note in plain["note"]) == bool(plain["access_width_bits"])


@pytest.mark.parametrize(
    ("fixture", "kernel", "field", "expected"),
    [
        (
            "sass_sm89.txt",
            "gemm_bf16_kernel",
            "async_copies",
            {"LDGSTS": 1, "LDGDEPBAR": 1, "DEPBAR": 1},
        ),
        ("sass_sm89.txt", "gemm_bf16_kernel", "shared_matrix", {"LDSM": 2}),
        ("sass_sm89.txt", "gemm_bf16_kernel", "tma", {}),
        # LTC128B is an L2 prefetch hint, not the width; @!PT LDS RZ never runs
        (
            "sass_sm89.txt",
            "gemm_bf16_kernel",
            "access_width_bits",
            {"LDGSTS": {128: 1}, "STG": {128: 1}, "LDS": {32: 1, 128: 1}, "STS": {128: 1}},
        ),
        ("sass_sm89.txt", "gemm_bf16_kernel", "predicated", round(1 / 13, 3)),
        (
            "sass_sm89.txt",
            "gemm_fp8_kernel",
            "access_width_bits",
            {
                "LDGSTS": {64: 1, 128: 1},
                "STG": {128: 1},
                "LDS": {8: 1, 32: 1, 128: 1},
                "STS": {128: 1},
            },
        ),
        (
            "sass_sm89.txt",
            "rmsnorm_fwd_kernel",
            "special_functions",
            {"MUFU.RCP": 1, "MUFU.SQRT": 1},
        ),
        (
            "sass_sm89.txt",
            "rmsnorm_fwd_kernel",
            "conversions",
            {"I2FP.F32.S32": 1, "F2FP.BF16.F32.PACK_AB": 1},
        ),
        ("sass_sm89.txt", "rmsnorm_fwd_kernel", "sync", {"BAR": 1}),
        ("sass_sm89.txt", "rmsnorm_fwd_kernel", "predicated", 0.3),
        (
            "sass_sm89.txt",
            "dequant_int8_kernel",
            "conversions",
            {"I2F.S8": 1, "I2F.S16": 1, "F2FP.BF16.F32.PACK_AB": 1},
        ),
        (
            "sass_sm89.txt",
            "dequant_int8_kernel",
            "access_width_bits",
            {"LDG": {32: 1, 128: 1}, "STG": {128: 1}, "LDS": {128: 1}, "STS": {128: 1}},
        ),
        ("sass_sm89.txt", "local_hist", "local_memory_ops", {"STL": 2, "LDL": 3}),
        (
            "sass_sm89.txt",
            "mufu_ops",
            "special_functions",
            {"MUFU.RSQ": 1, "MUFU.SIN": 1, "MUFU.EX2": 1, "MUFU.LG2": 1},
        ),
        (
            "sass_sm90a.txt",
            "gemm_tma_kernel",
            "tma",
            {"UTMACCTL": 1, "UTMACMDFLUSH": 1, "UTMALDG": 1, "UTMASTG": 1},
        ),
        ("sass_sm90a.txt", "gemm_tma_kernel", "sync", {"WARPSYNC": 1, "BAR": 1, "SYNCS": 4}),
        ("sass_sm90a.txt", "gemm_tma_kernel", "shared_matrix", {"STSM": 1}),
        ("sass_sm90a.txt", "gemm_tma_kernel", "async_copies", {"DEPBAR": 2}),
        (
            "sass_sm90a.txt",
            "tma_bulk",
            "tma",
            {"UTMAPF": 1, "UBLKPF": 1, "UBLKCP": 2, "UTMALDG": 1, "UTMASTG": 1, "UTMACMDFLUSH": 1},
        ),
        ("sass_sm90a.txt", "reg_pressure", "local_memory_ops", {"STL": 1, "LDL": 2}),
        ("sass_sm90a.txt", "cluster_sum", "sync", {"UCGABAR_ARV": 1, "UCGABAR_WAIT": 1}),
        ("sass_sm100a.txt", "gemm_tma_kernel", "tensor_core_types", {"fp16/bf16/tf32": 1}),
        ("sass_sm100a.txt", "gemm_tma_kernel", "predicated", 0.35),  # 7 of 20, @UP4 included
        (
            "sass_sm100a.txt",
            "gemm_tma_kernel",
            "access_width_bits",
            {"LDS": {32: 1}, "STS": {8: 1, 32: 1, 64: 1, 128: 1}},
        ),
        ("sass_sm100a.txt", "gemm_spill_kernel", "local_memory_ops", {"STL": 2, "LDL": 2}),
        ("sass_sm100a.txt", "softmax_kernel", "special_functions", {"MUFU.EX2": 1, "MUFU.RCP": 1}),
        ("sass_sm120a.txt", "gemm_bf16_kernel", "shared_matrix", {"LDSM": 2, "STSM": 1}),
        ("sass_sm120a.txt", "gemm_bf16_kernel", "predicated", 0.0),  # only @!PT
        (
            "sass_sm120a.txt",
            "dequant_fp8_kernel",
            "conversions",
            {"F2FP.F16.E4M3.UNPACK_B": 1, "F2FP.BF16.F32.PACK_AB": 1},
        ),
        ("sass_sm120a.txt", "quant_half_int8", "conversions", {"F2I.NTZ": 1}),
        (
            "sass_sm120a.txt",
            "quant_half_int8",
            "access_width_bits",
            {"LDG": {16: 1}, "STG": {8: 1}},
        ),
        ("sass_sm120a.txt", "block_sum", "sync", {"BAR": 1}),
    ],
)
def test_sass_summary_reads_each_opcode_family_from_real_sass(
    fixture: str, kernel: str, field: str, expected: object
) -> None:
    assert sass_summary(_kernels(fixture)[kernel])[field] == expected


def test_sass_summary_facts_say_whether_tma_and_cp_async_run() -> None:
    sm90 = _kernels("sass_sm90a.txt")
    assert sass_summary(sm90["tma_bulk"])["facts"][:2] == [
        "TMA used: yes (UBLKCP 2, UTMAPF 1, UBLKPF 1, UTMALDG 1, UTMASTG 1, UTMACMDFLUSH 1)",
        "cp.async used: no",
    ]
    assert sass_summary(_kernels("sass_sm89.txt")["gemm_bf16_kernel"])["facts"][:2] == [
        "TMA used: no",
        "cp.async used: yes (LDGSTS 1)",
    ]
    assert sass_summary("")["predicated"] == 0.0


def test_resources_read_cubin_and_fatbin_res_usage() -> None:
    cubin = disasm_module._resources((_FIXTURES / "res_usage_sm89.txt").read_text())
    assert len(cubin) == 8
    assert cubin[2] == {
        "kernel": "local_hist",
        "REG": 40,
        "STACK": 256,
        "SHARED": 0,
        "LOCAL": 0,
        "CONSTANT[0]": 368,
    }
    (cutlass,) = disasm_module._resources((_FIXTURES / "res_usage_sm121a_so.txt").read_text())
    assert cutlass["kernel"].startswith("_ZN7cutlass13device_kernel")
    assert {k: v for k, v in cutlass.items() if k != "kernel"} == {
        "arch": "sm_121a",
        "REG": 168,
        "STACK": 32,
        "SHARED": 1024,
        "LOCAL": 0,
        "CONSTANT[2]": 12,
        "CONSTANT[0]": 3072,
    }


def test_source_lines_count_inlined_code_at_the_kernel_line() -> None:
    lines = disasm_module._source_lines((_FIXTURES / "nvdisasm_gi_sm89.txt").read_text())
    # line 9's shuffles are inlined from sm_30_intrinsics.hpp; line 14 is a NOP, padding too
    assert [(Path(where).name, n) for where, n in lines.items()] == [
        ("kernels.cu:8", 18),
        ("kernels.cu:9", 10),
        ("kernels.cu:15", 10),
        ("kernels.cu:13", 5),
        ("kernels.cu:16", 5),
        ("kernels.cu:10", 4),
        ("kernels.cu:12", 2),
        ("kernels.cu:18", 2),
        ("kernels.cu:5", 1),
        ("kernels.cu:11", 1),
    ]


def test_disasm_adds_resources_and_source_lines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tool = tmp_path / "tool"
    fixtures = {
        "-sass": "sass_sm89.txt",
        "-res-usage": "res_usage_sm89.txt",
        "-gi": "nvdisasm_gi_sm89.txt",
    }
    cases = "".join(f"  {flag}) cat {_FIXTURES / f} ;;\n" for flag, f in fixtures.items())
    tool.write_text(f'#!/bin/sh\ncase "$1" in\n{cases}  *) exit 1 ;;\nesac\n')
    tool.chmod(0o700)
    monkeypatch.setattr(toolchain, "which_or_error", lambda _name: str(tool))
    cubin = tmp_path / "k.cubin"
    cubin.write_bytes(b"")
    out = disasm(str(cubin))["sass_summary"]
    assert out["facts"] == [
        "TMA used: no",
        "cp.async used: yes (LDGSTS 3)",
        "local memory: 5 ops / stack 584 bytes",
    ]
    assert [r["kernel"] for r in out["resources"]][:3] == [
        "ldsm_stsm",
        "reg_pressure",
        "local_hist",
    ]
    assert next(iter(out["source_lines"])).endswith("/kernels.cu:8")
    tool.write_text(tool.read_text().replace("  -gi)", "  -no)"))  # nvdisasm fails on a .so
    assert "source_lines" not in disasm(str(cubin))["sass_summary"]


@pytest.mark.parametrize(
    ("opcode", "dtype"),
    [
        ("OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X", "nvfp4"),
        ("OMMA.SF.16864.F32.E2M1.E2M1.UE8M0.2X", "mxfp4"),
        ("QMMA.SF.16832.F32.E4M3.E4M3.UE8M0", "mxfp8"),
        ("QMMA.16832.F32.E4M3.E5M2", "fp8"),
        ("HMMA.16816.F32.BF16", "bf16"),
        ("HMMA.1688.F32.TF32", "tf32"),
        ("HMMA.16816.F32", "fp16"),  # HMMA names only the accumulator for fp16 inputs
        ("HGMMA.64x128x16.F32.BF16", "bf16"),
        ("IMMA.16832.S8.S8", "int8"),
        ("IMMA.16864.S4.S4", "int4"),
        ("DMMA.884", "fp64"),
        ("OMMA.SF.16864.F32.E2M1.E2M1.E8", "mxfp4"),  # sm_120: E8 scales are mx
        # sm_100: the types live in the instruction descriptor, the family names the kind
        ("UTCHMMA", "fp16/bf16/tf32"),
        ("UTCQMMA", "fp8/fp6/fp4"),
        ("UTCIMMA", "int8"),
        ("UTCOMMA.4X", "nvfp4"),
        ("UTCOMMA", "mxfp4"),
        ("BMMA.88128.AND.POPC", "unknown"),
    ],
)
def test_mma_opcode_suffix_names_the_input_type(opcode: str, dtype: str) -> None:
    assert disasm_module._mma_type(opcode) == dtype


# Opcodes from Triton 3.9 kernels built for sm_100 and sm_120 and read with cuobjdump 13.4.
# Only the UTCHMMA operands are a real line's; the other operands are placeholders.
_SM100_SASS = "\n".join(
    f"        /*{i * 16:04x}*/                   {op} ;"
    for i, op in enumerate(
        (
            "UTCHMMA gdesc[UR10], gdesc[UR32], tmem[UR7], tmem[UR46], idesc[UR47], !UPT",
            "UTCQMMA gdesc[UR10], gdesc[UR32], tmem[UR7], tmem[UR46], idesc[UR47], !UPT",
            "UTCIMMA gdesc[UR10], gdesc[UR32], tmem[UR7], tmem[UR46], idesc[UR47], !UPT",
            "UTCOMMA.4X gdesc[UR10], gdesc[UR32], tmem[UR7], tmem[UR46], idesc[UR47], !UPT",
            "UTCOMMA gdesc[UR10], gdesc[UR32], tmem[UR7], tmem[UR46], idesc[UR47], !UPT",
            "OMMA.SF.16864.F32.E2M1.E2M1.E8 R4, R8, R12, R4, R20, R21, URZ",
        )
    )
)


def test_sass_summary_types_tcgen05_by_family_and_never_calls_unknown_emulation() -> None:
    out = sass_summary(_SM100_SASS)
    assert out["tensor_core_types"] == {
        "fp16/bf16/tf32": 1,
        "fp8/fp6/fp4": 1,
        "int8": 1,
        "nvfp4": 1,
        "mxfp4": 2,
    }
    assert out["note"].startswith("UTC*MMA opcodes keep their types in the instruction descriptor")
    assert "emulated" not in out["note"]
    binary = sass_summary(
        "        /*0010*/                   BMMA.88128.AND.POPC R4, R8, R12, R4 ;"
    )
    assert binary["tensor_core_types"] == {"unknown": 1}
    assert binary["note"].startswith("unknown:")
    assert "not emulation" in binary["note"]


def test_warm_trace_of_a_scaffolded_candidate_profiles_the_candidate(
    monkeypatch: pytest.MonkeyPatch,
    worker: Any,  # noqa: ANN401 -- the worker module
) -> None:
    """A candidate imports baseline_fn and run() but not TARGET, and defines its own function."""
    target = types.SimpleNamespace(make_inputs=lambda k: [("first set",)] * k)
    baseline = types.ModuleType("gelu_baseline")
    vars(baseline)["TARGET"] = target
    monkeypatch.setitem(sys.modules, "gelu_baseline", baseline)

    def run() -> None:
        """Stand in for what a candidate imports from its baseline."""

    run.__module__ = "gelu_baseline"
    candidate = {
        "baseline_fn": lambda x: ("baseline", x),
        "run": run,
        "gelu_candidate": lambda x: ("candidate", x),
    }
    assert worker._target_call(candidate, "/t/gelu_candidate.py")() == ("candidate", "first set")
    own = {"baseline_fn": candidate["baseline_fn"], "TARGET": target}
    assert worker._target_call(own, "/t/gelu_baseline.py")() == ("baseline", "first set")
    hub = {**candidate, "profile_fn": lambda x: ("hub kernel", x)}
    assert worker._target_call(hub, "/t/gelu_candidate.py")() == ("hub kernel", "first set")
    with pytest.raises(TypeError, match="profile_fn or a function named like the file"):
        worker._target_call({"run": run}, "/t/other.py")
