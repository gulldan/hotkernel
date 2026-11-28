"""Profiling: Nsight report parsing, ncu runs, script launching, copies and disassembly."""

from __future__ import annotations

import json
import os
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import pytest

from hotkernel.profiling import nsight
from hotkernel.profiling.disasm import disasm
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
        (("25.11", "34.12", "39.23", "80.01"), "memory (L2 80%)"),  # byte loads, strided stores
        (("20.00", "41.00", "91.60", "30.00"), "memory (L1 92%)"),
        (("85.00", "30.00", "40.00", "70.00"), "memory"),
        (("20.00", "88.00", "70.00", "40.00"), "compute"),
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


def test_ncu_details_missing_header(tmp_path: Path) -> None:
    p = tmp_path / "junk.csv"
    p.write_text("nothing,here\n1,2\n")
    assert "error" in top_kernels(str(p), 5, tool="ncu")


def _fake_ncu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Stand in for Nsight Compute 2026.3, which writes .ncu-repz reports; log each argv."""
    log = tmp_path / "ncu_argv.jsonl"
    script = tmp_path / "fake_ncu.py"
    script.write_text(
        "import json, sys\n"
        "from pathlib import Path\n"
        "a = sys.argv[1:]\n"
        f"with open({str(log)!r}, 'a') as f:\n"
        "    f.write(json.dumps(a) + '\\n')\n"
        "if '--import' in a:\n"
        f"    Path(a[a.index('--log-file') + 1]).write_text({NCU_FIXTURE!r})\n"
        "else:\n"
        "    Path(a[a.index('-o') + 1] + '.ncu-repz').write_bytes(b'')\n"
    )
    exe = tmp_path / "ncu"
    exe.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n')
    exe.chmod(0o700)
    monkeypatch.setattr(toolchain, "find_tool", lambda _name: str(exe))
    return log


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
    assert not log.exists()  # rejected before ncu runs
    for mode in ("all", "none"):
        nsight.profile(["true"], tool="ncu", out_dir=out_dir, ncu_cache_control=mode)
        argv = json.loads(log.read_text().splitlines()[-2])  # the run, before its --import
        assert argv[argv.index("--cache-control") + 1] == mode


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
    out = disasm("triton-cache", level="ptx", kernel="foo")
    assert out["path"] == str(newer)
    assert out["other_matches"] == [str(oldest)]
    out = disasm("triton-cache", level="ptx", kernel="foo_r")
    assert out["path"].endswith("foo_rows.ptx")
    assert "other_matches" not in out
