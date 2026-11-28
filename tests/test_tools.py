"""Unit tests that need no GPU.

They cover the CSV parsers, the JSON-line contract, roofline arithmetic, the verify() verdict
rules and record()'s leaderboard row.

Run with `uv run --extra dev pytest`. GPU-backed behaviour (bench, torch_trace, profile,
verify end to end) is checked by hand on a machine with a GPU.
"""

from __future__ import annotations

import ast
import fcntl
import importlib.util
import json
import os
import sqlite3
import sys
import threading
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from hotkernel import server
from hotkernel.device import arch, driver, info, specs
from hotkernel.measurement.verdict import decide
from hotkernel.profiling import nsight
from hotkernel.profiling.reports import short_kernel_name, top_kernels
from hotkernel.profiling.transfers import memory_transfers
from hotkernel.roofline import floors
from hotkernel.runtime import interpreter, parsing, process, toolchain
from hotkernel.server import record
from hotkernel.targets import scaffold
from hotkernel.targets.scaffold import build_parser, contract_protocol, contract_source, new_target

REPO = Path(__file__).resolve().parents[1]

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
    out = server.profile(["true"], tool="ncu", out_dir=str(tmp_path / "profiles"))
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
    bad = server.profile(["true"], tool="ncu", out_dir=out_dir, ncu_cache_control="some")
    assert "'all' or 'none'" in bad["error"]
    assert not log.exists()  # rejected before ncu runs
    for mode in ("all", "none"):
        server.profile(["true"], tool="ncu", out_dir=out_dir, ncu_cache_control=mode)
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
        server.profile(python_cmd, tool="ncu", out_dir=str(tmp_path / "profiles"))
        argv = json.loads(log.read_text().splitlines()[-2])
        runner = [str(interpreter.SCRIPT_RUNNER)] if python_cmd[1] == "t.py" else []
        assert argv[-len(python_cmd) - len(runner) :] == [sys.executable, *runner, *python_cmd[1:]]


def test_gpu_runs_wait_for_the_shared_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lock = tmp_path / "gpu.lock"
    monkeypatch.setenv("HOTKERNEL_LOCK", str(lock))
    monkeypatch.setenv("HOTKERNEL_PYTHON", sys.executable)
    script = _contract_script(tmp_path / "t.py")
    done: list[dict[str, Any]] = []
    with lock.open("a") as held:
        fcntl.flock(held, fcntl.LOCK_EX)  # someone else is timing on this GPU
        bench = threading.Thread(target=lambda: done.append(server.bench(script, n=1, warmup=0)))
        bench.start()
        bench.join(1.0)
        assert bench.is_alive()
        assert not done
        assert process.run([sys.executable, "-c", "pass"])["returncode"] == 0  # not a GPU run
    bench.join(60)
    assert done[0]["all_ok"] is True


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
    out = server.disasm("triton-cache", level="ptx", kernel="foo")
    assert out["path"] == str(newer)
    assert out["other_matches"] == [str(oldest)]
    out = server.disasm("triton-cache", level="ptx", kernel="foo_r")
    assert out["path"].endswith("foo_rows.ptx")
    assert "other_matches" not in out


def test_ncu_details_missing_header(tmp_path: Path) -> None:
    p = tmp_path / "junk.csv"
    p.write_text("nothing,here\n1,2\n")
    assert "error" in top_kernels(str(p), 5, tool="ncu")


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


def test_last_json_line() -> None:
    text = 'warning: something\n{"ms": 0.3, "ok": true}\n'
    assert parsing.last_json_line(text) == {"ms": 0.3, "ok": True}
    assert parsing.last_json_line("no json here") is None
    assert parsing.last_json_line('{"ms": 1}\n{broken\n') == {"ms": 1}


def test_roofline_rtx5090_rmsnorm_is_memory_bound() -> None:
    spec = specs.lookup("NVIDIA GeForce RTX 5090")
    assert spec is not None
    assert spec.sm == "sm_120"
    r = floors.estimate(spec, flops=3 * 4096 * 8192, bytes_=2 * 4096 * 8192 * 2, dtype="bf16")
    assert r["ridge_arithmetic_intensity_flop_per_byte"] == pytest.approx(116.91, abs=0.01)
    assert r["bound"] == "memory"
    assert r["attainable_tflops"] < 2
    assert r["memory_floor_ms"] == pytest.approx(0.0749, abs=1e-4)  # 134 MB at 1792 GB/s
    assert r["attainable_ms"] == r["memory_floor_ms"] > r["compute_floor_ms"]
    assert "attainable_ms_measured" not in r
    rm = floors.estimate(
        spec, flops=3 * 4096 * 8192, bytes_=2 * 4096 * 8192 * 2, dtype="bf16", measured_mem_gbs=1500
    )
    assert rm["attainable_ms_measured"] == pytest.approx(0.0895, abs=1e-4)
    assert rm["attainable_ms_measured"] > rm["attainable_ms"]


# Driver attributes of reference boards as deviceQuery prints them: SMs, GPU max clock (MHz),
# memory clock (MHz), memory bus width (bits).
#   rtx5090 https://forums.developer.nvidia.com/t/looking-for-a-linux-desktop-and-rtx5090/330730
#   rtx4090 https://gist.github.com/johnshaughnessy/25e3e7220350ad7b166e131c8418c095
#   rtx3090 https://forums.developer.nvidia.com/t/why-the-performance-of-tf32-tensor-core-is-poor/261150
#   h100sxm https://icc-usa.com/blog/hgx-8x-h100-benchmarks
_REFERENCE_ATTRIBUTES = {
    "rtx5090": ("sm_120", 170, 2407, 14001, 512),
    "rtx4090": ("sm_89", 128, 2520, 10501, 384),
    "rtx3090": ("sm_86", 82, 1695, 9751, 384),
    "h100sxm": ("sm_90", 132, 1980, 2619, 5120),
}


@pytest.mark.parametrize("key", sorted(_REFERENCE_ATTRIBUTES))
def test_derived_peaks_match_spec_sheets(key: str) -> None:
    sm, sms, clock, memory_clock, bus = _REFERENCE_ATTRIBUTES[key]
    derived = driver.derived_peaks(
        {
            "sm": sm,
            "sms": sms,
            "clock_mhz": clock,
            "memory_clock_mhz": memory_clock,
            "bus_width_bits": bus,
        }
    )
    spec = specs.SPECS[key]
    assert spec.sm == sm
    assert derived["fp32_tflops"] == pytest.approx(spec.fp32_tflops, rel=0.01)
    assert derived["mem_gbs"] == pytest.approx(spec.mem_gbs, rel=0.01)


def test_lookup_aliases_and_unknown() -> None:
    rtx4090, h100, rtx3090 = (
        specs.lookup(n) for n in ("rtx 4090", "NVIDIA H100 80GB HBM3", "3090")
    )
    assert rtx4090 is not None
    assert rtx4090.sm == "sm_89"
    assert h100 is not None
    assert h100.sm == "sm_90"
    assert rtx3090 is not None
    assert rtx3090.peak("fp8") is None
    assert specs.lookup("some other card") is None
    with pytest.raises(ValueError, match="fp8"):
        floors.estimate(specs.lookup("3090"), dtype="fp8")
    with pytest.raises(ValueError, match="sm_90 has no int4"):
        floors.estimate(h100, dtype="int4")
    with pytest.raises(ValueError, match="unknown roofline dtype"):
        floors.estimate(rtx4090, dtype="fp12")


def test_tensor_types_follow_the_ptx_isa() -> None:
    ada, hopper, b300, gb10 = (
        arch.tensor_types(s) for s in ("sm_89", "sm_90a", "sm_103a", "sm_121")
    )
    assert ada is not None
    assert hopper is not None
    assert b300 is not None
    assert gb10 is not None
    assert list(ada) == ["tf32", "fp16", "bf16", "fp8", "int8", "int4"]
    assert ada["fp8"] == ("fp16", "fp32")
    assert hopper["fp64"] == ("fp64",)
    assert "int4" not in hopper
    assert {"int8", "fp64"}.isdisjoint(b300)
    assert b300["nvfp4"] == ("fp32",)
    assert {"mxfp8", "fp6", "nvfp4", "mxfp4", "int8"} <= set(gb10)
    assert arch.tensor_types("sm_70") is None
    assert arch.tensor_types(None) is None
    for spec in specs.SPECS.values():
        assert set(spec.tensor_tflops) <= set(arch.tensor_types(spec.sm) or ())


@pytest.mark.parametrize("dtype", sorted(arch.BITS))
def test_roofline_takes_every_type(dtype: str) -> None:
    r = floors.estimate(None, 1e9, 1e6, dtype, peak_tflops=10, mem_gbs=100)
    assert (r["dtype"], r["attainable_ms"]) == (dtype, 0.1)
    assert "precisions" not in r


def test_precisions_scale_traffic_by_bits_and_block_scales() -> None:
    flops, traffic = 2 * 8192**3, 3 * 8192 * 8192 * 2
    r = floors.estimate(specs.lookup("rtx5090"), flops, traffic, "bf16")
    rows = r["precisions"]["types"]
    assert list(rows) == [
        *("fp32", "tf32", "fp16", "bf16", "fp8", "mxfp8", "fp6", "mxfp6", "nvfp4", "mxfp4"),
        "int8",
    ]
    bf16 = rows["bf16"]
    assert (bf16["memory_floor_ms"], bf16["attainable_ms"]) == (
        r["memory_floor_ms"],
        r["attainable_ms"],
    )
    for name, bits in (("nvfp4", 4.5), ("mxfp4", 4.25), ("mxfp8", 8.25), ("fp6", 6), ("fp32", 32)):
        assert rows[name]["bits"] == bits
        assert rows[name]["memory_floor_ms"] == pytest.approx(
            traffic * bits / 16 / 1792e6, abs=1e-5
        )
    assert rows["nvfp4"]["compute_floor_ms"] == pytest.approx(flops / 1676e9, abs=1e-5)
    assert rows["nvfp4"]["attainable_ms"] < rows["fp8"]["attainable_ms"] < bf16["attainable_ms"]
    assert (rows["fp6"]["peak_tflops"], rows["fp6"]["source"]) == (None, None)
    assert "attainable_ms" not in rows["fp6"]
    assert rows["fp16"]["spec_by_accumulate"] == {"fp32": 209.5, "fp16": 419.0}
    assert "spec_by_accumulate" not in rows["fp32"]
    assert "relative to bf16 (16)" in r["precisions"]["assumption"]


def test_precisions_take_manual_then_measured_then_spec() -> None:
    measured = {"mem_gbs": 900.0, "bf16_tflops": 160.0, "fp8_tflops": 320.0}
    r = floors.estimate(
        specs.lookup("rtx4090"), 1e12, 1e8, "fp8", peak_tflops=300, measured=measured
    )
    precisions = r["precisions"]
    rows = precisions["types"]
    assert (r["peak_tflops"], r["peak_tflops_measured"]) == (300, 320.0)
    assert (rows["fp8"]["peak_tflops"], rows["fp8"]["source"]) == (300, "manual")
    assert (rows["bf16"]["peak_tflops"], rows["bf16"]["source"]) == (160.0, "measured")
    assert rows["fp8"]["spec_by_accumulate"] == {"fp32": 330.3, "fp16": 660.6}
    assert (rows["int4"]["peak_tflops"], rows["int4"]["source"]) == (1321.2, "spec")
    assert (precisions["mem_gbs"], precisions["mem_source"]) == (900.0, "measured")
    assert rows["bf16"]["memory_floor_ms"] == pytest.approx(2e8 / 900e6, abs=1e-5)
    assert rows["int4"]["memory_floor_ms"] == pytest.approx(0.5e8 / 900e6, abs=1e-5)


def test_unlisted_device_uses_driver_architecture(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    row = "NVIDIA GB10, 580.178.04, [N/A], [N/A], 12.1, 3003"
    monkeypatch.setattr(process, "run", lambda *_args, **_kwargs: {"returncode": 0, "stdout": row})
    gpu = server.gpu_info()["gpus"][0]
    assert (gpu["sm"], gpu["memory_mib"], gpu["power_limit_w"]) == ("sm_121", None, None)
    report = server.roofline(bytes=2_000_000, measured_mem_gbs=200)
    assert report["gpu"] == gpu["name"]
    assert report["sm"] == gpu["sm"]
    assert report["missing_peaks"] == ["peak_tflops", "mem_gbs"]
    assert report["memory_floor_ms_measured"] == pytest.approx(0.01)
    assert "attainable_ms" not in report
    assert "attainable_ms_measured" not in report


def test_offline_architecture_does_not_borrow_another_models_peaks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        info, "workload_device", lambda: pytest.fail("offline target probed hardware")
    )
    assert server.roofline(arch="8.9")["peak_tflops"] is None
    report = server.roofline(
        arch="sm_89", peak_tflops=100, mem_gbs=500, flops=1_000_000_000, bytes=1_000_000
    )
    assert report["gpu"] is None
    assert report["sm"] == "sm_89"
    assert report["bound"] == "compute"
    assert report["attainable_ms"] == pytest.approx(0.01)
    assert server.roofline(gpu="sm_100a")["sm"] == "sm_100a"
    assert "error" in server.roofline(gpu="rtx4090", arch="sm_121")
    assert "error" in server.roofline(arch="sm_89", measured_mem_gbs=-1)


def test_default_architecture_follows_visible_cuda_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    monkeypatch.setattr(info, "gpu_info", lambda: {"gpus": [{"name": "first"}, {"name": "second"}]})
    monkeypatch.setattr(interpreter, "python_or_error", lambda: "workload-python")
    monkeypatch.setattr(
        process,
        "run",
        lambda *_args, **_kwargs: {
            "returncode": 0,
            "stdout": json.dumps({"name": "second", "sm": "sm_100"}),
        },
    )
    assert server.roofline()["gpu"] == "second"
    monkeypatch.setattr(process, "run", lambda *_args, **_kwargs: {"returncode": 1})
    assert "error" in server.roofline()
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    monkeypatch.setattr(interpreter, "python_or_error", lambda: {"error": "no torch"})
    assert "error" in server.roofline()


def test_telemetry_matches_target_device_even_with_identical_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = "GPU, 1, 250, 1200, 40, GPU-first, 8.9\nGPU, 2, 150, 1100, 35, GPU-second, 8.9"
    monkeypatch.setattr(process, "run", lambda *_args, **_kwargs: {"returncode": 0, "stdout": rows})
    assert info.nvidia_smi_state("GPU", "second")["power_limit_w"] == 150
    assert info.nvidia_smi_state("GPU")["power_limit_w"] is None


# ----------------------------------------------------------------------------- verify / record

B = [0.330, 0.325, 0.328, 0.331, 0.327, 0.329, 0.326]  # baseline-like samples, ms


def test_decide_faster_when_gap_beats_noise() -> None:
    c = [0.110, 0.108, 0.112, 0.109, 0.111, 0.110, 0.108]
    d = decide(B, c, [True] * 7, [True] * 7, [])
    assert d["verdict"] == "faster"
    assert d["significant"]
    assert d["speedup"] == pytest.approx(0.328 / 0.1097, rel=1e-3)
    assert d["baseline"]["n"] == 7
    assert d["candidate"]["std_ms"] > 0


def test_decide_inconclusive_inside_noise() -> None:
    c = [0.329, 0.326, 0.327, 0.330, 0.328, 0.327, 0.329]
    d = decide(B, c, [True] * 7, [True] * 7, [])
    assert d["verdict"] == "inconclusive"
    assert not d["significant"]
    assert d["speedup"] is not None  # reported, but not a win


def test_decide_slower() -> None:
    c = [0.50, 0.51, 0.49, 0.50, 0.52, 0.50, 0.51]
    assert decide(B, c, [True] * 7, [True] * 7, [])["verdict"] == "slower"


def test_decide_incorrect_reports_no_speedup() -> None:
    c = [0.01] * 7  # absurdly fast, but one run failed the check
    d = decide(B, c, [True] * 7, [True] * 6 + [False], [])
    assert d["verdict"] == "incorrect"
    assert d["speedup"] is None
    assert "no speedup" in d["reason"]


def test_decide_invalid_on_contract_mismatch_or_bad_baseline() -> None:
    c = [0.01] * 7
    assert decide(B, c, [True] * 7, [True] * 7, ["shape"])["verdict"] == "invalid"
    assert decide(B, c, [False] + [True] * 6, [True] * 7, [])["verdict"] == "invalid"


def _contract_script(path: Path, *, ok: bool = True, **line: object) -> str:
    line = {
        "ms": 1.0,
        "ok": ok,
        "shape": [4],
        "dtype": "bf16",
        "iters": 5,
        "seed": 0,
        "rtol": 0.02,
        "atol": 0.02,
        **line,
    }
    path.write_text(f"import json, sys\nprint(json.dumps({line!r}))\nsys.exit({int(not ok)})\n")
    return str(path)


def test_verify_and_bench_on_stub_scripts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOTKERNEL_PYTHON", sys.executable)
    base = _contract_script(tmp_path / "base.py")
    loose = _contract_script(tmp_path / "loose.py", rtol=0.5)
    v = server.verify(loose, base, n=2, warmup=0)
    assert v["verdict"] == "invalid"
    assert v["contract_mismatch"] == ["rtol"]
    one = server.verify(base, base, n=1)
    assert "error" in one
    assert "verdict" not in one
    b = server.bench(_contract_script(tmp_path / "wrong.py", ok=False), n=2, warmup=0)
    assert "error" not in b, b
    assert b["all_ok"] is False
    assert b["mean_ms"] == 1.0
    assert len(b["samples"]) == 2
    assert "error" in server.bench(base, n=0)


def _fake_verify(verdict: str, speedup: float | None = None) -> dict[str, Any]:
    return {
        "verdict": verdict,
        "speedup": speedup,
        "gpu": "NVIDIA GeForce RTX 5090",
        "power_limit_w": 575.0,
        "baseline": {"n": 7, "mean_ms": 0.3281, "std_ms": 0.002},
        "candidate": {"n": 7, "mean_ms": 0.1097, "std_ms": 0.001},
    }


def test_record_writes_log_and_regenerates_board(  # noqa: PLR0915 -- one scenario, end to end
    tmp_path: Path,
) -> None:
    out = record(
        "rmsnorm",
        _fake_verify("faster", 2.991),
        note="fused | one pass",
        who="tester",
        cwd=str(tmp_path),
    )
    assert "error" not in out, out
    log = Path(out["log"])
    assert log.exists()
    assert json.loads(log.read_text())["verify"]["verdict"] == "faster"
    board = (tmp_path / "LEADERBOARD.md").read_text()
    assert board.startswith("# Leaderboard")
    assert (
        "| rmsnorm | NVIDIA GeForce RTX 5090 | 575 W | 0.3281 (7) | 0.1097 (7) | 2.99x | "
        "fused / one pass ([log](results/rmsnorm/" in board
    )
    assert out["rows"] == 1
    assert out["superseded_rows"] == 0
    assert out["improved_on_best"] is True
    assert out["keep"] is True
    assert out["previous_best_candidate_ms"] is None
    # A later 'faster' row that is slower than the best so far is not a keep.
    slower = _fake_verify("faster", 2.0)
    slower["candidate"]["mean_ms"] = 0.1600
    r2 = record("rmsnorm", slower, who="tester", cwd=str(tmp_path))
    assert r2["verdict"] == "faster"
    assert r2["keep"] is False
    assert r2["previous_best_candidate_ms"] == 0.1097
    better = _fake_verify("faster", 3.5)
    better["candidate"]["mean_ms"] = 0.0900
    r3 = record("rmsnorm", better, who="tester", cwd=str(tmp_path))
    assert r3["keep"] is True
    assert r3["previous_best_candidate_ms"] == 0.1097
    # A re-run of the same code lands within noise of the best: not a keep, but nothing to revert.
    rerun = _fake_verify("faster", 3.5)
    rerun["candidate"]["mean_ms"] = 0.0905
    r3b = record("rmsnorm", rerun, who="tester", cwd=str(tmp_path))
    assert r3b["keep"] is False
    assert r3b["equivalent_to_best"] is True
    assert "nothing to revert" in r3b["advice"]
    Path(r3b["log"]).unlink()
    # `keep` is scoped to rows with the same who; the all-time best is reported separately.
    other = _fake_verify("faster", 2.5)
    other["candidate"]["mean_ms"] = 0.1300
    r4 = record("rmsnorm", other, who="agent:x, run 2", cwd=str(tmp_path))
    assert r4["keep"] is True
    assert r4["previous_best_candidate_ms"] is None
    assert r4["all_time_best_candidate_ms"] == 0.0900
    assert r4["all_time_best_log"].endswith(Path(r3["log"]).name)
    for p in (Path(r2["log"]), Path(r3["log"]), Path(r4["log"])):
        p.unlink()
    # Other JSON under results/ (bench output, profiles) must not become rows.
    (tmp_path / "results" / "rmsnorm" / "bench_baseline_n5.json").write_text(
        '{"n": 5, "mean_ms": 0.3}'
    )
    (tmp_path / "results" / "profiles").mkdir()
    (tmp_path / "results" / "profiles" / "torch_trace.json").write_text('{"kernels": []}')
    for verdict, cell in (
        ("inconclusive", "no gain"),
        ("slower", "no gain"),
        ("incorrect", "incorrect"),
        ("invalid", "invalid"),
    ):
        r = record("rmsnorm", _fake_verify(verdict, 1.1), cwd=str(tmp_path))
        assert r["speedup_cell"] == cell
    rows = [
        line
        for line in (tmp_path / "LEADERBOARD.md").read_text().splitlines()
        if line.startswith("| rmsnorm")
    ]
    assert len(rows) == 5
    # The table is a pure function of the logs: delete one, re-record, and it is gone.
    log.unlink()
    r = record("softmax", _fake_verify("faster", 1.5), who="tester", cwd=str(tmp_path))
    text = (tmp_path / "LEADERBOARD.md").read_text()
    assert r["rows"] == 5
    assert "2.99x" not in text
    assert "| softmax |" in text
    assert text.index("| rmsnorm |") < text.index("| softmax |")  # sorted by target


def test_record_lists_superseded_logs_separately(tmp_path: Path) -> None:
    record("rmsnorm", _fake_verify("faster", 1.5), who="tester", cwd=str(tmp_path))
    old = tmp_path / "results" / "rmsnorm" / "superseded-no-l2-flush"
    old.mkdir()
    (old / "20260101-000000.json").write_text(
        json.dumps(
            {
                "target": "rmsnorm",
                "note": "old timing",
                "who": "tester",
                "commit": "abc1234",
                "recorded_at": "20260101-000000",
                "verify": _fake_verify("faster", 3.9),
            }
        )
    )
    r = record("rmsnorm", _fake_verify("inconclusive", 1.0), who="tester", cwd=str(tmp_path))
    assert r["rows"] == 2
    assert r["superseded_rows"] == 1
    text = (tmp_path / "LEADERBOARD.md").read_text()
    main, sup = text.split("## Superseded, not counted")
    assert "3.90x" not in main
    assert "| no-l2-flush | rmsnorm |" in sup
    assert "3.90x" in sup
    assert "2026-01-01" in sup


def test_record_separates_models_with_the_same_architecture(tmp_path: Path) -> None:
    first: dict[str, Any] = _fake_verify("faster", 2) | {"gpu": "GPU A", "sm": "sm_89"}
    second = first | {"gpu": "GPU B"}
    for sample in (first, second):
        result = record("target", sample, who="runner", cwd=str(tmp_path))
        assert result["keep"]
        assert result["all_time_best_candidate_ms"] is None
    rerun = record("target", first, who="runner", cwd=str(tmp_path))
    assert not rerun["keep"]
    assert rerun["previous_best_candidate_ms"] == first["candidate"]["mean_ms"]


def test_record_rerun_of_best_that_does_not_reproduce(tmp_path: Path) -> None:
    record("t", _fake_verify("faster", 2.99), who="runner", cwd=str(tmp_path))
    rerun = record("t", _fake_verify("inconclusive"), who="runner", cwd=str(tmp_path))
    assert (rerun["keep"], rerun["equivalent_to_best"]) == (False, True)
    assert "did not reproduce" in rerun["advice"]
    wrong = record("t", _fake_verify("incorrect"), who="runner", cwd=str(tmp_path))
    assert (wrong["equivalent_to_best"], wrong["advice"]) == (
        False,
        "revert or fix the candidate; this row is not a win",
    )


def test_record_rejects_garbage() -> None:
    assert "error" in record("x", "not json")
    assert "error" in record("x", {"verdict": "faster"})


# ----------------------------------------------------------------------------- contract / new


def test_examples_vendor_the_same_contract() -> None:
    """One source for the contract: the template in the package and the copy in examples/."""
    assert (REPO / "examples" / "_hotkernel_contract.py").read_text(
        encoding="utf-8"
    ) == contract_source()
    assert contract_protocol() == 3
    assert "import hotkernel" not in contract_source()  # runs where hotkernel is not installed


def _contract_target(**kw: object) -> Any:  # noqa: ANN401 -- the contract's Target, torch-typed
    """Build a Target from the shipped contract; checking an output needs torch, not a GPU."""
    pytest.importorskip("torch")
    spec = importlib.util.spec_from_file_location("_hk_contract", scaffold.CONTRACT_TEMPLATE)
    assert spec is not None
    assert spec.loader is not None
    contract = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(contract)
    return contract.Target(
        name="t", dtype="fp32", shapes={"x": (4,)}, rotate=("x",), reference=lambda x: x, **kw
    )


def test_contract_exact_mode_compares_bits() -> None:
    torch = pytest.importorskip("torch")
    loose, exact = _contract_target(), _contract_target(exact=True)
    b = torch.tensor([1.0, 2.0, 3.0])
    nudged = b.clone()
    nudged[2] = torch.nextafter(nudged[2], torch.tensor(4.0))
    assert loose._matches(nudged, (b,))
    assert not exact._matches(nudged, (b,))  # one ulp
    a = torch.tensor([1.0, -0.0, float("nan"), 3.0])
    assert not loose._matches(a.clone(), (a,))  # allclose: NaN is not close to NaN
    assert exact._matches(a.clone(), (a,))  # same NaN payload, same signed zero
    zero = a.clone()
    zero[1] = 0.0
    assert not exact._matches(zero, (a,))  # -0.0 is not 0.0 bit for bit
    assert not exact._matches(a.double(), (a,))  # nor is the same value in another dtype
    assert not exact._matches(a[:2], (a,))  # nor a different shape
    u8 = torch.arange(256, dtype=torch.uint8).reshape(16, 16)
    assert exact._matches(u8.t().contiguous().t(), (u8,))  # layout does not matter, values do


def test_contract_cases_name_the_first_failure() -> None:
    torch = pytest.importorskip("torch")

    def edge_cases() -> list[tuple[Any, ...]]:
        return [(torch.ones(3),), (torch.arange(5.0)[::2],), (-torch.zeros(7),)]

    t = _contract_target(exact=True, cases=edge_cases)
    assert t.first_failing_case(lambda x: x.clone()) is None
    assert t.first_failing_case(lambda x: x.contiguous() + 0.0) == 2  # -0.0 + 0.0 is +0.0
    assert t.first_failing_case(lambda x: x.as_strided(x.shape, (1,)) * 1) == 1  # stride ignored
    assert _contract_target().first_failing_case(lambda _x: None) is None  # no cases given


def test_verify_holds_exact_mode_and_cases_to_the_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOTKERNEL_PYTHON", sys.executable)
    base = _contract_script(
        tmp_path / "base.py", exact=True, cases="edge_cases", cases_failed_at=None
    )
    loose = _contract_script(tmp_path / "loose.py", cases="edge_cases", cases_failed_at=None)
    fewer = _contract_script(tmp_path / "fewer.py", exact=True)
    for candidate, dropped in ((loose, "exact"), (fewer, "cases")):
        v = server.verify(candidate, base, n=2, warmup=0)
        assert v["contract_mismatch"] == [dropped], v
    wrong = _contract_script(
        tmp_path / "wrong.py", ok=False, exact=True, cases="edge_cases", cases_failed_at=1
    )
    assert server.verify(wrong, base, n=2, warmup=0)["verdict"] == "incorrect"


def test_new_target_exact_flag(tmp_path: Path) -> None:
    r = new_target("cvt", "torch:relu", "16", dtype="fp32", out_dir=str(tmp_path), exact=True)
    assert "error" not in r, r
    baseline = Path(r["files"]["baseline"]).read_text(encoding="utf-8")
    ast.parse(baseline)
    assert "EXACT = True" in baseline
    assert "exact=EXACT" in baseline
    plain = new_target("cvt2", "torch:relu", "16", out_dir=str(tmp_path))
    assert "EXACT = False" in Path(plain["files"]["baseline"]).read_text(encoding="utf-8")
    args = build_parser().parse_args(["cvt", "--from", "torch:relu", "--shape", "16", "--exact"])
    assert args.exact is True
    tool = server.new_target("cvt3", "torch:relu", "16", out_dir=str(tmp_path), exact=True)
    assert "EXACT = True" in Path(tool["files"]["baseline"]).read_text(encoding="utf-8")


def test_new_target_scaffolds_three_files(  # noqa: PLR0915 -- one scenario, end to end
    tmp_path: Path,
) -> None:
    r = new_target(
        "gelu", "torch.nn.functional:gelu", "4096x8192", dtype="bf16", out_dir=str(tmp_path)
    )
    assert "error" not in r, r
    files = {k: Path(v) for k, v in r["files"].items()}
    assert files["contract"].name == "_hotkernel_contract.py"
    assert files["contract"].exists()
    baseline = files["baseline"].read_text(encoding="utf-8")
    candidate = files["candidate"].read_text(encoding="utf-8")
    assert "getattr(importlib.import_module('torch.nn.functional'), 'gelu')" in baseline
    assert "SHAPES = {'x': (4096, 8192)}" in baseline
    assert "ROTATE = ('x',)" in baseline
    assert "assert PROTOCOL == 3" in baseline
    assert "def reference(x):" in baseline
    assert "from gelu_baseline import baseline_fn, run" in candidate
    assert "def gelu_candidate(x):" in candidate
    assert "import hotkernel" not in baseline + candidate
    # Refuses to clobber, unless forced.
    again = new_target("gelu", "torch.nn.functional:gelu", "4096x8192", out_dir=str(tmp_path))
    assert "error" in again
    assert "already exists" in again["error"]
    forced = new_target(
        "gelu", "torch.nn.functional:gelu", "4096x8192", out_dir=str(tmp_path), force=True
    )
    assert "error" not in forced
    # Extra inputs, a file-based function and a stale contract.
    user = tmp_path / "mykernels.py"
    user.write_text("def fused(x, w):\n    return x * w\n")
    r2 = new_target("scaled", f"{user}:fused", "1024x1024", extra=["w:1024"], out_dir=str(tmp_path))
    assert "error" not in r2, r2
    b2 = Path(r2["files"]["baseline"]).read_text(encoding="utf-8")
    assert "spec_from_file_location" in b2
    assert "def reference(x, w):" in b2
    assert "SHAPES = {'x': (1024, 1024), 'w': (1024,)}" in b2
    # A separate reference function (module or file form) for baselines that cannot run in fp32.
    r3 = new_target(
        "attn",
        "mymod:attn_cudnn",
        "1x32x1x128",
        extra=["k:1x8x32768x128", "v:1x8x32768x128"],
        rotate=["k", "v"],
        out_dir=str(tmp_path),
        reference="mymod:attn_reference_fp32",
    )
    assert "error" not in r3, r3
    b3 = Path(r3["files"]["baseline"]).read_text(encoding="utf-8")
    assert "reference_fn = getattr(importlib.import_module('mymod'), 'attn_reference_fp32')" in b3
    assert "baseline_fn = getattr(importlib.import_module('mymod'), 'attn_cudnn')" in b3
    assert "ROTATE = ('k', 'v')" in b3
    assert "def reference(x, k, v):" in b3
    assert "return reference_fn(x.float(), k.float(), v.float()).to(k.dtype)" in b3
    assert "reference_name='mymod:attn_reference_fp32 in fp32'" in b3
    assert "reference_fn = baseline_fn" in baseline  # the default when --reference is absent
    # Derived inputs: derive() turns the raw random tensors into what the call takes (a quantizer),
    # the reference gets them as they are, and min_bytes sizes the rotation.
    r4 = new_target(
        "int4",
        "paths:int4pack_mm",
        "8192",
        extra=["w:8192x8192"],
        rotate=["w"],
        out_dir=str(tmp_path),
        reference="paths:reference_fp32",
        derive="paths:quantize",
        inputs="x,w_q,scales",
        min_bytes=35684352,
        flops=2 * 8192 * 8192,
    )
    assert "error" not in r4, r4
    b4 = Path(r4["files"]["baseline"]).read_text(encoding="utf-8")
    c4 = Path(r4["files"]["candidate"]).read_text(encoding="utf-8")
    ast.parse(b4)
    ast.parse(c4)
    assert "derive_fn = getattr(importlib.import_module('paths'), 'quantize')" in b4
    assert "SHAPES = {'x': (8192,), 'w': (8192, 8192)}  # raw random inputs, before derive()" in b4
    assert "INPUTS = ('x', 'w_q', 'scales')" in b4
    assert "MIN_BYTES = 35684352" in b4
    assert "def reference(x, w_q, scales):" in b4
    assert (
        "return reference_fn(x, w_q, scales).to(TARGET.dtype)" in b4
    )  # no .float(): codes stay codes
    assert "min_bytes=MIN_BYTES" in b4
    assert "derive=derive_fn, derive_name='paths:quantize'" in b4
    assert "reference_name='paths:reference_fp32 on the derived inputs'" in b4
    assert "def int4_candidate(x, w_q, scales):" in c4
    assert "return baseline_fn(x, w_q, scales)" in c4
    assert r4["derive"] == {"function": "paths:quantize", "inputs": ["x", "w_q", "scales"]}
    assert r4["min_bytes"] == 35684352
    assert r4["inputs"] == {"x": [8192], "w": [8192, 8192]}
    # The list form of inputs and the file form of derive; without min_bytes the knob is still
    # there, as None. min_bytes alone (no derive) adds only its line.
    r5 = new_target(
        "int4f",
        f"{user}:fused",
        "8192",
        extra=["w:8192x8192"],
        rotate=["w"],
        out_dir=str(tmp_path),
        reference=f"{user}:fused",
        derive=f"{user}:fused",
        inputs=["x", "w_q"],
    )
    assert "error" not in r5, r5
    b5 = Path(r5["files"]["baseline"]).read_text(encoding="utf-8")
    assert "sys.modules['_hk_user_mykernels_derive'] = _mod_derive_fn" in b5
    assert "INPUTS = ('x', 'w_q')" in b5
    assert "derive_name='mykernels.py:fused'" in b5
    assert "MIN_BYTES = None  #" in b5
    assert "min_bytes=MIN_BYTES" in b5
    assert "min_bytes" not in r5
    r6 = new_target("mb", "torch:relu", "16", out_dir=str(tmp_path), min_bytes=64)
    b6 = Path(r6["files"]["baseline"]).read_text(encoding="utf-8")
    assert "MIN_BYTES = 64  # bytes one call must read; sizes the rotation K" in b6
    assert "min_bytes=MIN_BYTES" in b6
    assert "derive" not in b6
    assert "INPUTS" not in b6
    # Without --derive nothing changes.
    assert "derive" not in baseline
    assert "INPUTS" not in baseline
    assert "MIN_BYTES" not in baseline
    assert "min_bytes" not in baseline
    assert ".to(x.dtype)" in baseline
    files["contract"].write_text("# stale\nPROTOCOL = 2\n", encoding="utf-8")
    stale = new_target("other", "torch:relu", "16", out_dir=str(tmp_path))
    assert "error" in stale
    assert "differs" in stale["error"]


def test_new_target_rejects_bad_input() -> None:
    assert "error" in new_target("Bad-Name", "torch:relu", "16")
    assert "error" in new_target("ok", "torchrelu", "16")  # no colon
    assert "error" in new_target("ok", "torch:relu", "16x0")
    assert "error" in new_target("ok", "torch:relu", "16", extra=["noshape"])
    assert "error" in new_target("ok", "torch:relu", "16", rotate=["y"])
    # derive needs inputs and a separate reference; inputs needs derive; min_bytes is a byte count.
    assert "needs --inputs" in new_target("ok", "m:f", "16", derive="m:d", reference="m:r")["error"]
    assert "needs --reference" in new_target("ok", "m:f", "16", derive="m:d", inputs="a,b")["error"]
    assert (
        "only goes with --derive"
        in new_target("ok", "m:f", "16", inputs="a,b", reference="m:r")["error"]
    )
    assert (
        "duplicate"
        in new_target("ok", "m:f", "16", derive="m:d", inputs="a,a", reference="m:r")["error"]
    )
    assert (
        "bad input name"
        in new_target("ok", "m:f", "16", derive="m:d", inputs="1a", reference="m:r")["error"]
    )
    assert "error" in new_target("ok", "m:f", "16", derive="m:d", inputs=" , ", reference="m:r")
    assert "error" in new_target("ok", "m:f", "16", derive="nocolon", inputs="a", reference="m:r")
    assert "error" in new_target("ok", "m:f", "16", min_bytes=0)


def test_new_cli_parser() -> None:
    a = build_parser().parse_args(
        [
            "gelu",
            "--from",
            "torch.nn.functional:gelu",
            "--shape",
            "4096x8192",
            "--extra",
            "w:8192",
            "--out",
            "targets",
            "--flops",
            "100",
        ]
    )
    assert a.target == "gelu"
    assert a.from_ == "torch.nn.functional:gelu"
    assert a.extra == ["w:8192"]
    assert a.dtype == "bf16"
    assert a.flops == 100
    assert a.iters == 50
    assert a.derive is None
    assert a.inputs is None
    assert a.min_bytes is None
    d = build_parser().parse_args(
        [
            "int4",
            "--from",
            "p:mm",
            "--shape",
            "8192",
            "--extra",
            "w:8192x8192",
            "--rotate",
            "w",
            "--reference",
            "p:ref",
            "--derive",
            "p:quantize",
            "--inputs",
            "x,w_q,scales",
            "--min-bytes",
            "35684352",
        ]
    )
    assert d.derive == "p:quantize"
    assert d.inputs == "x,w_q,scales"
    assert d.min_bytes == 35684352


def test_new_target_tool_passes_derive_through(tmp_path: Path) -> None:
    r = server.new_target(
        "q",
        "m:f",
        "16",
        extra=["w:16x16"],
        rotate=["w"],
        out_dir=str(tmp_path),
        reference="m:r",
        derive="m:d",
        inputs=["x", "codes"],
        min_bytes=128,
    )
    assert "error" not in r, r
    assert r["derive"] == {"function": "m:d", "inputs": ["x", "codes"]}
    assert r["min_bytes"] == 128
    assert "def q_candidate(x, codes):" in Path(r["files"]["candidate"]).read_text(encoding="utf-8")


def test_python_or_error_treats_placeholder_as_unset(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("HOTKERNEL_PYTHON", "/some/venv/bin/python")
    assert interpreter.python_or_error() == "/some/venv/bin/python"
    monkeypatch.setattr(interpreter, "_probe_torch_python", lambda: None)  # PATH has no torch
    err: str | dict[str, Any] = {}
    for unset in ("", "   ", "${user_config.hotkernel_python}"):
        monkeypatch.setenv("HOTKERNEL_PYTHON", unset)
        err = interpreter.python_or_error()
        assert isinstance(err, dict)
        assert "HOTKERNEL_PYTHON is not set" in err["error"]
        assert "claude plugin configure" in err["error"]
    monkeypatch.delenv("HOTKERNEL_PYTHON")
    assert server.profile(["python", "x.py"], cwd=str(tmp_path)) == err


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
