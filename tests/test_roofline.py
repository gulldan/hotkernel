"""Roofline floors and precisions, and how spec, derived and calibrated rates feed them."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from hotkernel.device import arch, calibration, info, specs
from hotkernel.roofline import floors
from hotkernel.roofline.tool import roofline
from hotkernel.runtime import interpreter

RMSNORM: dict[str, Any] = {"flops": 134217728, "bytes": 134217728}


# What calibrate()'s worker measured on a GB10, torch 2.15.0+cu132, without the detail rows
# and the UUID.
GB10_CALIBRATION: dict[str, Any] = {
    "read_gbs": 235.9,
    "write_gbs": 198.1,
    "copy_gbs": 222.8,
    "gemm": {
        "nvfp4": {"ms": 3.11787, "tflops": 352.6, "rel_err": 0.0017},
        "mxfp4": {
            "unsupported": "NotImplementedError: MXFP4 scaling only supported in CUDA for B200/B300"
        },
        "fp6": {"unsupported": "torch has no fp6 dtype"},
    },
    "fp64_tflops": 0.4,
    "fp32_tflops": 19.2,
    "tf32_tflops": 37.6,
    "fp16_tflops": 95.4,
    "bf16_tflops": 95.8,
    "int8_tflops": 155.4,
    "fp8_tflops": 197.4,
    "mxfp8_tflops": 176.2,
    "nvfp4_tflops": 352.6,
    "mxfp4_tflops": None,
}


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
    measured = {"copy_gbs": 900.0, "bf16_tflops": 160.0, "fp8_tflops": 320.0}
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
    assert (precisions["mem_gbs"], precisions["mem_source"]) == (900.0, "measured copy")
    assert rows["bf16"]["memory_floor_ms"] == pytest.approx(2e8 / 900e6, abs=1e-5)
    assert rows["int4"]["memory_floor_ms"] == pytest.approx(0.5e8 / 900e6, abs=1e-5)


def test_offline_architecture_does_not_borrow_another_models_peaks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        info, "workload_device", lambda: pytest.fail("offline target probed hardware")
    )
    assert roofline(arch="8.9")["peak_tflops"] is None
    report = roofline(
        arch="sm_89", peak_tflops=100, mem_gbs=500, flops=1_000_000_000, bytes=1_000_000
    )
    assert report["gpu"] is None
    assert report["sm"] == "sm_89"
    assert report["bound"] == "compute"
    assert report["attainable_ms"] == pytest.approx(0.01)
    assert roofline(gpu="sm_100a")["sm"] == "sm_100a"
    assert "error" in roofline(gpu="rtx4090", arch="sm_121")
    assert "error" in roofline(arch="sm_89", measured_mem_gbs=-1)


@pytest.mark.usefixtures("gb10")
def test_roofline_on_gb10_without_calibration_invents_nothing() -> None:
    r = roofline(**RMSNORM)
    assert (r["gpu"], r["sm"]) == ("NVIDIA GB10", "sm_121")
    assert (r["peak_tflops"], r["mem_gbs"]) == (None, None)
    assert r["missing_peaks"] == ["peak_tflops", "mem_gbs"]
    assert "bound" not in r
    assert "attainable_ms" not in r
    assert "Run calibrate()" in r["note"]
    fp32 = roofline(**RMSNORM, dtype="fp32")
    assert fp32["compute_floor_ms"] == pytest.approx(0.00452, abs=1e-5)
    assert "attainable_ms" not in fp32
    assert fp32["sources"] == {"peak_tflops": "derived", "mem_gbs": None}


def test_calibrate_caches_and_feeds_roofline(monkeypatch: pytest.MonkeyPatch, gb10: str) -> None:
    runs = []

    def worker(mode: str, script: str, *_: object, **__: object) -> dict[str, Any]:
        runs.append((mode, Path(script).name))
        return {"uuid": gb10, "copy_gbs": 240.0, "bf16_tflops": 90.0, "fp32_tflops": 28.0}

    monkeypatch.setattr(interpreter, "run_torch_worker", worker)
    first = calibration.calibrate()
    assert (first["cached"], runs) == (False, [("calibrate", "contract.py")])
    path = Path(first["calibration_file"])
    assert path.is_file()
    assert path.name == f"calibration_{gb10}_580.178.04_torch2.15.0+cu132_NoneW.json"
    assert (calibration.calibrate()["cached"], len(runs)) == (True, 1)
    assert (calibration.calibrate(force=True)["cached"], len(runs)) == (False, 2)

    r = roofline(**RMSNORM)
    assert (r["peak_tflops"], r["peak_tflops_measured"]) == (None, 90.0)
    assert r["bound_measured"] == "memory"
    assert r["attainable_ms_measured"] == pytest.approx(134217728 / 240e9 * 1e3, abs=1e-5)
    assert "fill the gap from calibrate()" in r["note"]
    assert r["sources"] == {
        "peak_tflops": None,
        "mem_gbs": None,
        "peak_tflops_measured": "measured",
        "mem_gbs_measured": "measured copy",
    }
    manual = roofline(**RMSNORM, measured_mem_gbs=200)
    assert (manual["mem_gbs_measured"], manual["sources"]["mem_gbs_measured"]) == (200, "manual")


def test_calibrated_types_feed_roofline_precisions(
    monkeypatch: pytest.MonkeyPatch, gb10: str
) -> None:
    runs = []

    def worker(*_: object, **__: object) -> dict[str, Any]:
        runs.append(1)
        return {**GB10_CALIBRATION, "uuid": gb10}

    monkeypatch.setattr(interpreter, "run_torch_worker", worker)
    path = Path(calibration.calibrate()["calibration_file"])
    precisions = roofline(**RMSNORM)["precisions"]
    assert (precisions["mem_gbs"], precisions["mem_source"]) == (222.8, "measured copy")
    rows = precisions["types"]
    assert "fp64" not in rows
    assert (rows["nvfp4"]["peak_tflops"], rows["nvfp4"]["source"]) == (352.6, "measured")
    assert (rows["fp32"]["peak_tflops"], rows["fp32"]["source"]) == (19.2, "measured")
    assert (rows["mxfp4"]["peak_tflops"], rows["mxfp4"]["source"]) == (None, None)
    assert rows["mxfp4"]["memory_floor_ms"] == pytest.approx(
        134217728 * 4.25 / 16 / 222.8e6, abs=1e-5
    )
    assert (
        rows["nvfp4"]["attainable_ms"]
        < rows["fp8"]["attainable_ms"]
        < rows["bf16"]["attainable_ms"]
    )

    old = json.loads(path.read_text())
    del old["format"], old["nvfp4_tflops"]
    path.write_text(json.dumps(old))
    assert "mem_gbs_measured" not in roofline(**RMSNORM)  # an older format is no calibration
    assert (calibration.calibrate()["cached"], len(runs)) == (False, 2)
    assert (calibration.calibrate()["cached"], len(runs)) == (True, 2)


def test_measured_reference_takes_reads_and_writes_at_their_own_rates(
    monkeypatch: pytest.MonkeyPatch, gb10: str
) -> None:
    monkeypatch.setattr(
        interpreter, "run_torch_worker", lambda *_, **__: {**GB10_CALIBRATION, "uuid": gb10}
    )
    calibration.calibrate()
    reads, writes = 100_663_296, 33_554_432  # three times as much read as written
    reference_ms = (reads / 235.9 + writes / 198.1) / 1e6  # shorter than at the copy's 222.8
    split = roofline(flops=RMSNORM["flops"], read_bytes=reads, write_bytes=writes)
    assert split["memory_floor_ms_measured"] == pytest.approx(reference_ms, abs=1e-5)
    assert split["mem_gbs_measured"] == round((reads + writes) / reference_ms / 1e6, 1)
    assert split["sources"]["mem_gbs_measured"] == "measured read/write"
    both = roofline(**RMSNORM, read_bytes=reads, write_bytes=writes)
    assert both["attainable_ms_measured"] == split["attainable_ms_measured"]
    half = roofline(**RMSNORM, read_bytes=RMSNORM["bytes"] // 2, write_bytes=RMSNORM["bytes"] // 2)
    assert (half["mem_gbs_measured"], half["sources"]["mem_gbs_measured"]) == (
        222.8,
        "measured copy",
    )  # a GB10 copies faster than its separate read and write rates allow
    for kind, (r, w) in {"read": (RMSNORM["bytes"], 0), "write": (0, RMSNORM["bytes"])}.items():
        alone = roofline(**RMSNORM, read_bytes=r, write_bytes=w)
        assert alone["sources"]["mem_gbs_measured"] == f"measured {kind}"
    copy = roofline(**RMSNORM)
    assert copy["memory_floor_ms_measured"] == pytest.approx(RMSNORM["bytes"] / 222.8e6, abs=1e-5)
    for wrong in ({"read_bytes": reads}, {"read_bytes": reads, "write_bytes": -1}):
        assert "error" in roofline(**RMSNORM, **wrong)
    assert "error" in roofline(**RMSNORM, read_bytes=reads, write_bytes=0)  # sums to 3/4 of bytes
    manual = roofline(**RMSNORM, measured_mem_gbs=200, read_bytes=reads, write_bytes=writes)
    assert (manual["mem_gbs_measured"], manual["sources"]["mem_gbs_measured"]) == (200, "manual")


def test_mixed_traffic_takes_the_stricter_of_split_and_copy() -> None:
    gb10 = {"read_gbs": 235.9, "write_gbs": 198.1, "copy_gbs": 222.8}  # live, 2026-11-29
    rtx4090 = {"read_gbs": 953.6, "write_gbs": 913.4, "copy_gbs": 922.3}
    half = (67_108_864, 67_108_864)
    assert calibration.reference_gbs(gb10, *half) == (222.8, "copy")
    rate, kind = calibration.reference_gbs(rtx4090, *half) or (0.0, "")
    assert (round(rate, 1), kind) == (933.1, "read/write")
    assert calibration.reference_gbs(gb10, 2e6, 0) == (235.9, "read")
    assert calibration.reference_gbs(gb10, 0, 2e6) == (198.1, "write")  # below copy, its own rate
    assert calibration.reference_gbs(gb10) == (222.8, "copy")
    assert calibration.reference_gbs({"copy_gbs": 800.0}, 2e6, 1e6) == (800.0, "copy")
    assert calibration.reference_gbs({"read_gbs": 1000.0, "write_gbs": 500.0}, 2e6, 1e6) == (
        750.0,
        "read/write",
    )
    assert calibration.reference_gbs({}, 2e6, 1e6) is None
