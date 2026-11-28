"""The GPU: spec sheets, architectures, driver rates, nvidia-smi and the active device."""

from __future__ import annotations

import ctypes
import json
from typing import Any

import pytest

from hotkernel.device import arch, driver, info, specs
from hotkernel.roofline import floors
from hotkernel.roofline.tool import roofline
from hotkernel.runtime import interpreter, process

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


def test_unlisted_device_uses_driver_architecture(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    row = "NVIDIA GB10, 580.178.04, [N/A], [N/A], 12.1, 3003"
    monkeypatch.setattr(process, "run", lambda *_args, **_kwargs: {"returncode": 0, "stdout": row})
    gpu = info.gpu_info()["gpus"][0]
    assert (gpu["sm"], gpu["memory_mib"], gpu["power_limit_w"]) == ("sm_121", None, None)
    report = roofline(bytes=2_000_000, measured_mem_gbs=200)
    assert report["gpu"] == gpu["name"]
    assert report["sm"] == gpu["sm"]
    assert report["missing_peaks"] == ["peak_tflops", "mem_gbs"]
    assert report["memory_floor_ms_measured"] == pytest.approx(0.01)
    assert "attainable_ms" not in report
    assert "attainable_ms_measured" not in report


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
    assert roofline()["gpu"] == "second"
    monkeypatch.setattr(process, "run", lambda *_args, **_kwargs: {"returncode": 1})
    assert "error" in roofline()
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    monkeypatch.setattr(interpreter, "python_or_error", lambda: {"error": "no torch"})
    assert "error" in roofline()


def test_telemetry_matches_target_device_even_with_identical_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = "GPU, 1, 250, 1200, 40, GPU-first, 8.9\nGPU, 2, 150, 1100, 35, GPU-second, 8.9"
    monkeypatch.setattr(process, "run", lambda *_args, **_kwargs: {"returncode": 0, "stdout": rows})
    assert info.nvidia_smi_state("GPU", "second")["power_limit_w"] == 150
    assert info.nvidia_smi_state("GPU")["power_limit_w"] is None


class _FakeLibcuda:
    """libcuda.so.1 with one device whose attributes are `values`; a missing code fails."""

    def __init__(self, values: dict[int, int]) -> None:
        self.values = values

    @staticmethod
    def cuInit(_flags: int) -> int:  # noqa: N802 -- the driver API's name
        return 0

    @staticmethod
    def cuDeviceGetCount(count: Any) -> int:  # noqa: ANN401, N802 -- a ctypes byref
        count._obj.value = 1
        return 0

    @staticmethod
    def cuDeviceGet(device: Any, ordinal: int) -> int:  # noqa: ANN401, N802 -- a ctypes byref
        device._obj.value = ordinal
        return 0

    @staticmethod
    def cuDeviceGetUuid(uuid: Any, _device: Any) -> int:  # noqa: ANN401, N802 -- a ctypes buffer
        ctypes.memmove(uuid, bytes(range(16)), 16)
        return 0

    def cuDeviceGetAttribute(self, value: Any, code: int, _device: Any) -> int:  # noqa: ANN401, N802
        if code not in self.values:
            return 1
        value._obj.value = self.values[code]
        return 0


def test_device_facts_read_the_limits_a_tile_must_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    # cuDeviceGetAttribute on an RTX 4090, driver 580: codes 12, 38, 39, 81, 82, 97 of cuda.h.
    values = {12: 65536, 38: 75497472, 39: 1536, 81: 102400, 82: 65536, 97: 101376, 16: 128}
    monkeypatch.setattr(ctypes, "CDLL", lambda _name: _FakeLibcuda(values))
    (fact,) = driver.device_facts()
    assert fact["uuid"] == "GPU-00010203-0405-0607-0809-0a0b0c0d0e0f"
    assert {k: fact[k] for k in driver.LIMITS} == {
        "shared_per_block_optin_bytes": 101376,
        "shared_per_sm_bytes": 102400,
        "registers_per_block": 65536,
        "registers_per_sm": 65536,
        "threads_per_sm": 1536,
        "l2_bytes": 75497472,
    }
    assert (fact["sms"], fact["clock_mhz"]) == (128, None)  # a failed attribute is unknown
    monkeypatch.setattr(ctypes, "CDLL", lambda _name: _FakeLibcuda({}))
    assert all(v is None for k, v in driver.device_facts()[0].items() if k in driver.LIMITS)


@pytest.mark.usefixtures("gb10")
def test_gpu_info_reads_gb10_unknown_fields() -> None:
    gpu = info.gpu_info()["gpus"][0]
    assert gpu["memory_mib"] is None
    assert gpu["power_limit_w"] is None
    assert (gpu["name"], gpu["driver"], gpu["compute_cap"], gpu["max_sm_clock_mhz"]) == (
        "NVIDIA GB10",
        "580.178.04",
        "12.1",
        3003.0,
    )
    assert (gpu["sm"], gpu["sms"], gpu["roofline_entry"]) == ("sm_121", 48, None)
    assert gpu["derived_peaks"] == {"mem_gbs": None, "fp32_tflops": 29.7}
    assert gpu["tensor_types"] == arch.tensor_types("sm_121")
    assert gpu["tensor_types"]["nvfp4"] == ("fp32",)
    assert (gpu["shared_per_block_optin_bytes"], gpu["registers_per_sm"]) == (101376, 65536)
