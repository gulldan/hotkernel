"""Rates the CUDA driver reports for each device, and the peaks that follow from them.

For a card the spec table does not list, device_facts() reads the driver and derived_peaks() turns
the attributes into theoretical bandwidth and FP32 peaks; tensor-core peaks come from calibrate().
"""

from __future__ import annotations

import ctypes
from typing import Any, TypeGuard

# CUdevice_attribute values from cuda.h.
_ATTRIBUTES = {
    "registers_per_block": 12,
    "clock_khz": 13,
    "sms": 16,
    "integrated": 18,
    "memory_clock_khz": 36,
    "bus_width_bits": 37,
    "l2_bytes": 38,
    "threads_per_sm": 39,
    "shared_per_sm_bytes": 81,
    "registers_per_sm": 82,
    "shared_per_block_optin_bytes": 97,
}
# What one block's tile has to fit, and what the SM shares between resident blocks.
LIMITS = (
    "shared_per_block_optin_bytes",
    "shared_per_sm_bytes",
    "registers_per_block",
    "registers_per_sm",
    "threads_per_sm",
    "l2_bytes",
)

# FP32 add/multiply/multiply-add results per clock per SM, the "32-bit floating-point add,
# multiply, multiply-add" row of "Throughput of Native Arithmetic Instructions", read
# 2026-11-28 from the CUDA C++ Best Practices Guide 13.5, where CUDA 13 moved the table: 64
# for 7.5 and 8.0, 128 for 8.6 to 12.1.
#   https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#throughput-of-native-arithmetic-instructions
# And from the CUDA C++ Programming Guide 12.9: 128 for 5.x, 64 for 6.0, 128 for 6.1 and 6.2,
# 64 for 7.x and 8.0, 128 for 8.6 to 12.0.
#   https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html#arithmetic-instructions
_FP32_PER_CLOCK = {
    "sm_50": 128,
    "sm_52": 128,
    "sm_53": 128,
    "sm_60": 64,
    "sm_61": 128,
    "sm_62": 128,
    "sm_70": 64,
    "sm_72": 64,
    "sm_75": 64,
    "sm_80": 64,
    "sm_86": 128,
    "sm_89": 128,
    "sm_90": 128,
    "sm_100": 128,
    "sm_103": 128,
    "sm_120": 128,
    "sm_121": 128,
}


def nonzero(value: float | None) -> TypeGuard[float]:
    """Tell whether a rate or a driver attribute is known: None and 0 both mean unknown."""
    return value is not None and value != 0


def device_facts() -> list[dict[str, Any]]:
    """Read each CUDA device's rates and LIMITS from the driver API; gpu_info() joins them by UUID.

    Returns [] without a driver. An attribute the driver reports as 0 comes back as None.
    """
    try:
        cuda = ctypes.CDLL("libcuda.so.1")
    except OSError:
        return []
    count = ctypes.c_int()
    if cuda.cuInit(0) or cuda.cuDeviceGetCount(ctypes.byref(count)):
        return []
    facts = []
    for ordinal in range(count.value):
        device, uuid = ctypes.c_int(), ctypes.create_string_buffer(16)
        if cuda.cuDeviceGet(ctypes.byref(device), ordinal) or cuda.cuDeviceGetUuid(uuid, device):
            continue
        attr = {}
        for key, code in _ATTRIBUTES.items():
            value = ctypes.c_int()
            failed = cuda.cuDeviceGetAttribute(ctypes.byref(value), code, device)
            attr[key] = None if failed else value.value
        h = uuid.raw.hex()
        facts.append(
            {
                "uuid": f"GPU-{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:]}",
                "sms": attr["sms"] or None,
                "clock_mhz": attr["clock_khz"] / 1000 if nonzero(attr["clock_khz"]) else None,
                "memory_clock_mhz": (
                    attr["memory_clock_khz"] / 1000 if nonzero(attr["memory_clock_khz"]) else None
                ),
                "bus_width_bits": attr["bus_width_bits"] or None,
                **{k: attr[k] or None for k in LIMITS},
                "integrated": bool(attr["integrated"]),
            }
        )
    return facts


def derived_peaks(facts: dict[str, Any]) -> dict[str, Any]:
    """Return the theoretical peaks that follow from device_facts() and the device's sm.

    DRAM bandwidth is two transfers per memory clock over the bus; CUDA-core FP32 is one FMA
    (two flops) per result per clock. No bandwidth for an integrated GPU: the GB10 driver
    reports its LPDDR5X-8533 transfer rate (8533 MHz, 256 bit) as the memory clock, so the
    formula gives 546 GB/s for a 273 GB/s part. calibrate() measures it instead.
    """
    sms, clock, mem, bus = (
        facts.get(k) for k in ("sms", "clock_mhz", "memory_clock_mhz", "bus_width_bits")
    )
    if facts.get("integrated"):
        mem = None
    per_clock = _FP32_PER_CLOCK.get(facts.get("sm", ""))
    fp32 = (
        sms * per_clock * 2 * clock / 1e6
        if nonzero(sms) and nonzero(per_clock) and nonzero(clock)
        else None
    )
    return {
        "mem_gbs": round(2 * mem * bus / 8 / 1e3, 1) if mem and bus else None,
        "fp32_tflops": round(fp32, 1) if nonzero(fp32) else None,
    }
