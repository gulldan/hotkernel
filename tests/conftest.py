"""Shared fixtures: a DGX Spark GB10, a GPU the spec table does not list."""

from __future__ import annotations

import importlib.util
import sys
from typing import TYPE_CHECKING, Any
from unittest import mock

import pytest

from hotkernel.device import driver
from hotkernel.runtime import interpreter, process

if TYPE_CHECKING:
    from pathlib import Path

GB10_UUID = "GPU-e744c973-81fc-8b8f-7baf-2c0c4d8fceb2"
GB10_ROW = f"NVIDIA GB10, 580.178.04, [N/A], [N/A], 12.1, 3003, {GB10_UUID}\n"
# driver.device_facts() on a DGX Spark, driver 580.178.04.
GB10_FACTS = {
    "uuid": GB10_UUID,
    "sms": 48,
    "clock_mhz": 2418.0,
    "memory_clock_mhz": 8533.0,
    "bus_width_bits": 256,
    "l2_bytes": 25165824,
    "shared_per_block_optin_bytes": 101376,
    "shared_per_sm_bytes": 102400,
    "registers_per_block": 65536,
    "registers_per_sm": 65536,
    "threads_per_sm": 1536,
    "integrated": True,
}


@pytest.fixture
def gb10(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> str:
    """Make this machine a GB10 with torch 2.15 and an empty calibration cache; return its UUID."""

    def run(cmd: list[str], **_: object) -> dict[str, Any]:
        return {"returncode": 0, "stdout": GB10_ROW if cmd[0] == "nvidia-smi" else "2.15.0+cu132\n"}

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(process, "run", run)
    monkeypatch.setattr(driver, "device_facts", lambda: [GB10_FACTS])
    monkeypatch.setattr(interpreter, "python_or_error", lambda: "workload-python")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    return GB10_UUID


@pytest.fixture
def worker(monkeypatch: pytest.MonkeyPatch) -> Any:  # noqa: ANN401 -- the worker module
    """Load the torch worker against a stand-in torch: its own rules need no torch or GPU."""
    monkeypatch.setitem(sys.modules, "torch", mock.MagicMock())
    monkeypatch.setitem(sys.modules, "torch.profiler", mock.MagicMock())
    spec = importlib.util.spec_from_file_location("_hk_worker", interpreter._TORCH_RUNNER)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
