import re
from pathlib import Path
from typing import Any

import pytest

from hotkernel import server

GB10_UUID = "GPU-e744c973-81fc-8b8f-7baf-2c0c4d8fceb2"
GB10_ROW = f"NVIDIA GB10, 580.178.04, [N/A], [N/A], 12.1, 3003, {GB10_UUID}\n"
# gpus.device_facts() on a DGX Spark, driver 580.178.04.
GB10_FACTS = {
    "uuid": GB10_UUID,
    "sms": 48,
    "clock_mhz": 2418.0,
    "memory_clock_mhz": 8533.0,
    "bus_width_bits": 256,
    "l2_bytes": 25165824,
    "integrated": True,
}
RMSNORM: dict[str, Any] = {"flops": 134217728, "bytes": 134217728}


@pytest.fixture
def gb10(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def run(cmd: list[str], **_: object) -> dict[str, Any]:
        return {"returncode": 0, "stdout": GB10_ROW if cmd[0] == "nvidia-smi" else "2.15.0+cu132\n"}

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(server, "_run", run)
    monkeypatch.setattr(server.gpus, "device_facts", lambda: [GB10_FACTS])
    monkeypatch.setattr(server, "_python_or_error", lambda: "workload-python")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))


@pytest.mark.usefixtures("gb10")
def test_gpu_info_reads_gb10_unknown_fields() -> None:
    gpu = server.gpu_info()["gpus"][0]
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


@pytest.mark.usefixtures("gb10")
def test_roofline_on_gb10_without_calibration_invents_nothing() -> None:
    r = server.roofline(**RMSNORM)
    assert (r["gpu"], r["sm"]) == ("NVIDIA GB10", "sm_121")
    assert (r["peak_tflops"], r["mem_gbs"]) == (None, None)
    assert r["missing_peaks"] == ["peak_tflops", "mem_gbs"]
    assert "bound" not in r
    assert "attainable_ms" not in r
    assert "Run calibrate()" in r["note"]
    fp32 = server.roofline(**RMSNORM, dtype="fp32")
    assert fp32["compute_floor_ms"] == pytest.approx(0.00452, abs=1e-5)
    assert "attainable_ms" not in fp32
    assert fp32["sources"] == {"peak_tflops": "derived", "mem_gbs": None}


@pytest.mark.usefixtures("gb10")
def test_calibrate_caches_and_feeds_roofline(monkeypatch: pytest.MonkeyPatch) -> None:
    runs = []

    def worker(mode: str, script: str, *_: object, **__: object) -> dict[str, Any]:
        runs.append((mode, Path(script).name))
        return {"uuid": GB10_UUID, "mem_gbs": 240.0, "bf16_tflops": 90.0, "fp32_tflops": 28.0}

    monkeypatch.setattr(server, "_run_torch_worker", worker)
    first = server.calibrate()
    assert (first["cached"], runs) == (False, [("calibrate", "contract.py")])
    path = Path(first["calibration_file"])
    assert path.is_file()
    assert path.name == f"calibration_{GB10_UUID}_580.178.04_torch2.15.0+cu132_NoneW.json"
    assert (server.calibrate()["cached"], len(runs)) == (True, 1)
    assert (server.calibrate(force=True)["cached"], len(runs)) == (False, 2)

    r = server.roofline(**RMSNORM)
    assert (r["peak_tflops"], r["peak_tflops_measured"]) == (None, 90.0)
    assert r["bound_measured"] == "memory"
    assert r["attainable_ms_measured"] == pytest.approx(134217728 / 240e9 * 1e3, abs=1e-5)
    assert "fill the gap from calibrate()" in r["note"]
    assert r["sources"] == {
        "peak_tflops": None,
        "mem_gbs": None,
        "peak_tflops_measured": "measured",
        "mem_gbs_measured": "measured",
    }
    manual = server.roofline(**RMSNORM, measured_mem_gbs=200)
    assert (manual["mem_gbs_measured"], manual["sources"]["mem_gbs_measured"]) == (200, "manual")


@pytest.mark.usefixtures("gb10")
def test_analyze_model_resolves_gb10_peaks(monkeypatch: pytest.MonkeyPatch) -> None:
    def worker(mode: str, *_: object, **__: object) -> dict[str, Any]:
        if mode == "calibrate":
            return {"uuid": GB10_UUID, "mem_gbs": 220.0, "bf16_tflops": 100.0}
        trace = {
            "kernels": [],
            "tensor_copy_calls": 0,
            "aten_ops": [],
            "estimated_flops_per_call": 2_000_000_000,
        }
        return {
            "device": {"name": "NVIDIA GB10", "sm": "sm_121", "uuid": GB10_UUID},
            "samples_ms": [2, 3, 4],
            "roofline_assumptions": {"dtype": "bf16", **RMSNORM},
            "profile": trace,
        }

    monkeypatch.setattr(server, "_run_torch_worker", worker)
    before = server.analyze_model("model.py", n=3)["roofline"]
    assert "error" not in before
    assert "Run calibrate()" in before["note"]
    assert "compute_floor_for_profiled_ops_ms" not in before
    assert (before["device_peaks"], before["sm"]) == (None, "sm_121")
    assert before["missing_peaks"] == ["peak_tflops", "mem_gbs"]

    server.calibrate()
    after = server.analyze_model("model.py", n=3)["roofline"]
    assert after["sources"]["peak_tflops_measured"] == "measured"
    assert Path(after["calibration_file"]).is_file()
    assert after["compute_floor_for_profiled_ops_ms_measured"] == pytest.approx(0.02)
    assert after["declared_workload"]["attainable_ms_measured"] == pytest.approx(
        134217728 / 220e9 * 1e3, abs=1e-5
    )


def test_help_lists_every_command(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("sys.argv", ["hotkernel", "--help"])
    with pytest.raises(SystemExit) as exit_:
        server.main()
    assert exit_.value.code == 0
    out = capsys.readouterr().out
    for name in ("hub", "analyze", "tensorrt", "transfers", "calibrate", "new"):
        assert re.search(rf"^\s+{name}\s", out, re.MULTILINE), name
