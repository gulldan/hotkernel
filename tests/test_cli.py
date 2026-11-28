import re

import pytest

from hotkernel import server

GB10_ROW = "NVIDIA GB10, 580.178.04, [N/A], [N/A], 12.1, 3003\n"


def test_gpu_info_reads_gb10_unknown_fields(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(server, "_run", lambda cmd, **kw: {"returncode": 0, "stdout": GB10_ROW})
    gpu = server.gpu_info()["gpus"][0]
    assert gpu["memory_mib"] is None and gpu["power_limit_w"] is None
    assert (gpu["name"], gpu["driver"], gpu["compute_cap"], gpu["max_sm_clock_mhz"]) == (
        "NVIDIA GB10", "580.178.04", "12.1", 3003.0)
    estimate = server.roofline()
    assert estimate["sm"] == "sm_121"
    assert estimate["missing_peaks"] == ["peak_tflops", "mem_gbs"]


def test_help_lists_every_command(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["hotkernel", "--help"])
    with pytest.raises(SystemExit) as exit_:
        server.main()
    assert exit_.value.code == 0
    out = capsys.readouterr().out
    for name in ("hub", "analyze", "tensorrt", "transfers", "new"):
        assert re.search(rf"^\s+{name}\s", out, re.MULTILINE), name
