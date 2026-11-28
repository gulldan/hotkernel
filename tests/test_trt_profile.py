import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from hotkernel import server
from hotkernel.runtime import process, toolchain


def test_cli_import_defers_mcp_but_public_server_still_loads() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from hotkernel import cli, server
assert "mcp" not in sys.modules
from hotkernel.server import mcp
assert "mcp" in sys.modules and mcp is server.mcp
""",
        ],
        check=True,
    )


def test_capture_then_reopen_on_cpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plan = tmp_path / "model.plan"
    plan.touch()
    monkeypatch.setattr(toolchain, "find_tool", lambda _name: "/opt/tensorrt/bin/trtexec")

    def capture(cmd: list[str], **_kwargs: object) -> dict[str, Any]:
        options = dict(arg[2:].split("=", 1) for arg in cmd[1:] if "=" in arg)
        assert options["loadEngine"] == str(plan)
        assert options["shapes"] == "data:1x8"
        assert options["loadInputs"] == "data:sample.bin"
        assert "--separateProfileRun" in cmd
        Path(options["exportTimes"]).write_text(
            json.dumps(
                [
                    {"computeMs": 1, "latencyMs": 4},
                    {"computeMs": 3, "latencyMs": 8},
                ]
            )
        )
        Path(options["exportProfile"]).write_text(
            json.dumps(
                [
                    {"count": 8},
                    {"name": "cast", "averageMs": 0.1},
                    {"name": "conv", "averageMs": 0.9},
                ]
            )
        )
        return {"returncode": 0, "wall_s": 1}

    monkeypatch.setattr(process, "run", capture)
    report = server.profile_tensorrt(
        str(plan), "data:1x8", "data:sample.bin", out_dir=str(tmp_path)
    )
    assert report["timings"]["gpu_compute"] == {"mean_ms": 2, "p50_ms": 2, "p95_ms": 2.9}
    assert report["timings"]["inference_latency"]["p50_ms"] == 6
    assert report["samples"] == 2
    assert report["layer_iterations"] == 8
    monkeypatch.setattr(toolchain, "find_tool", lambda _: None)
    replay = server.profile_tensorrt(
        times_file=report["times_file"], layers_file=report["layers_file"], top=1
    )
    assert replay["layer_count"] == 2
    assert replay["top_layers"] == [{"name": "conv", "mean_ms": 0.9, "share_pct": 90}]


def test_bad_exports_report_an_error(tmp_path: Path) -> None:
    times, layers = tmp_path / "times", tmp_path / "layers"
    times.write_text('[{"computeMs": 0}]')
    layers.write_text('[{"count": 0}]')
    assert (
        "no measured layer"
        in server.profile_tensorrt(times_file=str(times), layers_file=str(layers))["error"]
    )
    times.write_text('[{"computeMs": -1}]')
    assert (
        "computeMs"
        in server.profile_tensorrt(times_file=str(times), layers_file=str(layers))["error"]
    )
