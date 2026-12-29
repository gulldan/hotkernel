"""The hotkernel command and the MCP server module."""

from __future__ import annotations

import re
import subprocess
import sys

import pytest

from hotkernel import cli


def test_help_lists_every_command(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("sys.argv", ["hotkernel", "--help"])
    with pytest.raises(SystemExit) as exit_:
        cli.main()
    assert exit_.value.code == 0
    out = capsys.readouterr().out
    for name in (
        "explain",
        "cpu-info",
        "cpu-profile",
        "cpu-search",
        "cpu-report",
        "cpu-verify",
        "hub",
        "analyze",
        "optimize",
        "tensorrt",
        "transfers",
        "calibrate",
        "new",
    ):
        assert re.search(rf"^\s+{name}\s", out, re.MULTILINE), name


def test_adaptive_serving_cli() -> None:
    args = cli._parser().parse_args(
        [
            "optimize-serving",
            "/models/assistant",
            "requests.json",
            "--engines",
            "vllm",
            "--experiment",
            "adaptive",
            "--require-faster-ttft",
            "--replay",
            "invariant",
        ]
    )
    assert args.tool is cli.optimize_serving
    assert args.engines == ["vllm"]
    assert args.experiment == "adaptive"
    assert args.require_faster_ttft is True
    assert args.replay == "invariant"


def test_new_cli_parser() -> None:
    a = cli.new_parser().parse_args(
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
    d = cli.new_parser().parse_args(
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
