"""Native Nsight exports and opt-in capture of warmed workloads."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from hotkernel.profiling import nsight
from hotkernel.profiling.capture import exported_profile
from hotkernel.runtime import process, toolchain


@pytest.mark.parametrize("suffix", [".nsys-rep", ".ncu-rep", ".ncu-repz"])
def test_native_export_uses_only_local_import_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, suffix: str
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", "")
    monkeypatch.setenv("HOTKERNEL_TOOL_DIRS", str(tmp_path))
    source = Path(f"-saved capture{suffix}")
    source.write_bytes(b"original")
    tool = "nsys" if suffix == ".nsys-rep" else "ncu"
    (tmp_path / tool).touch()
    commands = []

    def run(cmd: list[str], **_: object) -> dict[str, int]:
        commands.append(cmd)
        out = cmd[-2] if tool == "nsys" else cmd[-1]
        Path(out).write_bytes(b"export")
        return {"returncode": 0}

    monkeypatch.setattr(process, "run", run)
    with exported_profile(source) as out:
        assert out.read_bytes() == b"export"
        assert out.suffix == (".sqlite" if tool == "nsys" else ".csv")
        (cmd,) = commands
        assert cmd[0] == str(tmp_path / tool)
        original = str(source.absolute())
        if tool == "nsys":
            assert cmd[1:] == ["export", "--type", "sqlite", "--output", str(out), original]
        else:
            assert cmd[1:] == [
                "--import",
                original,
                "--csv",
                "--page",
                "raw",
                "--print-units",
                "base",
                "--log-file",
                str(out),
            ]
    assert not out.parent.exists()
    assert source.read_bytes() == b"original"


def test_invalid_capture_and_missing_tool(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(toolchain, "find_tool", lambda _: None)
    path = tmp_path / "model.nsys-rep"
    with pytest.raises(ValueError, match="Cannot find"), exported_profile(path):
        pytest.fail("missing file")
    path.touch()
    with pytest.raises(ValueError, match=r"nsys.*HOTKERNEL_TOOL_DIRS"), exported_profile(path):
        pytest.fail("missing CLI")
    with pytest.raises(ValueError, match="Nsight"), exported_profile(path.with_suffix(".txt")):
        pytest.fail("wrong suffix")


@pytest.mark.parametrize(
    ("status", "message"), [(1, "unsupported capture version"), (0, "produced no data")]
)
def test_export_errors_remove_partial_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: int, message: str
) -> None:
    path = tmp_path / "model.ncu-rep"
    path.touch()
    outputs = []

    def run(cmd: list[str], **_: object) -> dict[str, int]:
        output = Path(cmd[-1])
        outputs.append(output)
        output.write_text(message if status else "")
        return {"returncode": status}

    monkeypatch.setattr(toolchain, "find_tool", lambda name: name)
    monkeypatch.setattr(process, "run", run)
    with pytest.raises(ValueError, match=message), exported_profile(path):
        pytest.fail("invalid export")
    assert not outputs[0].parent.exists()


@pytest.mark.parametrize("enabled", [False, True])
def test_nsys_capture_range_and_sqlite_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, enabled: bool
) -> None:
    calls = []

    def run(cmd: list[str], **_: object) -> dict[str, Any]:
        calls.append(cmd)
        if cmd[1] == "profile":
            return {"returncode": 0, "wall_s": 1}
        assert cmd[1] == "stats"
        if enabled:
            Path(cmd[cmd.index("--output") + 1] + ".sqlite").touch()
        csv = Path(__file__).parent / "fixtures/nsys_cuda_gpu_kern_sum.csv"
        return {"returncode": 0, "stdout": csv.read_text()}

    monkeypatch.setattr(toolchain, "find_tool", lambda name: name)
    monkeypatch.setattr(process, "run", run)
    result = nsight.profile(["target"], out_dir=str(tmp_path), capture_range=enabled)
    profile, _ = calls
    assert ("--capture-range=cudaProfilerApi" in profile) is enabled
    assert ("--capture-range-end=stop" in profile) is enabled
    assert ("cudaProfilerStart" in result["note"]) is enabled
    assert result["top"][0]["calls"] == 53
    if enabled:
        assert Path(result["sqlite_file"]).is_file()
    else:
        assert "sqlite_file" not in result


@pytest.mark.parametrize("enabled", [False, True])
def test_ncu_capture_range(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, enabled: bool
) -> None:
    monkeypatch.setattr(toolchain, "find_tool", lambda name: name)
    monkeypatch.setattr(nsight, "_ncu", lambda cmd, *_: {"command": cmd})
    result = nsight.profile(["target"], tool="ncu", out_dir=str(tmp_path), capture_range=enabled)
    cmd = result["command"]
    assert cmd[-1] == "target"
    if enabled:
        assert cmd[cmd.index("--profile-from-start") + 1] == "off"
    else:
        assert "--profile-from-start" not in cmd
