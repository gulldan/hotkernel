"""Measure a serialized TensorRT engine with trtexec, or re-read its saved exports."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from hotkernel.measurement import verdict
from hotkernel.runtime import process, toolchain
from hotkernel.tensorrt import exports


def profile_tensorrt(  # noqa: C901, PLR0911, PLR0913 -- one tool flow; returns are its errors
    engine: str = "",
    shapes: str = "",
    load_inputs: str = "",
    *,
    n: int = 40,
    top: int = 10,
    times_file: str = "",
    layers_file: str = "",
    out_dir: str = "results/profiles",
    timeout: int = process.DEFAULT_TIMEOUT,
) -> dict[str, Any]:
    """Measure a serialized engine with trtexec, or re-read a pair of saved exports.

    shapes and load_inputs use trtexec's name:value syntax. Layer timings are from a
    separate profiler pass. To re-rank a saved profile, pass times_file and layers_file.
    """
    if top < 1:
        return {"error": "top must be positive"}
    capture = {}
    try:
        if engine:
            if times_file or layers_file or n < verdict.MIN_RUNS or timeout <= 0:
                return {
                    "error": f"Use an engine with n >= {verdict.MIN_RUNS} and a positive timeout, "
                    "or two exports"
                }
            plan = Path(engine).expanduser().resolve()
            if not plan.is_file():
                return {"error": f"engine file not found: {plan}"}
            exe = toolchain.find_tool("trtexec")
            if exe is None:
                return {
                    "error": "Install TensorRT's trtexec or set HOTKERNEL_TOOL_DIRS to its bin "
                    "directory"
                }
            root = Path(out_dir).expanduser().resolve()
            root.mkdir(parents=True, exist_ok=True)
            directory = Path(tempfile.mkdtemp(prefix="trtexec-", dir=root))
            times, layers = directory / "times.json", directory / "layers.json"
            cmd = [
                exe,
                f"--loadEngine={plan}",
                f"--iterations={n}",
                "--duration=0",
                "--warmUp=250",
                "--separateProfileRun",
                f"--exportTimes={times}",
                f"--exportProfile={layers}",
            ]
            if shapes:
                cmd.append(f"--shapes={shapes}")
            if load_inputs:
                cmd.append(f"--loadInputs={load_inputs}")
            run = process.run_gpu(cmd, timeout=timeout)
            if run.get("returncode") != 0:
                return {"error": "trtexec failed", "detail": run}
            capture = {"engine": str(plan), "cmd": cmd, "profile_wall_s": run["wall_s"]}
        else:
            if not times_file or not layers_file or shapes or load_inputs:
                return {"error": "Supply an engine, or both times_file and layers_file"}
            times = Path(times_file).expanduser()
            layers = Path(layers_file).expanduser()
        return {**capture, **exports.summarize(times, layers, top)}
    except (OSError, ValueError) as error:
        return {**capture, "error": str(error)}
