"""Find NVIDIA's command-line tools: Nsight Systems and Compute, cuobjdump, nvdisasm, trtexec."""

from __future__ import annotations

import functools
import glob
import os
import shutil
import sys
from pathlib import Path
from typing import Any

from hotkernel.runtime import interpreter, process


def _python() -> str:
    """Return a best-guess interpreter path, for finding Triton's bundled cuobjdump.

    Tools that run a target use interpreter.python_or_error() and fail loudly.
    """
    py = interpreter.python_or_error()
    return py if isinstance(py, str) else sys.executable


@functools.lru_cache(maxsize=4)
def _triton_bin_dir(py: str) -> Path | None:
    """Return the Triton wheel's bundled ptxas/cuobjdump/nvdisasm directory, or None.

    With it a machine with torch+Triton can read SASS without a CUDA toolkit. The package is
    located where that interpreter imports it from (venv, --user, dist-packages or .pth link).
    """
    r = process.run([py, "-c", "import triton; print(triton.__file__)"], timeout=120)
    if "error" in r or r["returncode"] != 0 or not r["stdout"].strip():
        return None
    d = Path(r["stdout"].strip().splitlines()[-1]).parent / "backends" / "nvidia" / "bin"
    return d if d.is_dir() else None


_TOOL_GLOBS: dict[str, list[str]] = {
    # apt installs under /opt/nvidia; `dpkg-deb -x` into ~/opt/nvidia keeps the same layout
    # one level down.
    "nsys": [
        "/opt/nvidia/nsight-systems/*/bin",
        "/opt/nvidia/nsight-systems-cli/*/bin",
        "~/opt/nvidia/opt/nvidia/nsight-systems/*/bin",
        "~/opt/nvidia/opt/nvidia/nsight-systems-cli/*/bin",
        "/usr/local/cuda/bin",
        "/usr/local/cuda-*/bin",
    ],
    "ncu": [
        "/opt/nvidia/nsight-compute/*",
        "~/opt/nvidia/opt/nvidia/nsight-compute/*",
        "/usr/local/cuda/bin",
        "/usr/local/cuda-*/bin",
    ],
    "cuobjdump": ["/usr/local/cuda/bin", "/usr/local/cuda-*/bin"],
}


_TOOL_GLOBS["nvdisasm"] = _TOOL_GLOBS["cuobjdump"]


_TOOL_GLOBS["trtexec"] = ["/opt/tensorrt/bin", "/usr/src/tensorrt/bin"]


def find_tool(name: str) -> str | None:
    """Find an NVIDIA tool; the newest version wins when several exist.

    PATH first, then HOTKERNEL_TOOL_DIRS, then the Triton wheel (for cuobjdump/nvdisasm),
    then the usual Nsight/CUDA install locations.
    """
    path = shutil.which(name)
    if path is not None:
        return path
    dirs: list[Path] = [
        Path(d) for d in os.environ.get("HOTKERNEL_TOOL_DIRS", "").split(os.pathsep) if d
    ]
    if name in ("cuobjdump", "nvdisasm", "ptxas"):
        tb = _triton_bin_dir(_python())
        if tb:
            dirs.append(tb)
    for pattern in _TOOL_GLOBS.get(name, []):
        # Path.glob takes only relative patterns; these are absolute.
        found = glob.glob(str(Path(pattern).expanduser()))  # noqa: PTH207
        dirs += [Path(p) for p in sorted(found, reverse=True)]
    for d in dirs:
        p = d / name
        if p.is_file():
            return str(p)
    return None


def which_or_error(name: str) -> str | dict[str, Any]:
    """Return find_tool(name), or an error saying how to install the tool."""
    path = find_tool(name)
    if path is not None:
        return path
    hint = {
        "nsys": "Nsight Systems: `apt install nsight-systems-<ver>` from NVIDIA's "
        "CUDA apt repo (or `dpkg-deb -x` the .deb under ~/opt/nvidia).",
        "ncu": "Nsight Compute: `apt install nsight-compute-<ver>` from NVIDIA's "
        "CUDA apt repo (or `dpkg-deb -x` the .deb under ~/opt/nvidia).",
    }.get(
        name,
        "It ships with the CUDA toolkit; Triton wheels also bundle cuobjdump/nvdisasm "
        "(set HOTKERNEL_PYTHON to the interpreter that has Triton).",
    )
    return {
        "error": f"{name} not found on PATH, HOTKERNEL_TOOL_DIRS, or the usual install dirs. "
        f"{hint} Or set HOTKERNEL_TOOL_DIRS to the directory that holds {name}.",
        "fallback": "torch_trace works without Nsight" if name in ("nsys", "ncu") else None,
    }
