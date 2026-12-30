"""Build bundled CUDA sources with the toolkit of the running engine image."""

import ctypes
import shutil
import subprocess
import tempfile
from pathlib import Path

import torch

_TIMEOUT_S = 120


def build(name: str, *flags: str) -> ctypes.CDLL | None:
    """Return None when this environment cannot compile, so callers keep the stock kernel."""
    source = Path(__file__).with_name(f"{name}.cu")
    compiler = shutil.which("nvcc") or shutil.which("nvcc", path="/usr/local/cuda/bin")
    if compiler is None or not torch.version.cuda or not source.is_file():
        return None
    major, minor = torch.cuda.get_device_capability()
    library = Path(tempfile.mkdtemp(prefix="hotkernel-")) / f"{name}.so"
    command = [
        *(compiler, "-O3", "-std=c++17", f"-arch=sm_{major}{minor}", "--shared"),
        *("--compiler-options", "-fPIC", *flags, "-o", str(library), str(source)),
    ]
    try:
        subprocess.run(command, check=True, capture_output=True, timeout=_TIMEOUT_S)  # noqa: S603 -- fixed compiler and bundled source
        return ctypes.CDLL(str(library))
    except (OSError, subprocess.SubprocessError):
        return None
