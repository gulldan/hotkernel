"""Run a Python script as __main__ for profile(): python script_runner.py script.py [args...].

platform.architecture() shells out to `file`, and under Nsight Systems' injection that `file`
can hang for good, leaving nsys waiting on it (seen on Linux with nsys 2026.5.2 and a torch
2.11 + Triton 3.6 target). The interpreter's own pointer size answers it without a subprocess.
"""

import platform
import runpy
import struct
import sys
from pathlib import Path


def _architecture(*_args: object, **_kwargs: object) -> tuple[str, str]:
    return f"{8 * struct.calcsize('P')}bit", "ELF"


if __name__ == "__main__":
    vars(platform)["architecture"] = _architecture  # ty rejects replacing a def by assignment
    script = sys.argv[1]
    sys.argv = sys.argv[1:]
    sys.path[0] = str(Path(script).resolve().parent)
    runpy.run_path(script, run_name="__main__")
