"""Check that stage timing preserves every PCM16 implementation's binary output."""

# ruff: noqa: S603 -- compile and run the bundled example without a shell
import json
import math
import shutil
import subprocess
from pathlib import Path

import pytest

from hotkernel.cpu.host import cpu_env, cpu_info

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "cpu"


def test_energy_stages(tmp_path: Path) -> None:
    compiler = shutil.which("gcc")
    host = cpu_info()
    if compiler is None or host.get("architecture") != "x86_64" or "avx2" not in host["flags"]:
        pytest.skip("requires Linux x86-64 with AVX2 and GCC")
    binary = tmp_path / "energy"
    subprocess.run(
        [
            compiler,
            "-std=c11",
            "-O3",
            "-march=native",
            "-DENERGY_ASM",
            EXAMPLE / "energy.c",
            EXAMPLE / "energy_asm.S",
            "-o",
            binary,
        ],
        check=True,
    )
    env = cpu_env()
    reference = subprocess.run([binary, "portable", "32"], env=env, check=True, capture_output=True)
    assert not reference.stderr
    assert len(reference.stdout) == 32 * 8000
    for filename in ("energy.json", "energy_asm.json"):
        plan = json.loads((EXAMPLE / filename).read_text())
        assert plan["stages"] is True
        for mode in plan["parameters"]["mode"]:
            command = [binary, mode, "32"]
            regular = subprocess.run(
                command, env={**env, "HK_STAGES": "0"}, check=True, capture_output=True
            )
            assert not regular.stderr
            assert regular.stdout == reference.stdout
            sample = subprocess.run(
                command, env={**env, "HK_STAGES": "1"}, check=True, capture_output=True
            )
            assert sample.stdout == regular.stdout
            assert len(sample.stderr.splitlines()) == 1
            times = json.loads(sample.stderr)
            assert times.keys() == plan["stage_labels"].keys() == plan["tips"].keys()
            assert all(math.isfinite(ms) and ms >= 0 for ms in times.values())
            assert times["compute_ms"] > 0
