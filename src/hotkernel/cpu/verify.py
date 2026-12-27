"""Interleaved whole-command CPU timing with an external clock and output oracle."""

from __future__ import annotations

import hashlib
import math
import os
import shutil
import statistics
from pathlib import Path
from tempfile import TemporaryFile
from typing import Any

from hotkernel.cpu.host import THREADS, cpu_env, cpu_info, prepare
from hotkernel.measurement.verdict import stats
from hotkernel.runtime import process

_MIN_PAIRS = 6
_MAX_PAIRS = 1000
_MARGIN = 1.01


def _interval(ratios: list[float]) -> tuple[float, float]:
    """Two-sided distribution-free 95% CI for the median from the binomial tails."""
    ordered = sorted(ratios)
    n = len(ordered)
    tails = 0
    # Reject the next narrower interval if its two tails exceed 5% in total.
    trim = 0
    for rank in range(n // 2):
        tails += math.comb(n, rank)
        if tails * 40 > 2**n:
            break
        trim = rank
    return ordered[trim], ordered[-trim - 1]


def _summary(samples: list[float]) -> dict[str, Any]:
    return {**stats(samples), "median_ms": round(statistics.median(samples), 5)}


def _comparison(baseline: list[float], candidate: list[float]) -> dict[str, Any]:
    ratios = [b / c for b, c in zip(baseline, candidate, strict=True)]
    low, high = _interval(ratios)
    verdict = "inconclusive"
    if low > _MARGIN:
        verdict = "faster"
    elif high < 1 / _MARGIN:
        verdict = "slower"
    return {
        "baseline": _summary(baseline),
        "candidate": _summary(candidate),
        "verdict": verdict,
        "speedup": round(statistics.median(ratios), 5),
        "speedup_ci95": [round(low, 5), round(high, 5)],
        "margin": _MARGIN,
    }


def _binary(command: list[str]) -> dict[str, str]:
    exe = command[3]  # taskset -c CPU executable ...
    path = shutil.which(exe)
    if path is None:
        msg = f"executable not found: {exe}"
        raise FileNotFoundError(msg)
    with Path(path).open("rb") as stream:
        return {
            "path": str(Path(path).resolve()),
            "sha256": hashlib.file_digest(stream, "sha256").hexdigest(),
        }


def _sample(cmd: list[str], timeout: int) -> tuple[float, dict[str, Any]]:
    with TemporaryFile() as out:
        result = process.run(cmd, timeout=timeout, env=cpu_env(), stdout_file=out)
        if "error" in result:
            raise RuntimeError(result["error"])
        if result["returncode"] != 0:
            msg = f"exit {result['returncode']}: {result['stderr'][-500:]}"
            raise RuntimeError(msg)
        size = out.seek(0, os.SEEK_END)
        out.seek(0)
        digest = hashlib.file_digest(out, "sha256").hexdigest()
    return result["wall_ns"] / 1e6, {"bytes": size, "sha256": digest}


def _measure(commands: dict[str, list[str]], n: int, warmup: int, timeout: int) -> dict[str, Any]:
    times: dict[str, list[float]] = {"baseline": [], "candidate": []}
    reference = None
    for pair in range(warmup + n):
        order = ("baseline", "candidate") if pair % 2 == 0 else ("candidate", "baseline")
        for side in order:
            try:
                ms, output = _sample(commands[side], timeout)
            except (OSError, RuntimeError) as exc:
                return {"error": f"{side}, pair {pair + 1}: {exc}"}
            if reference is None:
                if not output["bytes"]:
                    return {"error": "empty baseline stdout: emit deterministic result bytes"}
                reference = output
            elif reference != output:
                return {
                    "verdict": "invalid" if side == "baseline" else "incorrect",
                    "reason": f"{side} stdout differs from the first baseline in pair {pair + 1}",
                    "speedup": None,
                    "expected": reference,
                    "observed": output,
                }
            if pair >= warmup:
                times[side].append(ms)
    return {"output": reference, **_comparison(times["baseline"], times["candidate"])}


def verify_cpu(  # noqa: PLR0913 -- the two commands and their MCP controls
    baseline: str,
    candidate: str,
    *,
    core: int | None = None,
    n: int = 16,
    warmup: int = 2,
    timeout: int = 60,
) -> dict[str, Any]:
    """Compare two deterministic Linux commands pinned to the same logical CPU.

    Pass quoted command lines without a shell. Emit the full result on stdout (binary OK),
    diagnostics on stderr. Every run must match the first baseline, including warmups.
    Time includes taskset, startup, computation and output, excluding output validation.
    Report the median of paired baseline/candidate ratios. The 95% interval must clear
    a 1% margin for a win or loss. Repeat the comparison before keeping a change.
    """
    if not _MIN_PAIRS <= n <= _MAX_PAIRS or warmup < 0 or timeout < 1:
        return {"error": "require 6..1000 pairs, warmup >= 0 and timeout >= 1 second"}
    try:
        first, chosen = prepare(baseline, core)
        second, _ = prepare(candidate, chosen)
        commands = {"baseline": first, "candidate": second}
        binaries = {key: _binary(cmd) for key, cmd in commands.items()}
        result = _measure(commands, n, warmup, timeout)
        if any(_binary(cmd) != binaries[key] for key, cmd in commands.items()):
            return {"error": "an executable changed during measurement"}
    except (OSError, ValueError) as exc:
        return {"error": str(exc)}
    return {
        **result,
        "cpu": cpu_info(chosen),
        "cmds": commands,
        "cwd": str(Path.cwd()),
        "executables": binaries,
        "thread_env": THREADS,
        "timing": "whole command, wall clock, alternating AB/BA starting with warmups",
        "warmup": warmup,
        "pairs_requested": n,
    }
