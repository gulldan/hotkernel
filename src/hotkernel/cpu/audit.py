"""Full-corpus output audit and optional stage diagnostics for CPU search."""

from __future__ import annotations

import math
import statistics
from tempfile import TemporaryFile
from typing import Any

from hotkernel.cpu.host import cpu_env, prepare
from hotkernel.cpu.verify import _binary, _sample, _summary
from hotkernel.runtime import process
from hotkernel.runtime.parsing import last_json_line


def audit_cpu(baseline: str, candidate: str, *, core: int, timeout: int) -> dict[str, Any]:
    """Check the entire workload in AB/BA order. Two pairs give a descriptive ratio only."""
    invalid = {"verdict": "invalid", "speedup": None}
    if timeout < 1:
        return {**invalid, "reason": "timeout must be positive"}
    context: dict[str, Any] = {}
    try:
        a, cpu = prepare(baseline, core)
        b, _ = prepare(candidate, cpu)
        commands = {"baseline": a, "candidate": b}
        binaries = {key: _binary(cmd) for key, cmd in commands.items()}
        context = {"cmds": commands, "executables": binaries}
        result = _passes(commands, timeout)
        if any(_binary(cmd) != binaries[key] for key, cmd in commands.items()):
            return {**context, **invalid, "reason": "an executable changed during audit"}
    except (RuntimeError, ValueError, OSError) as exc:
        return {**context, **invalid, "reason": str(exc)}
    return {**context, **result}


def _passes(commands: dict[str, list[str]], timeout: int) -> dict[str, Any]:
    times: dict[str, list[float]] = {"baseline": [], "candidate": []}
    reference = None
    for side in ("baseline", "candidate", "candidate", "baseline"):
        ms, output = _sample(commands[side], timeout)
        if not math.isfinite(ms) or ms <= 0:
            msg = f"invalid {side} time"
            raise ValueError(msg)
        if reference is None:
            if not output["bytes"]:
                msg = "empty baseline stdout"
                raise ValueError(msg)
            reference = output
        elif reference != output:
            return {
                "verdict": "incorrect" if side == "candidate" else "invalid",
                "reason": f"{side} stdout differs from the first baseline",
                "speedup": None,
                "expected": reference,
                "observed": output,
            }
        times[side].append(ms)
    ratios = [x / y for x, y in zip(times["baseline"], times["candidate"], strict=True)]
    return {
        "baseline": _summary(times["baseline"]),
        "candidate": _summary(times["candidate"]),
        "output": reference,
        "verdict": "matched",
        "speedup": round(statistics.median(ratios), 5),
    }


def collect_stages(command: str, *, core: int, timeout: int) -> dict[str, Any]:
    """Read stage metrics from a separate HK_STAGES=1 run that writes JSON on stderr."""
    if timeout < 1:
        return {"error": "timeout must be positive"}
    try:
        argv, _ = prepare(command, core)
        with TemporaryFile() as output:
            result = process.run(
                argv,
                timeout=timeout,
                env={**cpu_env(), "HK_STAGES": "1"},
                stdout_file=output,
            )
        if "error" in result:
            return {"error": result["error"]}
        if result["returncode"] != 0:
            return {"error": f"exit {result['returncode']}: {result['stderr'][-500:]}"}
        return _metrics(result["stderr"])
    except (OSError, ValueError, OverflowError) as exc:
        return {"error": str(exc)}


def _metrics(stderr: str) -> dict[str, Any]:
    data = last_json_line(stderr)
    if data is None or not any(key.endswith("_ms") for key in data):
        return {"error": "expected a JSON object with *_ms stage timings on stderr"}
    metrics: dict[str, Any] = {}
    for key, value in data.items():
        stage = key.endswith("_ms")
        if not isinstance(value, int | float) or isinstance(value, bool):
            if stage:
                return {"error": f"non-numeric stage time: {key}"}
            continue
        if not math.isfinite(value) or (stage and value < 0):
            return {"error": f"invalid metric: {key}"}
        metrics[key] = value
    return metrics
