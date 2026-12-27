"""Benchmark the pinned Hub kernels for an operation against a target's own baseline."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from hotkernel.hub import adapters
from hotkernel.measurement import timing, verdict
from hotkernel.profiling import torch_profiler
from hotkernel.runtime import interpreter, process
from hotkernel.runtime.offline import is_offline


def _hub_python(cwd: str | None, timeout: int) -> str | dict[str, Any]:
    py = interpreter.python_or_error()
    if isinstance(py, dict):
        return py
    check_import = (
        "from importlib.util import find_spec\nraise SystemExit(find_spec('kernels') is None)"
    )
    probe = process.run([py, "-c", check_import], cwd=cwd, timeout=timeout)
    if "error" in probe:
        return probe
    if probe["returncode"]:
        return {"error": f"Install kernels>=0.19.3 in {py}, the HOTKERNEL_PYTHON interpreter."}
    return py


def compare_hub(  # noqa: PLR0913 -- MCP tool arguments; each return is an error
    baseline: str,
    *,
    operation: str | None = None,
    n: int = 5,
    warmup: int = 1,
    args: list[str] | None = None,
    cwd: str | None = None,
    timeout: int = process.DEFAULT_TIMEOUT,
) -> dict[str, Any]:
    """Try the pinned Hub kernels for silu_and_mul or rmsnorm using the baseline's contract.

    The operation defaults to the baseline filename without _baseline.py. Install kernels
    in HOTKERNEL_PYTHON. Returns correctness and paired timings for each candidate plus
    warmed trace comparisons and a next diagnostic check. An unknown operation reports
    the supported operations.
    """
    if is_offline():
        return {"error": "Offline mode disables Hub downloads. Use verify with local scripts."}
    base = Path(cwd or Path.cwd())
    target = (base / baseline).resolve()
    operation = operation or target.stem.removesuffix("_baseline")
    if operation not in adapters.HUB_KERNELS:
        return {
            "error": f"No Hub adapter for {operation!r}",
            "supported_operations": sorted(adapters.HUB_KERNELS),
        }
    if not target.is_file():
        return {"error": f"Baseline file not found: {target}"}
    if n < verdict.MIN_RUNS or warmup < 0:
        return {"error": f"Use n >= {verdict.MIN_RUNS} and warmup >= 0"}

    py = _hub_python(cwd, timeout)
    if isinstance(py, dict):
        return py

    attempts: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="hotkernel-hub-") as directory:
        scripts: dict[str, str] = {}
        for name, spec in adapters.HUB_KERNELS[operation].items():
            script = Path(directory) / f"{name}.py"
            script.write_text(adapters.candidate_script(target, operation, name), encoding="utf-8")
            scripts[name] = str(script)
            verification = timing.verify(
                str(script), str(target), n=n, warmup=warmup, args=args, cwd=cwd, timeout=timeout
            )
            attempts.append({"name": name, **spec.provenance(), "verification": verification})

        baseline_trace = torch_profiler.torch_trace(
            str(target), args=args, cwd=cwd, timeout=timeout, warm=True
        )
        for attempt in attempts:
            if attempt["verification"].get("verdict") in ("faster", "slower", "inconclusive"):
                trace = torch_profiler.torch_trace(
                    scripts[attempt["name"]], args=args, cwd=cwd, timeout=timeout, warm=True
                )
                attempt["trace"] = trace
                attempt["diagnosis"] = adapters.compare_traces(baseline_trace, trace)

    winner = min(
        (a for a in attempts if a["verification"].get("verdict") == "faster"),
        key=lambda a: a["verification"]["candidate"]["mean_ms"],
        default=None,
    )
    return {
        "status": "compared"
        if any("verdict" in a["verification"] for a in attempts)
        else "unavailable",
        "operation": operation,
        "baseline": str(target),
        "baseline_trace": baseline_trace,
        "candidates": attempts,
        "recommended": winner["name"] if winner is not None else None,
    }
