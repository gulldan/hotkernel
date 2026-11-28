"""Trace a script under torch.profiler in the user's interpreter."""

from __future__ import annotations

from typing import Any

from hotkernel.profiling import reports
from hotkernel.runtime import interpreter, process


def shorten_profile_names(trace: dict[str, Any]) -> None:
    """Give each traced kernel its short_name and cut its full name to 160 characters."""
    for entry in trace.get("kernels", []):
        entry["short_name"] = reports.short_kernel_name(entry["name"])
        entry["name"] = entry["name"][:160]


def torch_trace(  # noqa: PLR0913 -- each parameter is an MCP tool argument
    script: str,
    *,
    top: int = 15,
    args: list[str] | None = None,
    cwd: str | None = None,
    timeout: int = process.DEFAULT_TIMEOUT,
    warm: bool = False,
) -> dict[str, Any]:
    """Report CUDA kernels and PyTorch ops by device time in the user's interpreter.

    With warm=True, profile eight calls after setup and warmup. The script exports
    prepare_profile() returning a no-arg callable, or TARGET and baseline_fn, profile_fn,
    or a function named after the file. The default profiles the full script.
    """
    out = interpreter.run_torch_worker(
        "warm" if warm else "full", script, top, args=args, cwd=cwd, timeout=timeout
    )
    if "error" in out:
        return out
    shorten_profile_names(out)
    out["note"] = (
        "Warm trace of repeated calls on the prepared inputs. Use verify() for timing."
        if warm
        else "Whole-script trace includes setup, reference, correctness checks and warmup. "
        "Use verify() for timing."
    )
    return out
