"""Find user-space CPU hotspots with Linux perf, separately from timing."""

from __future__ import annotations

import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import IO, Any

from hotkernel.cpu.host import cpu_env, prepare
from hotkernel.diagnosis import diagnosis_lines
from hotkernel.runtime import process

_EVENTS = ("cycles", "instructions", "branches", "branch-misses")
_FULL_SHARE = 100
_PERF_UNAVAILABLE = (
    "not found: perf",
    "permission denied",
    "perf_event_paranoid",
    "no permission",
    "operation not permitted",
    "not supported",
)


def _counters(text: str) -> dict[str, int | None]:
    """Read perf stat -x ';'. Unavailable counters stay null, not zero."""
    counts: dict[str, int | None] = {event: None for event in _EVENTS}  # noqa: C420 -- ty needs the value type
    for line in text.splitlines():
        match line.split(";"):
            case [value, _, event, *_] if value.strip().isdecimal():
                key = event.strip().removesuffix(":u")
                if key in counts:
                    counts[key] = int(value)
            case _:
                continue
    return counts


def _hotspots(text: str, top: int) -> dict[str, Any]:
    """Read perf report -n with DSO and symbol columns, before optional IPC columns."""
    rows = []
    samples = 0
    for line in text.splitlines():
        match line.split("|"):
            case [share, count, dso, symbol, *_] if count.strip().isdecimal():
                try:
                    pct = float(share.strip().removesuffix("%"))
                except ValueError:
                    continue
                n = int(count)
                if not 0 <= pct <= _FULL_SHARE or not n:
                    continue
                samples += n
                if len(rows) < top:
                    rows.append(
                        {
                            "cycles_pct": pct,
                            "samples": n,
                            "dso": dso.strip(),
                            "symbol": symbol.strip().removeprefix("[.] "),
                        }
                    )
            case _:
                continue
    if not samples:
        msg = "perf report returned no usable samples. Try a longer workload."
        raise ValueError(msg)
    return {"samples": samples, "hotspots": rows}


def _perf(args: list[str], timeout: int, output: IO[bytes] | int = subprocess.DEVNULL) -> None:
    result = process.run(["perf", *args], env=cpu_env(), timeout=timeout, stdout_file=output)
    if result.get("returncode") != 0:
        detail = result.get("error") or result.get("stderr", "").strip()[-1500:]
        msg = f"perf {args[0]} failed: {detail or result.get('returncode')}"
        raise RuntimeError(msg)


def _unavailable(error: str) -> dict[str, Any]:
    step = "Check the command and profiling error before retrying."
    tool = "profile_cpu"
    if "no usable samples" in error.lower():
        step = "Profile a longer representative workload to collect more samples."
    elif error.startswith("perf record failed") and any(
        marker in error.lower() for marker in _PERF_UNAVAILABLE
    ):
        tool = "verify_cpu"
        step = (
            "Compare commands with matching nonempty stdout without perf. "
            "For a breakdown, collect application stage times with stages enabled in search_cpu."
        )
    return {
        "kind": "unknown",
        "status": "unavailable",
        "headline": "No CPU hotspot measured.",
        "scope": "Linux perf, user-space cycles.",
        "hotspot": None,
        "instructions_per_cycle": None,
        "branch_miss_pct": None,
        "evidence": [],
        "limitations": [error],
        "next_step": step,
        "next_tool": tool,
    }


def diagnose_profile(result: dict[str, Any]) -> dict[str, Any]:
    """Interpret a live or saved CPU profile without executing its command."""
    if not result.get("hotspots"):
        return _unavailable(result.get("error") or "No usable samples in the CPU profile.")
    first = result["hotspots"][0]
    symbol = first["symbol"]
    unresolved = symbol in {"", "[unknown]", "??"} or symbol.startswith("0x")
    target = f"{symbol or '[unknown]'} in {first['dso']}"
    counts = result["counters"]
    cycles, instructions = counts["cycles"], counts["instructions"]
    branches, misses = counts["branches"], counts["branch-misses"]
    ipc = round(instructions / cycles, 4) if cycles and instructions is not None else None
    miss_pct = round(100 * misses / branches, 4) if branches and misses is not None else None
    samples = result["samples"]
    unit = "sample" if samples == 1 else "samples"
    evidence = [f"CPU {result['core']}  {samples} {unit}"]
    if ipc is not None:
        evidence.append(f"Instructions per cycle  {ipc:g}")
    if miss_pct is not None:
        evidence.append(f"Branch misses  {miss_pct:g}% of branches")
    limits = ["Cycle shares exclude kernel work and off-CPU waits. Check changes with wall time."]
    step = "Check the leading function for repeated work. Verify one change on the same input."
    tool = "verify_cpu"
    if unresolved:
        limits.append("The leading location has no resolved function name.")
        step = "Keep symbols in the executable and libraries, then profile the same input again."
        tool = "profile_cpu"
    if samples == 1:
        limits.append("One sample cannot establish a stable hotspot.")
        step = "Profile a longer representative workload to collect more samples."
        tool = "profile_cpu"
    if "error" in result:
        limits.append(result["error"])
        step = "Check the second run's exit status and perf stat error before retrying."
        tool = "profile_cpu"
    elif missing := [name for name, count in counts.items() if count is None]:
        limits.append("No counts available for " + ", ".join(missing) + ".")
    return {
        "kind": "cpu_address" if unresolved else "cpu_function",
        "status": "unresolved" if unresolved else "sampled",
        "headline": f"{target} accounts for {first['cycles_pct']:g}% of sampled user-space cycles.",
        "scope": "Includes startup. Counters cover the whole command in a separate run.",
        "hotspot": first,
        "instructions_per_cycle": ipc,
        "branch_miss_pct": miss_pct,
        "evidence": evidence,
        "limitations": limits,
        "next_step": step,
        "next_tool": tool,
    }


def render_profile_summary(result: dict[str, Any]) -> str:
    """Show the leading CPU location, evidence and next experiment without an agent."""
    lines = diagnosis_lines(result.get("diagnosis") or diagnose_profile(result))
    if len(result.get("hotspots", [])) > 1:
        lines.append("Other sampled locations")
        lines.extend(
            f"  {row['cycles_pct']:6.2f}%  {row['symbol']}  ({row['dso']})"
            for row in result["hotspots"][1:]
        )
    return "\n".join(lines)


def profile_cpu(
    command: str, core: int | None = None, timeout: int = 60, top: int = 10
) -> dict[str, Any]:
    """Run a pinned command twice, first under perf record and then under perf stat.

    Pass a quoted command line without shell syntax. Both runs include startup and discard
    stdout. The hotspots are shares of sampled user-space cycles for the whole command.
    Keep symbols in the executable to see function names. Use a separate comparison for speed.
    Read diagnosis for the leading location, limits and next tool. A failed second run
    returns an error alongside the first profile. The timeout applies per perf invocation.
    """
    if top < 1 or timeout < 1:
        error = "top and timeout must be positive"
        return {"event": "cycles:u", "error": error, "diagnosis": _unavailable(error)}
    result: dict[str, Any] = {"event": "cycles:u"}
    try:
        argv, cpu = prepare(command, core)
        with TemporaryDirectory(prefix="hotkernel-perf-") as directory:
            data = str(Path(directory) / "perf.data")
            report = Path(directory) / "report.txt"
            stats = Path(directory) / "stats.txt"
            _perf(
                [
                    "record",
                    "-q",
                    "-F",
                    "997",
                    "-e",
                    "cycles:u",
                    "-B",
                    "-N",
                    "-o",
                    data,
                    "--",
                    *argv,
                ],
                timeout,
            )
            # A long report's hottest rows are the first ones. process.run keeps only the tail.
            with report.open("wb") as output:
                _perf(
                    [
                        "report",
                        "--stdio",
                        "--no-children",
                        "--sort",
                        "dso,symbol",
                        "--field-separator",
                        "|",
                        "-n",
                        "-i",
                        data,
                    ],
                    timeout,
                    output,
                )
            sample = _hotspots(report.read_text(errors="replace"), top)
            result.update(cmd=argv, core=cpu, **sample, counters=dict.fromkeys(_EVENTS))
            events = ",".join(f"{event}:u" for event in _EVENTS)
            _perf(["stat", "-x", ";", "-o", str(stats), "-e", events, "--", *argv], timeout)
            result["counters"] = _counters(stats.read_text(errors="replace"))
    except (OSError, RuntimeError, ValueError) as exc:
        result["error"] = str(exc)
    return {**result, "diagnosis": diagnose_profile(result)}
