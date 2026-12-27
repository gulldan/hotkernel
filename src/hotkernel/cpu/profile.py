"""Find user-space CPU hotspots with Linux perf, separately from timing."""

from __future__ import annotations

import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import IO, Any

from hotkernel.cpu.host import cpu_env, prepare
from hotkernel.runtime import process

_EVENTS = ("cycles", "instructions", "branches", "branch-misses")


def _counters(text: str) -> dict[str, int | None]:
    """Read perf stat -x ';'. Unavailable counters stay null, not zero."""
    counts: dict[str, int | None] = {event: None for event in _EVENTS}  # noqa: C420 -- ty needs the value type
    for line in text.splitlines():
        match line.split(";"):
            case [value, _, event, *_] if value.strip().isdecimal():
                key = event.strip().removesuffix(":u")
                if key in counts:
                    counts[key] = int(value)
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
                samples += int(count)
                if len(rows) < top:
                    rows.append(
                        {
                            "cycles_pct": pct,
                            "samples": int(count),
                            "dso": dso.strip(),
                            "symbol": symbol.strip().removeprefix("[.] "),
                        }
                    )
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


def profile_cpu(
    command: str, core: int | None = None, timeout: int = 60, top: int = 10
) -> dict[str, Any]:
    """Run a pinned command twice, first under perf record and then under perf stat.

    Pass a quoted command line without shell syntax. Both runs include startup and discard
    stdout. The hotspots are shares of sampled user-space cycles for the whole command.
    Keep symbols in the executable to see function names. Use a separate comparison for speed.
    The timeout applies to each perf invocation, including the report.
    """
    if top < 1 or timeout < 1:
        return {"error": "top and timeout must be positive"}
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
            events = ",".join(f"{event}:u" for event in _EVENTS)
            _perf(["stat", "-x", ";", "-o", str(stats), "-e", events, "--", *argv], timeout)
            counts = _counters(stats.read_text(errors="replace"))
    except (OSError, RuntimeError, ValueError) as exc:
        return {"error": str(exc)}
    return {"cmd": argv, "core": cpu, "event": "cycles:u", **sample, "counters": counts}
