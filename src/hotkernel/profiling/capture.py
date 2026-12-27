"""Export existing Nsight captures with the local CLI, without running the workload."""

from __future__ import annotations

import csv
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

from hotkernel.profiling import reports
from hotkernel.runtime import process, toolchain

if TYPE_CHECKING:
    from collections.abc import Generator


_PAGES = {
    "details": ("--page", "details"),
    "raw": ("--page", "raw", "--print-units", "base"),  # raw scales units even with --csv
    "source": ("--page", "source", "--print-source", "sass"),
    "lines": ("--page", "source", "--print-source", "cuda,sass"),
}


def import_compute(
    exe: str, report: str, csv_path: str, page: str, timeout: int
) -> dict[str, Any] | None:
    """Write one page of a saved report as CSV to csv_path; return the failed run, or None.

    --log-file makes ncu write the CSV itself; a details page is one row per metric per launch
    (hundreds of KB for a few launches) and would not survive the stdout tail.
    """
    imp = process.run(
        [exe, "--import", report, "--csv", *_PAGES[page], "--log-file", csv_path], timeout=timeout
    )
    if "error" in imp or imp["returncode"] != 0 or not Path(csv_path).exists():
        return imp
    return None


def import_source(exe: str, report: str, prefix: str, timeout: int) -> dict[str, Any]:
    """Read stall samples, optionally annotated with CUDA lines, from one saved report."""
    sass_csv, lines_csv = f"{prefix}.source.csv", f"{prefix}.lines.csv"
    try:
        failed = import_compute(exe, report, sass_csv, "source", timeout)
        if failed is not None:
            return {"source_error": failed}
        if import_compute(exe, report, lines_csv, "lines", timeout) is not None:
            Path(lines_csv).unlink(missing_ok=True)  # discard incomplete line mappings
        kernels = reports.hot_instructions(sass_csv, lines_csv)
    except (OSError, ValueError, csv.Error, OverflowError) as exc:
        return {"source_error": {"error": str(exc)}}
    if not kernels:
        return {"source_error": {"error": "No SASS records. Capture with SourceCounters enabled."}}
    return {"source_csv": sass_csv, "hot_instructions": kernels}


def _failure_reason(result: dict[str, Any], log: Path | None) -> str:
    detail = result.get("error") or result.get("stderr", "").strip() or result.get("stdout")
    if not detail and log is not None and log.is_file():
        with log.open(encoding="utf-8", errors="replace") as stream:
            detail = stream.read(1000).strip()
    if bool(detail):
        return str(detail)
    return f"exit code {result.get('returncode')}" if result.get("returncode") else "no data"


def source_counters(path: Path) -> list[dict[str, Any]]:
    """Import SASS from a local Compute capture without rerunning its workload."""
    path = path.expanduser().absolute()
    if path.suffix.lower() not in {".ncu-rep", ".ncu-repz"}:
        msg = "Expected an Nsight Compute .ncu-rep or .ncu-repz capture."
        raise ValueError(msg)
    if not path.is_file():
        msg = f"Cannot find Nsight capture file {path}."
        raise ValueError(msg)
    exe = toolchain.which_or_error("ncu")
    if isinstance(exe, dict):
        raise ValueError(exe["error"])  # noqa: TRY004 -- missing executable
    try:
        with TemporaryDirectory(prefix="hotkernel-nsight-") as tmp:
            prefix = str(Path(tmp) / "capture")
            result = import_source(exe, str(path), prefix, process.DEFAULT_TIMEOUT)
            if "source_error" not in result:
                return result["hot_instructions"]
            reason = _failure_reason(result["source_error"], Path(f"{prefix}.source.csv"))
    except OSError as exc:
        msg = f"Could not export {path.name}: {exc}"
        raise ValueError(msg) from exc
    msg = f"ncu could not read SASS from {path.name}: {reason}"
    raise ValueError(msg)


def _export(path: Path, output: Path) -> None:
    tool = "nsys" if output.suffix == ".sqlite" else "ncu"
    exe = toolchain.which_or_error(tool)
    if isinstance(exe, dict):
        raise ValueError(exe["error"])  # noqa: TRY004 -- missing executable
    if tool == "nsys":
        result = process.run(
            [exe, "export", "--type", "sqlite", "--output", str(output), str(path)]
        )
    else:
        result = import_compute(exe, str(path), str(output), "raw", process.DEFAULT_TIMEOUT)
    if result is not None and result.get("returncode") != 0:
        reason = _failure_reason(result, output if tool == "ncu" else None)
        msg = f"{tool} could not export {path.name}: {reason}"
        raise ValueError(msg)
    if not output.is_file() or not output.stat().st_size:
        msg = f"{tool} produced no data for {path.name}. Check the capture and tool version."
        raise ValueError(msg)


@contextmanager
def exported_profile(path: Path) -> Generator[Path]:
    """Yield a temporary Systems SQLite or Compute raw CSV export for a native report."""
    path = path.expanduser().absolute()
    suffix = path.suffix.lower()
    if suffix not in {".nsys-rep", ".ncu-rep", ".ncu-repz"}:
        msg = "Expected an Nsight .nsys-rep, .ncu-rep or .ncu-repz capture."
        raise ValueError(msg)
    if not path.is_file():
        msg = f"Cannot find Nsight capture file {path}."
        raise ValueError(msg)
    with TemporaryDirectory(prefix="hotkernel-nsight-") as tmp:
        output = Path(tmp) / ("capture.sqlite" if suffix == ".nsys-rep" else "capture.csv")
        try:
            _export(path, output)
        except OSError as exc:
            msg = f"Could not export {path.name}: {exc}"
            raise ValueError(msg) from exc
        yield output
