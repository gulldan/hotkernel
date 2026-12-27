"""Export existing Nsight captures with the local CLI, without running the workload."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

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
        detail = result.get("error") or result.get("stderr", "").strip() or result.get("stdout")
        if not detail and tool == "ncu" and output.is_file():
            with output.open(encoding="utf-8", errors="replace") as stream:
                detail = stream.read(1000).strip()
        reason = detail or f"exit code {result.get('returncode')}"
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
