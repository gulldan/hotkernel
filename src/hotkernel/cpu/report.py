"""Render the CPU-only search report command."""

from typing import Any

from hotkernel.report import from_files


def report_cpu(results: list[str], output: str) -> dict[str, Any]:
    """Render one or several search.json files as a portable interactive HTML report."""
    return from_files(results, output, searches_only=True)
