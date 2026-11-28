from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from hotkernel.hub.compare import compare_hub
from hotkernel.measurement import timing
from hotkernel.profiling import torch_profiler
from hotkernel.runtime import interpreter, process


@pytest.mark.parametrize(
    ("verdicts", "recommended", "traced"),
    [
        (("faster", "incorrect"), "activation", ["silu_and_mul_baseline", "activation"]),
        (("error", "slower"), None, ["silu_and_mul_baseline", "liger"]),
        (("error", "error"), None, ["silu_and_mul_baseline"]),
    ],
)
def test_compare_hub_candidates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    verdicts: tuple[str, str],
    recommended: str | None,
    traced: list[str],
) -> None:
    baseline = tmp_path / "silu_and_mul_baseline.py"
    baseline.touch()
    checked = []
    profiles = []
    monkeypatch.setattr(interpreter, "python_or_error", lambda: "python")
    monkeypatch.setattr(process, "run", lambda *_args, **_kwargs: {"returncode": 0})

    def verify(
        candidate: str, reference: str, *, n: int, warmup: int, **_kwargs: object
    ) -> dict[str, Any]:
        script = Path(candidate)
        checked.append(script)
        assert Path(reference) == baseline.resolve()
        assert (n, warmup) == (5, 1)
        assert str(baseline) in script.read_text()
        result = verdicts[len(checked) - 1]
        if result == "error":
            return {"error": "no compatible build"}
        return {"verdict": result, "candidate": {"mean_ms": 0.1 if result == "faster" else 0.01}}

    def trace(script: str, *, warm: bool, **_kwargs: object) -> dict[str, Any]:
        assert warm
        name = Path(script).stem
        profiles.append(name)
        return {
            "kernels": [{"short_name": name}],
            "cuda_events": 8,
            "tensor_copy_calls": 16 if name == "liger" else 0,
        }

    monkeypatch.setattr(timing, "verify", verify)
    monkeypatch.setattr(torch_profiler, "torch_trace", trace)
    result = compare_hub(baseline.name, cwd=str(tmp_path))

    assert result["operation"] == "silu_and_mul"
    assert result["recommended"] == recommended
    assert result["status"] == ("unavailable" if verdicts == ("error", "error") else "compared")
    assert profiles == traced
    assert not any(p.exists() for p in checked)
    assert [a["name"] for a in result["candidates"]] == ["activation", "liger"]
    assert all(len(a["revision"]) == 40 for a in result["candidates"])
    if "liger" in profiles:
        assert "input strides" in result["candidates"][1]["diagnosis"]["next_check"]


def test_compare_hub_unknown_operation_reports_catalog() -> None:
    result = compare_hub("not_in_catalog_baseline.py")
    assert "error" in result
    assert result["supported_operations"] == ["rmsnorm", "silu_and_mul"]


def test_compare_hub_missing_optional_dependency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    baseline = tmp_path / "rmsnorm_baseline.py"
    baseline.touch()
    monkeypatch.setattr(interpreter, "python_or_error", lambda: "python")
    monkeypatch.setattr(process, "run", lambda *_args, **_kwargs: {"returncode": 1})
    assert "HOTKERNEL_PYTHON" in compare_hub(str(baseline))["error"]
