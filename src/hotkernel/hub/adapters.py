"""Pinned Hub adapters. Torch and kernels are imported only in the target interpreter."""

from __future__ import annotations

import os
import runpy
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType

    import torch


def _check_packed_gate(x: torch.Tensor) -> None:
    import torch  # noqa: PLC0415 -- torch exists only in the target interpreter

    if not (
        x.is_cuda
        and x.is_contiguous()
        and x.ndim
        and x.shape[-1] > 0
        and x.shape[-1] % 2 == 0
        and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
    ):
        msg = "silu_and_mul expects a contiguous CUDA float tensor with an even width"
        raise ValueError(msg)


def _activation_silu(
    kernel: ModuleType, _baseline: dict[str, Any]
) -> Callable[[torch.Tensor], torch.Tensor]:
    import torch  # noqa: PLC0415 -- torch exists only in the target interpreter

    def run(x: torch.Tensor) -> torch.Tensor:
        _check_packed_gate(x)
        out = torch.empty((*x.shape[:-1], x.shape[-1] // 2), device=x.device, dtype=x.dtype)
        return kernel.silu_and_mul(out, x)

    return run


def _liger_silu(
    kernel: ModuleType, _baseline: dict[str, Any]
) -> Callable[[torch.Tensor], torch.Tensor]:
    apply = kernel.layers.LigerSiLUMulFunction.apply

    def run(x: torch.Tensor) -> torch.Tensor:
        _check_packed_gate(x)
        return apply(*x.chunk(2, dim=-1))

    return run


def _liger_rmsnorm(
    kernel: ModuleType, baseline: dict[str, Any]
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    if "EPS" not in baseline:
        msg = "The RMSNorm baseline must define EPS so both variants use the same epsilon"
        raise ValueError(msg)
    eps = float(baseline["EPS"])
    apply = kernel.layers.LigerRMSNormFunction.apply

    def run(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return apply(x, weight, eps, 0.0, "gemma", False, None)  # noqa: FBT003 -- positional-only API

    return run


@dataclass(frozen=True)
class HubKernel:
    """A Hub kernel pinned to one revision, with the adapter that fits it to a target."""

    repo_id: str
    revision: str
    entry: str
    adapter: Callable[[ModuleType, dict[str, Any]], Callable[..., torch.Tensor]]

    def provenance(self) -> dict[str, Any]:
        """Return where the kernel comes from, for reports."""
        return {"repo_id": self.repo_id, "revision": self.revision, "entry": self.entry}


_ACTIVATION = "281eca0bef25176754f9e55cee447a7e99264e01"
_LIGER = "d38583f406e1ac2b7dfc0215da0135dca2243bea"

HUB_KERNELS = {
    "silu_and_mul": {
        "activation": HubKernel(
            "kernels-community/activation", _ACTIVATION, "silu_and_mul", _activation_silu
        ),
        "liger": HubKernel(
            "kernels-community/liger-kernels", _LIGER, "LigerSiLUMulFunction", _liger_silu
        ),
    },
    "rmsnorm": {
        "liger": HubKernel(
            "kernels-community/liger-kernels", _LIGER, "LigerRMSNormFunction", _liger_rmsnorm
        )
    },
}


def prepare_candidate(
    baseline_path: str, operation: str, name: str
) -> tuple[Any, Callable[..., torch.Tensor], Callable[..., None]]:
    """Load the baseline and the pinned kernel; return TARGET, the adapted kernel and run()."""
    os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    from kernels import get_kernel  # noqa: PLC0415 -- after the HF_HUB_* defaults, in the target env

    sys.path.insert(0, str(Path(baseline_path).parent))
    baseline = runpy.run_path(baseline_path)
    if not callable(baseline.get("run")) or not callable(
        getattr(baseline.get("TARGET"), "make_inputs", None)
    ):
        msg = "The baseline must expose TARGET and run(fn, impl, extra)"
        raise TypeError(msg)

    spec = HUB_KERNELS[operation][name]
    kernel = get_kernel(spec.repo_id, revision=spec.revision)
    return baseline["TARGET"], spec.adapter(kernel, baseline), baseline["run"]


def candidate_script(baseline: Path, operation: str, name: str) -> str:
    """Return a HotKernel target script that imports its adapter from hotkernel's own env."""
    spec = HUB_KERNELS[operation][name]
    return (
        "import sys\n"
        f"sys.path.insert(0, {str(Path(__file__).resolve().parents[2])!r})\n"
        "from hotkernel.hub.adapters import prepare_candidate\n"
        f"TARGET, profile_fn, run = prepare_candidate({str(baseline)!r}, {operation!r}, {name!r})\n"
        "if __name__ == '__main__':\n"
        f"    run(profile_fn, impl={spec.repo_id + ':' + spec.entry!r}, "
        f"extra={{'hub_kernel': {spec.provenance()!r}}})\n"
    )


def compare_traces(baseline: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    """Compare two warm traces and name the check that can explain the difference."""
    if (
        "error" in baseline
        or "error" in candidate
        or not (baseline.get("kernels") and candidate.get("kernels"))
    ):
        return {
            "next_check": "Collect a CUDA trace for both variants before attributing the result."
        }

    copies = [trace["tensor_copy_calls"] for trace in (baseline, candidate)]
    hotspot = candidate["kernels"][0]
    if copies[1] > copies[0]:
        next_check = "Inspect input strides and aten::copy_ calls for extra layout conversions."
    else:
        next_check = (
            f"Profile {hotspot['short_name']} with Nsight Compute, if available, "
            "to check memory traffic and compute utilization."
        )
    return {
        "cuda_events": {"baseline": baseline["cuda_events"], "candidate": candidate["cuda_events"]},
        "tensor_copy_calls": {"baseline": copies[0], "candidate": copies[1]},
        "candidate_hotspot": hotspot,
        "next_check": next_check,
    }
