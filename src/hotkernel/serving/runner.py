"""Launch each local engine in its own interpreter under the existing GPU lock."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from hotkernel.results import INPUT_ERRORS, read_json
from hotkernel.runtime import process
from hotkernel.serving.measurement import measure, verdict

if TYPE_CHECKING:
    from collections.abc import Callable

    from hotkernel.serving.measurement import Tokens
    from hotkernel.serving.plan import Search, Trial, Workload

Result = dict[str, Any]
_WORKER = Path(__file__).resolve().parents[1] / "workers" / "serving.py"

_FAILURES = {
    "illegal memory access": "CUDA reported an illegal memory access",
    "out of memory": "Insufficient memory",
    "modulenotfounderror": "An engine dependency is missing",
    "unexpected keyword argument": "The engine rejected an option",
    "timeouterror": "A request timed out",
    "unexpected finish reason": "Generation stopped unexpectedly",
}


def _failure(engine: str, result: Result, log: Path) -> str:
    output = (result["stdout"] + result["stderr"]).lower()
    reason = next((message for key, message in _FAILURES.items() if key in output), None)
    exit_code = f"{engine} exited with code {result['returncode']}"
    message = f"{reason} ({exit_code})" if reason is not None else exit_code
    return f"{message}. See {log.name} in evidence_dir if enabled."


@dataclass
class Runner:
    """Replay a fixed local snapshot without embedding prompts in MCP messages."""

    model: Path
    workload: Workload
    search: Search
    directory: Path
    progress: Callable[[str], None] | None = None
    gpu: str = ""
    reference: list[Tokens] | None = None
    versions: dict[str, tuple[str, str]] = field(default_factory=dict)

    def _worker(self, trial: Trial, index: int) -> Result:
        key = f"HOTKERNEL_{trial.engine.upper()}_PYTHON"
        python = os.environ.get(key) or os.environ.get("HOTKERNEL_PYTHON")
        if python is None or not python.strip():
            msg = f"Set {key} or HOTKERNEL_PYTHON to the {trial.engine} interpreter."
            raise ValueError(msg)
        plan = {
            "model": str(self.model),
            "workload": str(self.directory / "workload.json"),
            "engine": trial.engine,
            "settings": trial.settings,
            "concurrency": self.search.concurrency,
            "repeats": self.search.repeats,
            "timeout_s": self.search.timeout,
        }
        prefix = f"{index:02d}-{trial.engine}"
        request = self.directory / f"{prefix}.plan.json"
        output = self.directory / f"{prefix}.json"
        request.write_text(json.dumps(plan), encoding="utf-8")
        env = {
            **os.environ,
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "VLLM_NO_USAGE_STATS": "1",
            "VLLM_DO_NOT_TRACK": "1",
            "DO_NOT_TRACK": "1",
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
            "TOKENIZERS_PARALLELISM": "false",
        }
        result = process.run(
            [python, str(_WORKER), str(request), str(output)], timeout=self.search.timeout, env=env
        )
        if "error" in result:
            raise ValueError(result["error"])
        log = self.directory / f"{prefix}.log"
        log.write_text(result["stdout"] + "\n" + result["stderr"], encoding="utf-8")
        if result["returncode"]:
            raise ValueError(_failure(trial.engine, result, log))
        raw = read_json(output)
        if raw["engine"] != trial.engine or not all(
            isinstance(raw.get(k), str) and raw[k].strip() for k in ("gpu", "version", "torch")
        ):
            msg = "Missing or mismatched worker metadata."
            raise ValueError(msg)
        if self.gpu and raw["gpu"] != self.gpu:
            msg = "Workers reported different GPUs."
            raise ValueError(msg)
        versions = raw["version"], raw["torch"]
        if self.versions.setdefault(trial.engine, versions) != versions:
            msg = "Engine or PyTorch version changed during the search."
            raise ValueError(msg)
        return raw

    def trial(self, trial: Trial, index: int, baseline: Result | None) -> Result:
        """Retain failures and keep them out of the ranking."""
        row = asdict(trial)
        try:
            raw = self._worker(trial, index)
            stats, responses = measure(raw, self.workload, self.search, self.reference)
            row.update(stats, version=raw["version"], torch=raw["torch"])
            if baseline is None:
                self.gpu = raw["gpu"]
                self.reference = responses
                row.update(status="baseline", speedup=1.0, reason="Reference configuration")
            else:
                verdict(row, baseline, self.search.min_speedup)
        except INPUT_ERRORS as exc:
            return {**asdict(trial), "status": "failed", "reason": str(exc)}
        return row

    def _recheck(self, config: Trial, trials: list[Result]) -> None:
        baseline = trials[0]
        try:
            raw = self._worker(config, len(trials))
            stats, _ = measure(raw, self.workload, self.search, self.reference)
        except INPUT_ERRORS as exc:
            stats = {"error": str(exc)}
        baseline["recheck"] = stats
        for row in trials:
            if row["status"] == "confirmed":
                verdict(row, baseline, self.search.min_speedup)

    def run(self) -> Result:
        """Evaluate a finite set of engine controls and shape-aware alternatives."""
        trials = []
        (self.directory / "workload.json").write_bytes(self.workload.raw)
        configs = self.search.trials(self.workload)
        for i, config in enumerate(configs):
            if self.progress is not None:
                self.progress(f"Testing {config.name} ({i + 1}/{len(configs)})")
            row = self.trial(config, i, trials[0] if i else None)
            trials.append(row)
            if self.progress is not None:
                rate = row.get("metrics", {}).get("requests_per_second")
                outcome = f"{rate:.2f} requests/s" if rate is not None else "failed"
                self.progress(f"{config.name}  {outcome}")
            if i == 0 and row["status"] == "failed":
                return {"error": "Baseline failed. " + row["reason"], "trials": trials}
        if any(row["status"] == "confirmed" for row in trials):
            if self.progress is not None:
                self.progress(f"Rechecking {configs[0].name} after search")
            self._recheck(configs[0], trials)
        passed = [r for r in trials if r["status"] == "confirmed"]
        best = max(passed, key=lambda row: row["speedup"], default=None)
        return {
            "kind": "serving",
            "status": "confirmed" if best is not None else "keep_baseline",
            "selected": best["name"] if best is not None else None,
            "model": str(self.model),
            "gpu": self.gpu,
            "concurrency": self.search.concurrency,
            "requests": len(self.workload.limits),
            "repeats": self.search.repeats,
            "min_speedup": self.search.min_speedup,
            "workload_sha256": self.workload.digest,
            "trials": trials,
        }
