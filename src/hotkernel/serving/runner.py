"""Launch each local engine in its own interpreter under the existing GPU lock."""

from __future__ import annotations

import json
import os
import re
from collections import deque
from dataclasses import asdict, dataclass, field
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from hotkernel.results import INPUT_ERRORS, read_json
from hotkernel.runtime import process, toolchain
from hotkernel.serving.acceptance import check_passes
from hotkernel.serving.architecture import (
    adaptive_trials,
    architecture_report,
    check_device,
    check_projection,
    decode_trials,
    draft_trials,
    fallback_decode,
    nvfp4_trials,
    packing_evidence,
    refine_attention,
    refine_budget,
    refine_lookahead,
    refine_packing,
    refine_prefetch,
    refine_ranking,
    refine_suffix,
    tiered_queue,
)
from hotkernel.serving.measurement import best_confirmed, measure, verdict
from hotkernel.serving.plan import (
    DECODE_EXPERIMENTS,
    DECODE_WORKER,
    GPU_EXPERIMENTS,
    NVFP4_WORKER,
    Trial,
)
from hotkernel.serving.prefix import prefix_budget
from hotkernel.serving.profile import read_profile

if TYPE_CHECKING:
    from collections.abc import Callable

    from hotkernel.serving.latency import Limits
    from hotkernel.serving.measurement import Tokens
    from hotkernel.serving.plan import Search, Workload

Result = dict[str, Any]
_WORKER = Path(__file__).resolve().parents[1] / "workers" / "serving.py"

_NVFP4_UNAVAILABLE = "NVFP4 requires an aligned output head and supported FP4 operators"
_FAILURES = {
    "engine did not activate the qk": "The engine did not activate its QK and RoPE fusion pass",
    "nsight systems executable not found": "Nsight Systems is unavailable in this worker",
    "dense projections require": "Use batch invariance on a CUDA GPU with BF16 support",
    "no eligible projections": "No eligible BF16 projections in this model",
    "no active projections": "The worker did not execute the projection kernel",
    "draft head": "Check the local predictor format, digest and compatibility with the model",
    "no eligible swiglu block": "No eligible SwiGLU block passed the fused BF16 projection checks",
    "no eligible packed bf16": "No eligible packed BF16 layers within the memory budget",
    "no eligible unquantized output head": "Model lacks a compatible BF16 output head",
    "nvfp4 requires sm 120 or 121, 128-aligned bf16 weights and fp4 operators": _NVFP4_UNAVAILABLE,
    "illegal memory access": "CUDA reported an illegal memory access",
    "leave no gpu memory for the kv cache": "SGLang has no memory left for its KV cache",
    "out of memory": "Insufficient memory",
    "less than desired gpu memory utilization": "Insufficient free GPU memory at startup",
    "modulenotfounderror": "An engine dependency is missing",
    "does not support triton attention": "Model does not support Triton attention",
    "cannot verify a clean prefix cache": "Could not verify a prefix cache reset",
    "engine did not apply requested prefix": "Engine changed the prefix cache policy",
    "unexpected keyword argument": "The engine rejected an option",
    "timeouterror": "A request timed out",
    "unexpected finish reason": "Generation stopped unexpectedly",
}


_ALIGNMENT = re.compile(
    r"Chunked prefill is aligned to ([0-9]{1,9}) tokens, "
    r"but each rank's chunked prefill size is ([0-9]{1,9});"
)


class _ChunkLimitError(ValueError):
    def __init__(self, minimum: int) -> None:
        self.minimum = minimum
        super().__init__(f"SGLang requires a prefill chunk of at least {minimum} tokens.")


def _failure(engine: str, result: Result, log: Path) -> str:
    output = (result["stdout"] + result["stderr"]).lower()
    reason = next((message for key, message in _FAILURES.items() if key in output), None)
    exit_code = f"{engine} exited with code {result['returncode']}"
    message = f"{reason} ({exit_code})" if reason is not None else exit_code
    return f"{message}. See {log.name} in evidence_dir if enabled."


def _check_execution(trial: Trial, raw: Result) -> None:
    if any("peak" not in run for run in raw["runs"]):
        msg = "Missing measured client concurrency."
        raise ValueError(msg)
    check_projection(trial.settings, raw.get("runtime", {}))


@dataclass
class Runner:
    """Replay a fixed local snapshot without embedding prompts in MCP messages."""

    model: Path
    workload: Workload
    search: Search
    directory: Path
    progress: Callable[[str], None] | None = None
    limits: Limits | None = field(default=None, kw_only=True)
    gpu: str = ""
    reference: list[Tokens] | None = None
    versions: dict[str, tuple[str, str]] = field(default_factory=dict)
    _nsys: str | None = field(default=None, init=False)
    _device: Result | None = field(default=None, init=False)

    def capture(
        self,
        trial: Trial,
        index: int,
        *,
        batches: list[list[str]] | None = None,
        profile: bool = False,
    ) -> Result:
        """Capture one engine launch, optionally timing separate sets of request IDs."""
        key = f"HOTKERNEL_{trial.engine.upper()}_PYTHON"
        python = os.environ.get(key) or os.environ.get("HOTKERNEL_PYTHON")
        if python is None or not python.strip():
            msg = f"Set {key} or HOTKERNEL_PYTHON to the {trial.engine} interpreter."
            raise ValueError(msg)
        plan = {
            "model": str(self.model),
            "workload": str(self.directory / "workload.json"),
            "engine": trial.engine,
            "name": trial.name,
            "replay": self.search.replay,
            "seed": self.search.seed,
            "workload_sha256": self.workload.digest,
            "settings": trial.settings,
            "concurrency": self.search.concurrency,
            "repeats": self.search.repeats,
            "timeout_s": self.search.timeout,
            **({"adaptive": True} if self.search.experiment in GPU_EXPERIMENTS else {}),
        }
        if batches is not None:
            plan["batches"] = batches
        prefix = f"{index:02d}-{trial.engine}"
        if profile:
            prefix += "-profile"
            plan.update(nsight=True, repeats=1)
        request = self.directory / f"{prefix}.plan.json"
        output = self.directory / f"{prefix}.json"
        request.write_text(json.dumps(plan), encoding="utf-8")
        env = {
            **os.environ,
            "PYTHONHASHSEED": str(self.search.seed),
            "VLLM_BATCH_INVARIANT": "1" if self.search.replay == "invariant" else "0",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "VLLM_NO_USAGE_STATS": "1",
            "VLLM_DO_NOT_TRACK": "1",
            "DO_NOT_TRACK": "1",
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
            "TOKENIZERS_PARALLELISM": "false",
        }
        if profile:
            output.with_suffix(".nsight").mkdir(mode=0o700)
            if self._nsys is not None:
                env["HOTKERNEL_NSYS"] = self._nsys
        result = process.run(
            [python, str(_WORKER), str(request), str(output)], timeout=self.search.timeout, env=env
        )
        if "error" in result:
            raise ValueError(result["error"])
        log = self.directory / f"{prefix}.log"
        log.write_text(result["stdout"] + "\n" + result["stderr"], encoding="utf-8")
        if result["returncode"]:
            if trial.engine == "sglang" and "chunked_prefill_size" in trial.settings:
                match = _ALIGNMENT.search(result["stdout"] + result["stderr"])
                if match and int(match[2]) == trial.settings["chunked_prefill_size"]:
                    raise _ChunkLimitError(int(match[1]))
            raise ValueError(_failure(trial.engine, result, log))
        raw = read_json(output)
        self._check_worker(trial, raw, plan)
        return raw

    def _check_worker(self, trial: Trial, raw: Result, plan: Result) -> None:
        expected = {
            k: plan[k] for k in ("model", "concurrency", "workload_sha256", "replay", "seed")
        }
        expected.update(precision="BF16", order="alternating")
        if (
            raw["engine"] != trial.engine
            or raw.get("name") != trial.name
            or raw.get("profiled", False) is not plan.get("nsight", False)
            or raw.get("protocol") != expected
            or not all(
                isinstance(raw.get(k), str) and raw[k].strip() for k in ("gpu", "version", "torch")
            )
        ):
            msg = "Missing or mismatched worker metadata."
            raise ValueError(msg)
        if self.gpu and raw["gpu"] != self.gpu:
            msg = "Workers reported different GPUs."
            raise ValueError(msg)
        _check_execution(trial, raw)
        if plan.get("adaptive"):
            self._device = check_device(trial.settings, raw["runtime"], self._device)
            check_passes(raw, trial.settings)
        versions = raw["version"], raw["torch"]
        if self.versions.setdefault(trial.engine, versions) != versions:
            msg = "Engine or PyTorch version changed during the search."
            raise ValueError(msg)

    def _profile(self, config: Trial, index: int, row: Result) -> None:
        if self.progress is not None:
            self.progress(f"Profiling {config.name} after warmup with Nsight Systems")
        raw = self.capture(config, index, profile=True)
        stats, _ = measure(raw, self.workload, None, repeats=1, concurrency=self.search.concurrency)
        digest = stats["quality"]["output_sha256"][0]
        if digest != row["quality"]["output_sha256"][0]:
            msg = (
                f"Nsight replay changed the outputs of {config.name}. "
                "Check repeatability with invariant replay before attributing GPU time."
            )
            raise ValueError(msg)
        path = self.directory / f"{index:02d}-{config.engine}-profile.nsight" / "trace.sqlite"
        row["nsight"] = read_profile(path, digest)

    def _verdict(self, trial: Result, baseline: Result) -> None:
        verdict(
            trial,
            baseline,
            self.search.min_speedup,
            require_faster_ttft=self.search.require_faster_ttft,
        )

    def trial(self, trial: Trial, index: int, baseline: Result | None) -> Result:
        """Retain failures and keep them out of the ranking."""
        row = asdict(trial)
        try:
            raw = self.capture(trial, index)
            stats, responses = measure(
                raw,
                self.workload,
                self.reference,
                repeats=self.search.repeats,
                concurrency=self.search.concurrency,
                limits=self.limits,
            )
            row.update(stats, version=raw["version"], torch=raw["torch"])
            if "runtime" in raw:
                row["runtime"] = raw["runtime"]
            if baseline is None:
                self.gpu = raw["gpu"]
                self.reference = responses
                row.update(status="baseline", speedup=1.0, reason="Reference configuration")
            else:
                self._verdict(row, baseline)
        except _ChunkLimitError as exc:
            return {
                **asdict(trial),
                "status": "failed",
                "reason": str(exc),
                "prefill_minimum": exc.minimum,
            }
        except INPUT_ERRORS as exc:
            return {**asdict(trial), "status": "failed", "reason": str(exc)}
        return row

    def _repeat(self, config: Trial, index: int, *, packing: Result | None = None) -> Result:
        try:
            raw = self.capture(config, index)
            if packing_evidence(raw.get("runtime", {})) != packing:
                msg = "Packed BF16 coverage changed after restart."
                raise ValueError(msg)
            stats, _ = measure(
                raw,
                self.workload,
                self.reference,
                repeats=self.search.repeats,
                concurrency=self.search.concurrency,
                limits=self.limits,
            )
        except INPUT_ERRORS as exc:
            return {"error": str(exc)}
        if policy := raw.get("runtime", {}).get("queue_policy"):
            stats["queue_policy"] = policy
        if packing is not None:
            stats["packing"] = packing
        if count := raw.get("runtime", {}).get("projections", {}).get("lookahead_proposals"):
            stats["lookahead_proposals"] = count
            if "draft_counts" in raw["runtime"]:
                stats["draft_counts"] = raw["runtime"]["draft_counts"]
        return stats

    def _recheck(self, config: Trial, trials: list[Result]) -> None:
        baseline = trials[0]
        baseline["recheck"] = self._repeat(config, len(trials))
        for row in trials:
            if row["status"] == "confirmed":
                self._verdict(row, baseline)
        if self.search.experiment in GPU_EXPERIMENTS:
            index = len(trials) + 1
            while (best := best_confirmed(trials)) is not None:
                chosen = Trial(best["engine"], best["name"], best["settings"])
                if self.progress is not None:
                    self.progress(f"Verifying {chosen.name} in a fresh engine")
                best["verification"] = self._repeat(
                    chosen, index, packing=packing_evidence(best["runtime"])
                )
                self._verdict(best, baseline)
                if best["status"] == "confirmed":
                    break
                index += 1

    def _announce(self, trial: Trial, index: int, remaining: int) -> None:
        if self.progress is None:
            return
        if self.search.experiment in GPU_EXPERIMENTS and not index:
            self.progress(f"Measuring {trial.name} to choose GPU trials")
        else:
            self.progress(f"Testing {trial.name} ({index + 1}/{index + 1 + remaining})")

    def _trials(self, configs: list[Trial]) -> list[Result]:
        pending = deque(configs)
        probes: list[Trial] = []
        adjusted = False
        trials: list[Result] = []
        while pending:
            config = pending.popleft()
            i = len(trials)
            self._announce(config, i, len(pending))
            row = self.trial(config, i, trials[0] if trials else None)
            trials.append(row)
            if self.progress is not None:
                rate = row.get("metrics", {}).get("requests_per_second")
                outcome = f"{rate:.2f} requests/s" if rate is not None else "failed"
                self.progress(f"{config.name}  {outcome}")
            if not i and row["status"] == "failed":
                break
            if not i and self.search.experiment in GPU_EXPERIMENTS:
                plan = {
                    "adaptive": adaptive_trials,
                    "decode": decode_trials,
                    "full_vocab": partial(decode_trials, full_vocab=True),
                    "nvfp4": nvfp4_trials,
                    "draft": partial(draft_trials, search=self.search),
                }[self.search.experiment]
                probes = plan(config, self.workload, row)
                pending.extend(probes)
            elif (
                self.search.experiment == "draft"
                and config.settings.get("worker_cls") == NVFP4_WORKER
                and row["status"] == "failed"
                and row["reason"].startswith(_NVFP4_UNAVAILABLE)
            ):
                # Both trials share the output head. Reuse the pinned digest and queue.
                pending = deque(
                    Trial(
                        t.engine,
                        f"{t.name} (FP8 ranking)",
                        t.settings | {"worker_cls": DECODE_WORKER},
                    )
                    for t in probes
                )
            if (
                self.search.experiment == "nsight"
                and config in configs
                and row["status"] != "failed"
            ):
                self._profile(config, i, row)
                probes = self.search.guided_trials(config, self.workload, row["nsight"])
                pending.extendleft(reversed(probes))
            minimum = row.get("prefill_minimum")
            if (
                minimum is not None
                and not adjusted
                and config.settings["chunked_prefill_size"] < minimum <= self.search.context
            ):
                adjusted = True
                pending.appendleft(config)
                pending = deque(t.align_prefill(minimum) for t in pending)
        return trials

    def _refine(self, trials: list[Result]) -> None:
        def test(probe: Trial) -> None:
            if self.progress is not None:
                self.progress(f"Testing {probe.name}")
            trials.append(self.trial(probe, len(trials), trials[0]))

        margin = self.search.min_speedup if self.search.require_faster_ttft else None
        budget = partial(refine_budget, ttft_margin=margin)
        refinements = {
            "adaptive": (refine_budget, refine_packing),
            "draft": (),
            "decode": (fallback_decode, budget, refine_ranking, refine_packing),
            "full_vocab": (budget, refine_packing),
        }[self.search.experiment]
        for refine in refinements:
            if probe := refine(trials):
                test(probe)
        decode = self.search.experiment in DECODE_EXPERIMENTS
        if decode:
            for probe in refine_suffix(trials, self.search.concurrency):
                test(probe)
        last = (refine_lookahead,) if decode else ()
        last += (refine_attention, refine_prefetch)
        last += (tiered_queue,) if decode and self.search.queue_policy == "tiered" else ()
        for refine in last:
            if probe := refine(trials):
                test(probe)

    def run(self) -> Result:
        """Evaluate a finite set of engine controls and shape-aware alternatives."""
        if self.search.experiment == "nsight":
            exe = toolchain.which_or_error("nsys")
            if isinstance(exe, dict):
                return {"error": exe["error"]}
            self._nsys = exe
        (self.directory / "workload.json").write_bytes(self.workload.raw)
        configs = self.search.trials(self.workload)
        trials = self._trials(configs)
        if trials[0]["status"] == "failed":
            return {"error": "Baseline failed. " + trials[0]["reason"], "trials": trials}
        if self.search.experiment in ("adaptive", "draft", *DECODE_EXPERIMENTS):
            self._refine(trials)
        if any(row["status"] == "confirmed" for row in trials):
            reference = configs[0]
            if self.progress is not None:
                self.progress(f"Rechecking {reference.name} after search")
            self._recheck(reference, trials)
        best = best_confirmed(trials)
        if self._nsys is not None and best is not None and "nsight" not in best:
            self._profile(
                Trial(best["engine"], best["name"], best["settings"]), trials.index(best), best
            )
        return {
            "kind": "serving",
            **(
                {"architecture": architecture_report(trials)}
                if self.search.experiment in GPU_EXPERIMENTS
                else {}
            ),
            **({"latency_limits": self.limits} if self.limits is not None else {}),
            "status": "confirmed" if best is not None else "keep_baseline",
            "selected": best["name"] if best is not None else None,
            "model": str(self.model),
            "precision": "BF16",
            "order": "alternating",
            "experiment": self.search.experiment,
            "replay": self.search.replay,
            "seed": self.search.seed,
            "gpu": self.gpu,
            "concurrency": self.search.concurrency,
            "requests": len(self.workload.limits),
            "context": self.workload.context_stats() | {"configured": self.search.context},
            "repeats": self.search.repeats,
            "min_speedup": self.search.min_speedup,
            "require_faster_ttft": self.search.require_faster_ttft,
            "workload_sha256": self.workload.digest,
            "prefix": prefix_budget(
                self.workload,
                reported=tuple(
                    b for t in trials if (b := t.get("runtime", {}).get("block_size")) is not None
                ),
            ),
            "trials": trials,
        }
