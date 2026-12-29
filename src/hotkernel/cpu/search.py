"""Budgeted CPU tuning with a frozen reference, separate selection and confirmation."""

from __future__ import annotations

import json
import math
import statistics
import time
from collections.abc import Callable  # noqa: TC003 -- MCP resolves progress annotations
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from hotkernel.cpu.audit import audit_cpu, collect_stages
from hotkernel.cpu.host import cpu_info
from hotkernel.cpu.profile import profile_cpu
from hotkernel.cpu.space import Space
from hotkernel.cpu.summary import summarize_search
from hotkernel.cpu.verify import _MARGIN, verify_cpu
from hotkernel.report import write_report

Result = dict[str, Any]
_REPEATS = 3
_BOUNDS = {"budget": (1, 128), "finalists": (1, 8), "pairs": (6, 100), "timeout": (1, 3600)}


def _validate_inputs(plan: Result) -> None:
    for key in ("name", "screen", "holdout", "audit"):
        value = plan.get(key)
        if key == "audit" and value == "":
            continue
        if not isinstance(value, str) or not value.strip() or "\0" in value:
            msg = f"invalid or missing {key}"
            raise ValueError(msg)
    if plan["screen"] == plan["holdout"]:
        msg = "screen and holdout must be distinct inputs"
        raise ValueError(msg)


def _validate_options(plan: Result) -> None:
    for key, (lo, hi) in _BOUNDS.items():
        if type(plan[key]) is not int or not lo <= plan[key] <= hi:
            msg = f"{key} must be an integer in {lo}..{hi}"
            raise ValueError(msg)
    if plan["core"] is not None and type(plan["core"]) is not int:
        msg = "core must be a logical CPU number"
        raise ValueError(msg)
    if not all(isinstance(plan[k], bool) for k in ("profile", "stages")):
        msg = "profile and stages must be booleans"
        raise ValueError(msg)
    for key in ("labels", "stage_labels", "tips"):
        mapping = plan.get(key, {})
        if not isinstance(mapping, dict) or not all(isinstance(s, str) for s in mapping.values()):
            msg = f"{key} must map names to text"
            raise ValueError(msg)


def _plan(path: Path) -> tuple[Result, Space]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        msg = "expected a JSON object"
        raise TypeError(msg)
    plan: Result = {
        "budget": 12,
        "finalists": 2,
        "pairs": 10,
        "timeout": 60,
        "profile": True,
        "stages": False,
        "core": None,
        "audit": "",
        **raw,
    }
    _validate_inputs(plan)
    _validate_options(plan)
    space = Space(plan["command"], plan["parameters"])
    plan["budget"] = min(plan["budget"], space.size - 1)
    return plan, space


def _save(path: Path, text: str) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(text, encoding="utf-8")
    temp.replace(path)


@dataclass
class _Search:
    plan: Result
    space: Space
    path: Path
    core: int
    data: Result
    progress: Callable[[Result], None] | None = None
    start: float = field(default_factory=time.monotonic)
    outputs: dict[str, Result] = field(default_factory=dict)
    executables: dict[str, Result] = field(default_factory=dict)

    def save(self, phase: str) -> None:
        self.data.update(phase=phase, elapsed_s=round(time.monotonic() - self.start, 2))
        _save(self.path / "search.json", json.dumps(self.data, ensure_ascii=False, indent=2))
        write_report([self.data], self.path / "report.html")
        if self.progress is not None:
            self.progress(self.data)

    def _pair(self, params: dict[str, str], case: str, n: int) -> Result:
        base = self.space.render(self.space.baseline, case)
        test = self.space.render(params, case)
        options = {"core": self.core, "timeout": int(self.plan["timeout"])}
        if n:
            result = verify_cpu(base, test, n=n, warmup=1, **options)
        else:
            result = audit_cpu(base, test, **options)
        if result.get("verdict") == "invalid":
            raise ValueError(result.get("reason", "invalid reference"))
        if result.get("output") is not None:
            if self.outputs.setdefault(case, result["output"]) != result["output"]:
                msg = f"baseline output changed between comparisons on {case}"
                raise ValueError(msg)
            for binary in result["executables"].values():
                if self.executables.setdefault(binary["path"], binary) != binary:
                    msg = f"executable changed during search: {binary['path']}"
                    raise ValueError(msg)
        return result

    def _diagnose(self, params: dict[str, str], side: str) -> None:
        cmd = self.space.render(params, self.plan["holdout"])
        options = {"core": self.core, "timeout": int(self.plan["timeout"])}
        diag: Result = {}
        if self.plan["profile"]:
            diag["perf"] = profile_cpu(cmd, **options)
        if self.plan["stages"]:
            diag["stages"] = collect_stages(cmd, **options)
        self.data["diagnostics"][side] = diag

    def _select(self) -> Result | None:
        screen = self.plan["screen"]
        trials = self.data["trials"]
        history = []
        for _ in range(self.plan["budget"]):
            params = self.space.next(history)
            if params is None:
                break
            sample = self._pair(params, screen, 6)
            history.append((params, sample.get("speedup")))
            trials.append({"params": params, "screen": sample})
            self.save("screen")
        ranked = sorted(
            (t for t in trials if t["screen"].get("speedup")),
            key=lambda t: t["screen"]["speedup"],
            reverse=True,
        )
        eligible: list[Result] = []
        for trial in ranked[: self.plan["finalists"]]:
            repeat = self._pair(trial["params"], screen, self.plan["pairs"])
            trial["repeat"] = repeat
            if repeat.get("speedup"):
                trial["score"] = math.sqrt(repeat["speedup"] * trial["screen"]["speedup"])
                eligible.append(trial)
            self.save("repeat")
        return max(eligible, key=lambda t: t["score"]) if eligible else None

    def run(self) -> None:
        control = self._pair(self.space.baseline, self.plan["screen"], self.plan["pairs"])
        self.data["control"] = control
        if control.get("verdict") != "inconclusive":
            msg = control.get("error") or "baseline vs itself did not pass the control"
            raise ValueError(msg)
        self.save("screen")
        choice = self._select()
        if choice is None:
            msg = "no eligible finalist with repeatable correct output"
            raise ValueError(msg)
        params = choice["params"]
        self.data["selected"] = params
        checks = self.data["checks"]
        self.save("confirm")
        for _ in range(_REPEATS):
            check = self._pair(params, self.plan["holdout"], self.plan["pairs"])
            checks.append(check)
            self.save("confirm")
            if not check.get("speedup"):
                self.data["status"] = "rejected"
                return
        if self.plan["audit"]:
            self.save("audit")
            audit = self._pair(params, self.plan["audit"], 0)
            self.data["audit"] = audit
            if audit.get("verdict") != "matched":
                self.data["status"] = "rejected"
                return
        self.save("diagnose")
        self._diagnose(self.space.baseline, "baseline")
        self._diagnose(params, "candidate")
        confirmed = all(row["verdict"] == "faster" for row in checks)
        audit_ok = "audit" not in self.data or self.data["audit"]["speedup"] > _MARGIN
        self.data["status"] = "confirmed" if confirmed and audit_ok else "unconfirmed"
        self.data["speedup"] = statistics.median(row["speedup"] for row in checks)


def search_cpu(
    plan_file: str, out_dir: str, *, progress: Callable[[Result], None] | None = None
) -> Result:
    """Tune a trusted JSON plan from the current directory. Use an unused output directory.

    The first options form the baseline. Probe neighbors on screen data, repeat the best,
    freeze one finalist, then verify it three times on separate holdout inputs. Optional
    audit runs the full dataset in both orders. Read status, checks and diagnosis before
    recommending a change. Only confirmed clears every gate. Subscribe to MCP progress
    or call explain_result on out_dir/search.json to check progress.
    The search only runs commands declared by the plan. No shell or automatic deployment.
    """
    try:
        plan, space = _plan(Path(plan_file))
        cpu = cpu_info(plan["core"])
        if "error" in cpu:
            return cpu
        path = Path(out_dir).resolve()
        path.mkdir(parents=True, exist_ok=False)
        data: Result = {
            "schema": 1,
            "plan": plan,
            "cpu": cpu,
            "baseline": space.baseline,
            "cwd": str(Path.cwd()),
            "started": datetime.now(UTC).isoformat(),
            "status": "running",
            "trials": [],
            "checks": [],
            "diagnostics": {},
        }
        engine = _Search(plan, space, path, cpu["core"], data, progress)
        engine.save("control")
        try:
            engine.run()
        except (ValueError, OSError) as exc:
            data.update(status="error", error=str(exc))
        engine.save("finished")
    except (ValueError, KeyError, TypeError, OSError) as exc:
        return {"error": str(exc)}
    return {
        **summarize_search(data),
        "report": str(path / "report.html"),
        "results": str(path / "search.json"),
    }
