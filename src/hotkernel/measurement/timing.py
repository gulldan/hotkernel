"""Time contract scripts: bench() runs one n times, verify() runs a baseline and a candidate."""

from __future__ import annotations

import hashlib
import math
import os
import time
from pathlib import Path
from typing import Any

from hotkernel.device import calibration, info
from hotkernel.measurement import verdict
from hotkernel.runtime import interpreter, parsing, process
from hotkernel.targets import scaffold

# What roofline() takes from a target's JSON line; min_bytes is its `bytes`.
_ROOFLINE_INPUTS = ("min_bytes", "read_bytes", "write_bytes", "flops")


def bench(  # noqa: PLR0913 -- each parameter is an MCP tool argument
    script: str,
    *,
    n: int = 5,
    args: list[str] | None = None,
    cwd: str | None = None,
    timeout: int = process.DEFAULT_TIMEOUT,
    warmup: int = 1,
) -> dict[str, Any]:
    """Run a Python script n times in the user's interpreter and aggregate its timing.

    Contract: the script prints one JSON line to stdout containing at least {"ms": <float>}
    and optionally {"ok": <bool>} for a correctness check. A run that prints ok=false counts as
    a sample (all_ok is then false); a run without the JSON line is an error. Returns mean/sample
    std/min over the n timed runs plus every raw sample, so a LEADERBOARD row can cite n and seed,
    and the achieved TFLOPS at the mean when the JSON line states its "flops".
    With "min_bytes", effective_gbs = min_bytes / mean and, once calibrate() ran on the card,
    share_of_measured_gbs: its share of measured_gbs, the measured rate for the line's read_bytes
    and write_bytes (the copy rate without them). gpu_state: throttled, the clock event counter
    growth, clocks, power and temperature before and after the runs, and other GPU processes.
    """
    if n < 1 or warmup < 0:
        return {"error": "Use n >= 1 and warmup >= 0"}
    py = interpreter.python_or_error()
    if isinstance(py, dict):
        return py
    cmd = [py, script, *(args or [])]
    runs = []
    with process.gpu_lock():
        before = info.gpu_readings()
        for i in range(warmup + n):
            r = _run_target(cmd, cwd, timeout)
            if "error" in r:
                return {
                    "error": f"script failed on run {i}: {r['error']}",
                    "cmd": cmd,
                    "detail": {k: v for k, v in r.items() if k != "error"},
                }
            if i >= warmup:
                runs.append(r)
        after = info.gpu_readings()
    raw = [r["json"] for r in runs]
    summary = verdict.stats([r["ms"] for r in runs])
    if raw[0].get("flops"):
        summary["tflops"] = verdict.tflops(raw[0]["flops"], summary["mean_ms"])
    measured_gbs = calibration.measured_gbs(info.pick(after, raw[0]), raw[0])
    summary.update(verdict.bandwidth(raw[0].get("min_bytes"), summary["mean_ms"], measured_gbs))
    return {
        "cmd": cmd,
        "warmup": warmup,
        **summary,
        "all_ok": all(r["ok"] for r in runs),
        "samples": raw,
        "roofline_inputs": {k: raw[0][k] for k in _ROOFLINE_INPUTS if k in raw[0]},
        "measured_gbs": measured_gbs,
        "gpu_state": info.gpu_state(before, after, raw[0]),
    }


def _run_target(
    cmd: list[str], cwd: str | None, timeout: int, env: dict[str, str] | None = None
) -> dict[str, Any]:
    """Run a contract script once.

    A JSON line with ok=false and a non-zero exit is a valid 'incorrect' result, not a crash.
    No JSON line, a time that is not a positive finite number, an ok that is not a boolean, or
    a non-zero exit after ok=true (the script broke after its measurement) is an error.
    """
    r = process.run_gpu(cmd, cwd=cwd, timeout=timeout, env=env)
    if "error" in r:
        return r
    j = parsing.last_json_line(r["stdout"]) or {}
    ms, ok = j.get("ms"), j.get("ok", True)
    problem = None
    if isinstance(ms, bool) or not isinstance(ms, int | float) or not 0 < ms < math.inf:
        problem = "without a JSON line carrying a positive finite 'ms'"
    elif not isinstance(ok, bool):
        problem = f"with ok={ok!r}, which is neither true nor false"
    elif ok and r["returncode"] != 0:
        problem = "after printing ok=true: it failed after its measurement"
    if problem is not None:
        return {
            "error": f"script exited {r['returncode']} {problem}",
            "stdout_tail": r["stdout"][-2000:],
            "stderr_tail": r["stderr"][-2000:],
        }
    return {"ms": float(j["ms"]), "ok": ok, "json": j, "wall_s": r["wall_s"]}


def _contract_mismatch(b_json: dict[str, Any], lines: list[dict[str, Any]]) -> list[str]:
    """Return what any timed run reports differently from the baseline's first run.

    The baseline's contract_fields name what a candidate must leave alone: inputs, iteration
    count, seed, correctness bar and timing protocol (a candidate timed under an older protocol,
    or checked with looser tolerances, is not comparable, whatever its number says). The GPU
    is compared where a line names it.
    """
    mismatch: list[str] = [
        k
        for k in b_json.get("contract_fields", [])
        if any(line.get(k) != b_json.get(k) for line in lines)
    ]
    mismatch.extend(
        k
        for k in ("gpu", "sm", "gpu_uuid")
        if any(k in b_json and k in line and line[k] != b_json[k] for line in lines)
    )
    return mismatch


def _sources(cwd: str | None, scripts: dict[str, str]) -> dict[str, Any]:
    """Return each script's path and the SHA-256 of the file verify() is about to run."""
    sources: dict[str, Any] = {}
    for side, script in scripts.items():
        path = (Path(cwd or Path.cwd()) / script).resolve()
        try:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError as e:
            return {"error": f"cannot read the {side} script {path}: {e}"}
        sources[side] = {"path": str(path), "sha256": digest}
    return sources


def _side_metrics(
    out: dict[str, Any],
    runs: dict[str, list[dict[str, Any]]],
    b_json: dict[str, Any],
    measured_gbs: float | None,
) -> None:
    """Add each side's launch_bound, achieved TFLOPS and effective bandwidth to out."""
    for side, rs in runs.items():
        out[side]["launch_bound"] = any(r["json"].get("launch_bound") for r in rs)
    if b_json.get("flops"):  # the target's flops per call, the same for both scripts
        for side in ("baseline", "candidate"):
            out[side]["tflops"] = verdict.tflops(b_json["flops"], out[side]["mean_ms"])
    for side in ("baseline", "candidate"):
        out[side].update(
            verdict.bandwidth(b_json.get("min_bytes"), out[side]["mean_ms"], measured_gbs)
        )


def verify(  # noqa: PLR0913 -- each parameter is an MCP tool argument
    candidate: str,
    baseline: str,
    *,
    n: int = 7,
    warmup: int = 2,
    args: list[str] | None = None,
    cwd: str | None = None,
    timeout: int = process.DEFAULT_TIMEOUT,
) -> dict[str, Any]:
    """Decide whether a candidate script beats the baseline script.

    Both follow the bench contract (print one JSON line with "ms" and "ok"). Runs them
    interleaved (baseline, candidate, baseline, candidate, ...) warmup+n times each, back to
    back on the same card, discards the warmup pairs, and returns mean/std/min for both plus a
    verdict:
    'faster' or 'slower' when |mean_b - mean_c| > 2*sqrt(std_b^2/n + std_c^2/n),
    'inconclusive' otherwise, 'incorrect' if the candidate printed ok=false in any run (then no
    speedup is reported), 'invalid' if any timed run of either script disagrees with the
    baseline's first on a field its contract_fields name (target, shapes, rotation,
    derive/inputs, dtype, iters, seed, rtol/atol, exact, cases, reference, protocol/timing) or
    on the GPU, if either printed stream_escape (work off the timed stream), or the baseline
    fails its own check. A run that exits non-zero after ok=true, or prints a time that is not
    a positive number, is an error, not a sample. Each side's launch_bound says whether any of
    its runs had per-call times more than 10% above its back-to-back batch time. Needs n >= 2.
    Both run with the baseline's directory first on PYTHONPATH, so a candidate anywhere can
    import the baseline's module. Also records gpu, driver, power limit, timestamp and the
    exact commands, sources (each script's path and SHA-256, from which record() saves the
    candidate), and each side's achieved TFLOPS at its mean when the baseline states its
    "flops", effective_gbs and share_of_measured_gbs when it states "min_bytes", and gpu_state
    over all the runs, as bench() reports them. Pass the result to record().
    """
    if n < verdict.MIN_RUNS or warmup < 0:
        return {"error": f"Use n >= {verdict.MIN_RUNS} and warmup >= 0"}
    py = interpreter.python_or_error()
    if isinstance(py, dict):
        return py
    sources = _sources(cwd, {"baseline": baseline, "candidate": candidate})
    if "error" in sources:
        return sources
    b_cmd = [py, baseline, *(args or [])]
    c_cmd = [py, candidate, *(args or [])]
    base_dir = str(Path(sources["baseline"]["path"]).parent)
    user_path = os.environ.get("PYTHONPATH", "")
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([base_dir, user_path] if user_path else [base_dir]),
    }
    t0 = time.perf_counter()
    runs: dict[str, list[dict[str, Any]]] = {"baseline": [], "candidate": []}
    with process.gpu_lock():
        before = info.gpu_readings()
        for i in range(warmup + n):
            for label, cmd in (("baseline", b_cmd), ("candidate", c_cmd)):
                r = _run_target(cmd, cwd, timeout, env)
                if "error" in r:
                    return {
                        "error": f"{label} failed on run {i}: {r['error']}",
                        "cmd": cmd,
                        "detail": {k: v for k, v in r.items() if k != "error"},
                    }
                if i >= warmup:
                    runs[label].append(r)
        b_json, c_json = runs["baseline"][0]["json"], runs["candidate"][0]["json"]
        smi = info.nvidia_smi_state(b_json.get("gpu"), b_json.get("gpu_uuid"))
        after = info.gpu_readings()
    if "protocol" in b_json and "contract_fields" not in b_json:
        return {
            "error": "the baseline's _hotkernel_contract.py comes from an older hotkernel and "
            "does not name its contract_fields, so verify() cannot hold the candidate to them. "
            f"Copy {scaffold.CONTRACT_TEMPLATE} over it and run again"
        }
    mismatch = _contract_mismatch(b_json, [r["json"] for rs in runs.values() for r in rs])
    out = verdict.decide(
        [r["ms"] for r in runs["baseline"]],
        [r["ms"] for r in runs["candidate"]],
        [r["ok"] for r in runs["baseline"]],
        [r["ok"] for r in runs["candidate"]],
        mismatch,
        [side for side, rs in runs.items() if any(r["json"].get("stream_escape") for r in rs)],
    )
    measured_gbs = calibration.measured_gbs(info.pick(after, b_json), b_json)
    _side_metrics(out, runs, b_json, measured_gbs)
    out.update(
        {
            "n": n,
            "warmup": warmup,
            "order": "interleaved baseline/candidate",
            "cmds": {"baseline": b_cmd, "candidate": c_cmd},
            "cwd": cwd,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "wall_s": round(time.perf_counter() - t0, 1),
            "sources": sources,
            "contract": {k: b_json.get(k) for k in b_json.get("contract_fields", [])},
            "rotation": {
                k: b_json[k] for k in ("rotation_k", "rotation_bytes", "l2_bytes") if k in b_json
            },
            # What to pass to roofline(): the target's own traffic floor and nominal flop count.
            "roofline_inputs": {k: b_json[k] for k in _ROOFLINE_INPUTS if k in b_json},
            "measured_gbs": measured_gbs,
            "gpu_state": info.gpu_state(before, after, b_json),
            "candidate_extra": {
                k: v for k, v in c_json.items() if k not in b_json and k not in ("ms", "ok")
            },
            "note": "speedup = this call's baseline mean / candidate mean and moves with the "
            "baseline's run-to-run noise (a few %); to rank hypotheses against each other "
            "compare candidate mean_ms, which is what record() uses for keep",
            **smi,
            **{k: b_json[k] for k in ("sm", "gpu_uuid", "torch") if k in b_json},
        }
    )
    return out
