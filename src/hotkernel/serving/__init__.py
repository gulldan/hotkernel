"""Tune local vLLM and SGLang deployments with exact-response gates."""

from __future__ import annotations

import json
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

from hotkernel.results import INPUT_ERRORS, read_json
from hotkernel.runtime import process
from hotkernel.serving.plan import ENGINES, Search, read_workload
from hotkernel.serving.runner import Runner

if TYPE_CHECKING:
    from collections.abc import Callable

Result = dict[str, Any]


def serving_summary(result: Result) -> str:
    """Render a recommendation from checked metrics, ignoring saved display text."""
    selected = result["selected"]
    headline = f"Use {selected}" if selected else f"Keep {result['trials'][0]['name']}"
    lines = [
        headline,
        (
            f"{result['requests']} requests \N{MULTIPLICATION SIGN} {result['repeats']} passes · "
            f"Up to {result['concurrency']} in flight · BF16 · {result['gpu']}"
        ),
    ]
    for row in result["trials"]:
        if row["status"] == "failed":
            lines.append(f"{row['name']}  failed  {row['reason']}")
            continue
        m = row["metrics"]
        q = row["quality"]
        agreement = f"{q['matches']}/{q['total']} exact  " if row["status"] != "baseline" else ""
        lines.append(
            f"{row['name']}  {row['status']}  {m['requests_per_second']:.2f} requests/s  "
            f"{m['tokens_per_second']:.1f} tokens/s  {row['speedup']:.3f}\N{MULTIPLICATION SIGN}\n"
            f"  p95 {m['p95_ms']:.1f} ms  {agreement}"
            f"{q['repeatable']}/{q['prompts']} repeatable  "
            f"{m['limit_hits']}/{m['total']} at token limit"
        )
        if row["status"] != "baseline" and 0 < q.get("stable_prompts", 0) < q["prompts"]:
            lines.append(
                f"  {q['stable_matches']}/{q['stable_prompts']} stable prompts matched every pass"
            )
        if row["status"] == "rejected":
            lines.append(row["reason"])
    control = result["trials"][0]
    if control["quality"]["repeatable"] < result["requests"]:
        lines.append("Baseline outputs varied. Check task accuracy before switching.")
    if "recheck" in control:
        replay = control["recheck"]
        if "error" in replay:
            lines.append(f"Baseline recheck failed. {replay['error']}")
        else:
            m = replay["metrics"]
            lines.append(
                f"Baseline recheck  {m['requests_per_second']:.2f} requests/s  "
                f"p95 {m['p95_ms']:.1f} ms"
            )
    lines.append("Exact matches cover generated tokens up to the limit. No deployment changes.")
    return "\n".join(lines)


def _target(save: str | None) -> Path | None:
    if save is None:
        return None
    path = Path(save).expanduser()
    if path.suffix.lower() != ".json" or path.exists() or path.is_symlink():
        msg = "Choose an unused local .json output path."
        raise ValueError(msg)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def optimize_serving(  # noqa: PLR0913 -- explicit MCP fields
    model: str,
    workload: str,
    *,
    engines: list[str] | None = None,
    concurrency: int = 16,
    repeats: int = 2,
    max_model_len: int = 4096,
    memory_fraction: float = 0.23,
    kv_cache_mib: int | None = 1024,
    min_speedup: float = 1.03,
    timeout: int = 600,
    save: str | None = None,
    evidence_dir: str | None = None,
    progress: Callable[[str], None] | None = None,
) -> Result:
    """Tune local vLLM and SGLang using a trusted model directory and tokenized JSON.

    Supply eos, warm and queries. Each request has a distinct string id, prompt token
    list and positive limit. Set HOTKERNEL_VLLM_PYTHON and HOTKERNEL_SGLANG_PYTHON
    for isolated engine environments. The first engine is the baseline (default vllm).
    vLLM uses a fixed KV cache in MiB. Use kv_cache_mib=null for automatic sizing
    with memory_fraction. The fraction is not a hard cap on process memory.
    Try scheduling, chunking, fusion and CUDA Graph settings at fixed concurrency.
    Each trial runs greedy BF16 with alternate order, a timeout in seconds and no shared
    prefix cache. Require stable reference outputs, identical full responses, min_speedup
    in requests/s on every pass and no P95 regression. Recheck the baseline after a
    provisional win. Use only status=confirmed.
    Save compact local JSON for report_results. A fresh optional evidence_dir retains
    private token IDs, plans and logs. Nothing is deployed.
    """
    try:
        search = Search(
            tuple(ENGINES if engines is None else engines),
            concurrency,
            repeats,
            max_model_len,
            memory_fraction,
            min_speedup,
            timeout,
            kv_cache_mib,
        )
        path = Path(model).expanduser().resolve(strict=True)
        if not path.is_dir() or not (path / "config.json").is_file():
            return {"error": "Expected a trusted local model directory with config.json."}
        config = read_json(path / "config.json")
        text_config = config.get("text_config") or config
        data = read_workload(
            workload, max_model_len, concurrency, vocab_size=text_config.get("vocab_size")
        )
        output = _target(save)
        folder = Path(evidence_dir).expanduser().absolute() if evidence_dir is not None else None
        if folder is not None:
            folder.mkdir(mode=0o700, parents=True)
        with (
            nullcontext(str(folder)) if folder is not None else TemporaryDirectory() as directory,
            process.gpu_lock(),
        ):
            result = Runner(path, data, search, Path(directory), progress).run()
        if "error" in result:
            return result
        result["summary"] = serving_summary(result)
        if output is not None:
            with output.open("x", encoding="utf-8") as f:
                json.dump(result, f, allow_nan=False, indent=2)
                f.write("\n")
    except INPUT_ERRORS as exc:
        return {"error": f"Serving search failed. {exc}"}
    else:
        return result
