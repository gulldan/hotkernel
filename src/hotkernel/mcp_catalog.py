"""Public discovery metadata and the stable fields of each HotKernel result."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

from mcp.types import ToolAnnotations

from hotkernel import suggestions
from hotkernel.device.arch import BITS
from hotkernel.measurement import verdict
from hotkernel.profiling.insights import MAX_PAGE
from hotkernel.profiling.nsight import PROFILE_OPTIONS
from hotkernel.serving import plan

if TYPE_CHECKING:
    from mcp.server.mcpserver.tools import Tool

Schema = dict[str, Any]

_READ = ToolAnnotations(read_only_hint=True, idempotent_hint=True, open_world_hint=False)
_CREATE = ToolAnnotations(read_only_hint=False, destructive_hint=False, open_world_hint=False)
_WRITE = ToolAnnotations(read_only_hint=False, destructive_hint=True, open_world_hint=False)
_RUN = ToolAnnotations(read_only_hint=False, destructive_hint=True, open_world_hint=True)


class Entry(NamedTuple):
    """Keep the agent's choice, authority and expected evidence together."""

    title: str
    description: str
    annotations: ToolAnnotations
    fields: Schema
    optional: Schema | None = None


def _object(required: Schema, optional: Schema | None = None) -> Schema:
    fields = {**required, **(optional or {})}
    return {
        "type": "object",
        "properties": {
            key: kind if isinstance(kind, dict) else {"type": kind} for key, kind in fields.items()
        },
        "required": list(required),
    }


_REPORT = {"report": "string", "workloads": "integer"}
_SEARCH = {
    "kind": "string",
    "status": {"enum": ["confirmed", "keep_baseline"]},
    "selected": ["string", "null"],
    "trials": "array",
    "summary": "string",
}
_PHASES = _object(
    {
        "requests": "integer",
        "ttft_mean_ms": "number",
        "first_share": "number",
        "decode_mean_ms": "number",
        "decode_share": "number",
        "intervals": "integer",
        "measured_gaps": "integer",
    }
)
_ACCEPTANCE = _object(
    {
        "steps": {"type": "integer", "minimum": 1},
        "sampled_rows": {"type": "integer", "minimum": 1},
        "verified_slots": {"type": "integer", "minimum": 0},
        "accepted": {"type": "integer", "minimum": 0},
        "accepted_first": {"type": "integer", "minimum": 0},
        "accepted_pairs": {"type": "integer", "minimum": 0},
        "accepted_per_step": {"type": "number", "minimum": 0},
    }
)
_GPU_TRIAL = _object(
    {
        "name": "string",
        "prefill_budget": "integer",
        "projection": {"enum": ["engine", "dense", "grouped", "decode_only"]},
        "head": {"enum": ["bf16", "fp8_shortlist_bf16_rescore", "nvfp4_shortlist_bf16_rescore"]},
        "status": {"enum": ["baseline", "confirmed", "rejected", "failed"]},
    },
    {
        "qk_rope_fusion": ["boolean", "null"],
        "phases": _PHASES,
        "queue_policy": {"const": "tiered"},
        "packing": _object(
            {"layers": "integer", "shapes": "integer", "extra_bytes": "integer"},
            {
                "fused_swiglu_layers": {"type": "integer", "minimum": 1},
                "fused_swiglu_shapes": {"type": "integer", "minimum": 1},
                "grouped_attention_layers": {"type": "integer", "minimum": 1},
                "weight_prefetch": {"const": True},
                "draft_sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
            },
        ),
        "draft": _object(
            {
                "method": {"const": "suffix"},
                "max_tokens": {"enum": [1, 2]},
                "request_local": {"const": True},
            },
            {
                "lookahead_proposals": {"type": "integer", "minimum": 1},
                "acceptance": _ACCEPTANCE,
                "restart_acceptance": _ACCEPTANCE,
            },
        ),
    },
)
_SERVING_ARCHITECTURE = _object(
    {
        "device": _object(
            {
                "cuda": "boolean",
                "sm": "integer",
                "sms": "integer",
                "l2_bytes": "integer",
                "shared_bytes": "integer",
            }
        ),
        "priority": {"enum": ["prefill", "decode"]},
        "dense_supported": "boolean",
        "fp8_supported": "boolean",
        "trials": {"type": "array", "items": _GPU_TRIAL},
    }
)
_VERDICT = {
    "verdict": {"enum": ["faster", "slower", "inconclusive", "incorrect", "invalid"]},
    "speedup": ["number", "null"],
}
_ACTIONS = {
    "type": "array",
    "items": _object(dict.fromkeys(("title", "evidence", "change", "verify"), "string")),
}

CATALOG = {
    "explain_result": Entry(
        "Explain a result",
        "Read saved JSON or an Nsight capture. Start here for the finding and next measurement.",
        _READ,
        {"summary": "string"},
    ),
    "suggest_optimizations": Entry(
        "Rank experiments",
        "Rank changes for a saved serving, model or Nsight run with evidence and verification.",
        _READ,
        {"headline": "string", "actions": _ACTIONS, "summary": "string"},
    ),
    "inspect_nsight": Entry(
        "Inspect Nsight",
        "Query a saved capture. Page through kernels, gaps, counters or marked serving requests.",
        _READ,
        {"tool": {"enum": ["nsys", "ncu"]}, "source": "string", "summary": "string"},
        {
            "diagnosis": "object",
            "ranking": "array",
            "kernels": "array",
            "opportunities": "array",
            "timeline": "object",
            "requests": {
                "type": "array",
                "items": _object(
                    {
                        "trace_index": {"type": "integer", "minimum": 0},
                        "start_us": "number",
                        "first_us": "number",
                        "end_us": "number",
                        "ttft_us": {"type": "number", "minimum": 0},
                        "elapsed_us": {"type": "number", "exclusiveMinimum": 0},
                    }
                ),
                "maxItems": MAX_PAGE,
            },
            "request_stats": _object(
                {
                    "peak_active": "integer",
                    "ttft_p95_us": "number",
                    "elapsed_p95_us": "number",
                }
            ),
            "matched": "integer",
            "offset": "integer",
            "limit": "integer",
            "next_offset": ["integer", "null"],
        },
    ),
    "report_results": Entry(
        "Write an HTML report",
        "Render local results or Nsight captures to an unused .html path.",
        _CREATE,
        _REPORT,
    ),
    "cpu_info": Entry(
        "Inspect CPU",
        "List available Linux cores, instruction sets and profiling tools.",
        _READ,
        {"model": "string", "core": "integer", "allowed_cpus": "array"},
    ),
    "search_cpu": Entry(
        "Tune CPU settings",
        "Run a trusted command plan and confirm the finalist on held-out inputs in a fresh folder.",
        _RUN,
        {
            "status": {"enum": ["confirmed", "unconfirmed", "rejected"]},
            "checks": "array",
            "report": "string",
            "results": "string",
        },
    ),
    "report_cpu": Entry(
        "Write a CPU report",
        "Render saved CPU searches to an unused .html path.",
        _CREATE,
        _REPORT,
    ),
    "profile_cpu": Entry(
        "Profile CPU",
        "Sample a trusted Linux command with perf on one allowed core.",
        _RUN,
        {"event": "string", "diagnosis": "object"},
    ),
    "verify_cpu": Entry(
        "Verify CPU commands",
        "Time two pinned commands in pairs. Require identical, nonempty binary output.",
        _RUN,
        _VERDICT,
    ),
    "gpu_info": Entry(
        "Inspect GPU",
        "Read local NVIDIA devices, drivers, memory and hardware limits.",
        _READ,
        {"gpus": "array", "platform": "string"},
    ),
    "roofline": Entry(
        "Estimate GPU limits",
        "Estimate compute and memory limits from FLOPs and bytes. Supply gpu or arch offline.",
        _READ,
        {"dtype": "string", "sources": "object"},
    ),
    "calibrate": Entry(
        "Calibrate GPU",
        "Measure bandwidth and GEMM throughput on the active device. Update the local cache.",
        _WRITE,
        {"cached": "boolean", "calibration_file": "string"},
    ),
    "bench": Entry(
        "Benchmark a script",
        "Time a trusted GPU script that prints one JSON timing record per run.",
        _RUN,
        {"mean_ms": "number", "n": "integer", "all_ok": "boolean"},
    ),
    "torch_trace": Entry(
        "Trace PyTorch",
        "Run a script under torch.profiler. Use warm for prepared inputs without setup.",
        _RUN,
        {"kernels": "array", "note": "string"},
    ),
    "profile": Entry(
        "Capture Nsight",
        "Run trusted argv with nsys for a timeline or ncu for counters. Inspect the saved report.",
        _RUN,
        {"tool": "string", "report": "string", "top": "array"},
    ),
    "top_kernels": Entry(
        "Rank CUDA kernels",
        "Read the most expensive kernels from an Nsight CSV. Use auto to detect its format.",
        _READ,
        {"tool": "string", "kernels": "array"},
    ),
    "memory_transfers": Entry(
        "Measure CUDA copies",
        "Read copy volume and summed duration per GPU and direction from Systems SQLite.",
        _READ,
        {"sqlite_file": "string", "copies": "array"},
    ),
    "profile_tensorrt": Entry(
        "Profile TensorRT",
        "Run a trusted engine with trtexec or read paired timing and layer exports.",
        _RUN,
        {"samples": "integer", "timings": "object", "top_layers": "array"},
    ),
    "disasm": Entry(
        "Inspect GPU code",
        "Read PTX or SASS and resource usage from a binary or a cached kernel.",
        _READ,
        {"path": "string", "level": "string", "n_lines": "integer", "text": "string"},
    ),
    "verify": Entry(
        "Verify GPU scripts",
        "Interleave baseline and candidate. Check every run against the same accuracy contract.",
        _RUN,
        _VERDICT,
    ),
    "compare_hub": Entry(
        "Compare Hub kernels",
        "Download and execute pinned Hugging Face kernels against a local baseline.",
        _RUN,
        {"status": "string", "candidates": "array"},
    ),
    "analyze_model": Entry(
        "Profile a model",
        "Run a trusted prepare_profile() script. Check whole-model latency and CUDA hotspots.",
        _RUN,
        {"latency": "object", "diagnosis": "object"},
    ),
    "optimize_model": Entry(
        "Tune a model",
        "Run prepare_optimization(). Check held-out quality and optional exact agreement.",
        _RUN,
        _SEARCH,
    ),
    "analyze_serving": Entry(
        "Analyze LLM traffic",
        "Estimate prefix reuse or compare saved traces without a GPU. Optionally save JSON.",
        _CREATE,
        {**_SEARCH, "status": {"const": "observed"}},
    ),
    "optimize_retrieval": Entry(
        "Tune retrieval",
        "Compare context and passage counts on labeled questions, then recheck on held-out data.",
        _RUN,
        {**_SEARCH, "trials": "object"},
    ),
    "optimize_serving": Entry(
        "Tune LLM serving",
        "Replay vLLM or SGLang. Use decode for queues and drafts, full_vocab for BF16 scoring, "
        "or nsight to profile CUDA.",
        _RUN,
        _SEARCH,
        {"architecture": _SERVING_ARCHITECTURE, "require_faster_ttft": "boolean"},
    ),
    "record": Entry(
        "Record a verification",
        "Save a verify result and candidate copy. Rebuild the local leaderboard.",
        _WRITE,
        {"log": "string", "verdict": "string", "keep": "boolean", "leaderboard": "string"},
    ),
    "new_target": Entry(
        "Create a GPU target",
        "Write baseline, candidate and contract files. Use force only to replace existing files.",
        _WRITE,
        {"target": "string", "files": "object"},
    ),
}


def output_schema(entry: Entry) -> Schema:
    """Require the stable success fields or an explicit tool error, retaining extra evidence."""
    return {
        "type": "object",
        "anyOf": [
            _object(entry.fields, entry.optional),
            _object({"error": "string"}),
        ],
    }


def _serving_options(fields: Schema) -> None:
    fields["engines"].update(
        minItems=1,
        uniqueItems=True,
        items={"enum": list(plan.ENGINES)},
        description="Baseline engine first. Omit to compare both.",
    )
    fields["replay"]["enum"] = list(plan.REPLAY_MODES)
    fields["sglang_backend"]["enum"] = list(plan.SGLANG_BACKENDS)
    fields["repeats"].update(minimum=plan.MIN_REPEATS, maximum=plan.MAX_REPEATS)
    fields["concurrency"].update(minimum=1, maximum=plan.MAX_CONCURRENCY)
    fields["max_model_len"]["minimum"] = plan.MIN_CONTEXT
    fields["kv_cache_mib"]["minimum"] = 1
    for key in ("memory_fraction", "sglang_memory_fraction"):
        fields[key].update(exclusiveMinimum=0, exclusiveMaximum=1)
    if "experiment" in fields:
        fields["experiment"].update(
            enum=list(plan.EXPERIMENTS),
            description=(
                "For adaptive, decode, full_vocab, draft and nvfp4 use "
                "engines=['vllm'], replay='invariant'."
            ),
        )
        fields["draft_head"]["description"] = (
            "Optional local .safetensors predictor trained separately for this target. "
            "Only for experiment='draft'. Each proposal is verified by the target."
        )
        fields["queue_policy"].update(
            enum=list(plan.QUEUE_POLICIES),
            description=(
                "With decode or full_vocab, tiered adds one trial using prompt cost and "
                "submission order. With draft it applies to both trials. "
                "With require_faster_ttft, reject long-prompt "
                "regressions in that trial when a distinct long-input group exists."
            ),
        )
        fields["seed"].update(minimum=0, maximum=plan.TOKEN_MAX)
        fields["min_speedup"]["exclusiveMinimum"] = 1
        fields["require_faster_ttft"]["description"] = (
            "Require first-token p95 below both baseline launches, including on restart."
        )


def _common_inputs(name: str, fields: Schema) -> None:
    for key in ("n", "top", "timeout", "warmup", "offset", "device", "core"):
        if key in fields:
            fields[key]["minimum"] = int(key in ("n", "top", "timeout"))
    if "results" in fields:
        fields["results"]["minItems"] = 1
    if "save" in fields:
        fields["save"]["description"] = "Unused local .json path."
    if name in {"compare_hub", "verify", "analyze_model"}:
        fields["n"]["minimum"] = verdict.MIN_RUNS
    if name == "verify_cpu":
        fields["n"].update(minimum=verdict.MIN_INTERVAL_PAIRS, maximum=verdict.MAX_INTERVAL_PAIRS)


_OPTIONS = {
    "profile": PROFILE_OPTIONS,
    "top_kernels": {"tool": ("auto", "nsys", "ncu")},
    "roofline": {"dtype": tuple(BITS)},
    "disasm": {"level": ("ptx", "sass")},
}


def constrain_inputs(tool: Tool) -> None:
    """Add domain limits to the SDK schema generated from the real callable."""
    tool.parameters["additionalProperties"] = False
    fields = tool.parameters["properties"]
    _common_inputs(tool.name, fields)
    if tool.name in {"optimize_serving", "optimize_retrieval"}:
        _serving_options(fields)
    if tool.name == "optimize_serving":
        tool.parameters["allOf"] = [
            {
                "if": {
                    "required": ["draft_head"],
                    "properties": {"draft_head": {"type": "string"}},
                },
                "then": {
                    "required": ["experiment"],
                    "properties": {
                        "experiment": {"const": "draft"},
                        "draft_head": {"pattern": r"\.safetensors$"},
                    },
                },
            },
            {
                "if": {
                    "required": ["queue_policy"],
                    "properties": {"queue_policy": {"const": "tiered"}},
                },
                "then": {
                    "required": ["experiment"],
                    "properties": {"experiment": {"enum": [*plan.DECODE_EXPERIMENTS, "draft"]}},
                },
            },
        ]
        tool.parameters["if"] = {
            "required": ["experiment"],
            "properties": {"experiment": {"enum": list(plan.GPU_EXPERIMENTS)}},
        }
        tool.parameters["then"] = {
            "required": ["engines", "replay"],
            "properties": {
                "engines": {"const": ["vllm"]},
                "replay": {"const": "invariant"},
            },
        }
    if tool.name == "optimize_model":
        for key in ("max_loss", "min_agreement"):
            fields[key].update(minimum=0, maximum=1)
    if tool.name == "inspect_nsight":
        fields["limit"].update(minimum=1, maximum=MAX_PAGE)
        fields["reduction_pct"].update(minimum=0, maximum=100)
    if tool.name == "suggest_optimizations":
        fields["limit"].update(minimum=1, maximum=suggestions.MAX_ACTIONS)
    if tool.name == "profile":
        fields["cmd"].update(minItems=1, description="Executable and arguments, without a shell.")
    for key, choices in _OPTIONS.get(tool.name, {}).items():
        fields[key]["enum"] = list(choices)
