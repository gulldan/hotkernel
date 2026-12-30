"""The hotkernel command: the MCP server over stdio, or one tool as a subcommand."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import TYPE_CHECKING, Any, get_args

from hotkernel import __version__, server
from hotkernel.cpu.host import cpu_info
from hotkernel.cpu.profile import profile_cpu, render_profile_summary
from hotkernel.cpu.report import report_cpu
from hotkernel.cpu.search import search_cpu
from hotkernel.cpu.summary import render_search_summary, render_verify_summary
from hotkernel.cpu.verify import verify_cpu
from hotkernel.device.arch import MODEL_PRECISIONS
from hotkernel.device.calibration import calibrate
from hotkernel.explain import explain_result
from hotkernel.hub.compare import compare_hub
from hotkernel.models.analyze import analyze_model
from hotkernel.models.optimize import optimize_model
from hotkernel.models.summary import render_summary
from hotkernel.profiling.insights import Order, View, inspect_nsight
from hotkernel.profiling.transfers import memory_transfers
from hotkernel.report import check_output, render_report, report_results
from hotkernel.retrieval import optimize_retrieval
from hotkernel.runtime.process import DEFAULT_TIMEOUT
from hotkernel.serving import analyze_serving, optimize_serving
from hotkernel.serving.plan import ENGINES, EXPERIMENTS, QUEUE_POLICIES, REPLAY_MODES
from hotkernel.suggestions import Variant, suggest_optimizations
from hotkernel.targets.scaffold import new_target
from hotkernel.tensorrt.trtexec import profile_tensorrt
from hotkernel.terminal import render_terminal

if TYPE_CHECKING:
    from collections.abc import Callable


def new_parser() -> argparse.ArgumentParser:
    """Build the `hotkernel new` argument parser."""
    p = argparse.ArgumentParser(
        prog="hotkernel new",
        description="Scaffold a hotkernel target from your "
        "own PyTorch function: baseline, blank candidate and the vendored contract.",
    )
    p.add_argument("target", help="target name, e.g. gelu (lowercase letters, digits, _)")
    p.add_argument(
        "--from",
        dest="from_",
        required=True,
        metavar="MODULE:FUNCTION",
        help="the function to speed up: torch.nn.functional:gelu or ./mykernels.py:fused",
    )
    p.add_argument("--shape", required=True, help="shape of the primary input x, e.g. 4096x8192")
    p.add_argument("--dtype", default="bf16", help="bf16 (default), fp16, fp32, fp64")
    p.add_argument(
        "--extra",
        nargs="*",
        default=[],
        metavar="NAME:SHAPE",
        help="more inputs in call order, e.g. w:8192 b:8192 (random, same dtype)",
    )
    p.add_argument(
        "--rotate",
        nargs="*",
        default=None,
        metavar="NAME",
        help="inputs that stream through memory and get K copies (default: x)",
    )
    p.add_argument(
        "--out", dest="out_dir", default=".", help="directory for the generated files (default: .)"
    )
    p.add_argument("--flops", type=int, default=None, help="nominal flops per call for roofline()")
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rtol", type=float, default=None, help="override the dtype default")
    p.add_argument("--atol", type=float, default=None, help="override the dtype default")
    p.add_argument(
        "--exact",
        action="store_true",
        help="require bit-for-bit equality with the reference (tolerances unused)",
    )
    p.add_argument(
        "--reference",
        default=None,
        metavar="MODULE:FUNCTION",
        help="a different function to run in fp32 as the reference (default: the "
        "baseline itself); for baselines that cannot run in fp32",
    )
    p.add_argument(
        "--derive",
        default=None,
        metavar="MODULE:FUNCTION",
        help="a function from the dict of raw random inputs (the shapes) to the dict of "
        "inputs the call takes, in call order (a quantizer, a packed layout); needs "
        "--inputs and --reference",
    )
    p.add_argument(
        "--inputs",
        default=None,
        metavar="A,B,C",
        help="the names --derive returns, in call order; the candidate's signature",
    )
    p.add_argument(
        "--min-bytes",
        dest="min_bytes",
        type=int,
        default=None,
        metavar="N",
        help="bytes one call must move, reads plus output (with --derive: one weight layout, "
        "not every layout derive returns); the rotation K is sized from it",
    )
    p.add_argument("--force", action="store_true", help="overwrite existing files")
    return p


def _output_options(
    parser: argparse.ArgumentParser, renderer: Callable[[dict[str, Any]], str] | None = None
) -> None:
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--visual", action="store_true", default=None, help="Show terminal charts.")
    group.add_argument("--json", dest="visual", action="store_false", help="Always print JSON.")
    if renderer:
        group.add_argument(
            "--summary", action="store_const", const=renderer, help="Print a text report."
        )


def _html_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--html", metavar="PATH", help="Also create a standalone .html file.")


def _cpu_commands(
    command: Callable[[str, Callable[..., dict[str, Any]], str], argparse.ArgumentParser],
) -> None:
    search = command("cpu-search", search_cpu, "Tune a trusted CPU plan and confirm one finalist.")
    search.add_argument("plan_file", help="JSON plan. Commands run in the current directory.")
    search.add_argument("--out-dir", required=True, help="Unused directory for JSON and HTML.")
    info = command("cpu-info", cpu_info, "List CPU capabilities, affinity and SMT siblings.")
    profile = command("cpu-profile", profile_cpu, "Find CPU hotspots with Linux perf.")
    profile.add_argument("command", help="Quoted command and arguments, no shell.")
    profile.add_argument("--top", type=int, default=10)
    verify = command("cpu-verify", verify_cpu, "Time two commands and check their full stdout.")
    verify.add_argument("baseline", help="Quoted baseline command, no shell.")
    verify.add_argument("candidate", help="Quoted candidate command, no shell.")
    verify.add_argument("-n", type=int, default=16, help="Measured pairs (6 to 1000).")
    verify.add_argument("--warmup", type=int, default=2, help="Untimed pairs.")
    _output_options(search, render_search_summary)
    _output_options(profile, render_profile_summary)
    _output_options(verify, render_verify_summary)
    for tool_parser in (info, profile, verify):
        tool_parser.add_argument("--core", type=int, help="Logical CPU (default: first allowed).")
    for tool_parser in (profile, verify):
        _html_option(tool_parser)
        tool_parser.add_argument("--timeout", type=int, default=60, help="Seconds per process.")


def _nsight_command(
    command: Callable[[str, Callable[..., dict[str, Any]], str], argparse.ArgumentParser],
) -> None:
    nsight = command("nsight", inspect_nsight, "Query Nsight profiles without running workloads.")
    nsight.add_argument("result_file", help="CSV, SQLite, Nsight report or profile JSON.")
    nsight.add_argument("--view", choices=get_args(View), default="summary")
    nsight.add_argument("--baseline-file", help="Compare with a profile from the same tool.")
    nsight.add_argument("--kernel", default="", help="Name substring for kernels or instructions.")
    nsight.add_argument("--order-by", choices=get_args(Order), default="time")
    nsight.add_argument("--offset", type=int, default=0)
    nsight.add_argument("--limit", type=int, default=5, help="Rows per page (1 to 100).")
    nsight.add_argument(
        "--reduction-pct",
        type=float,
        help="What-if reduction of one time interval (opportunities view).",
    )
    _window_options(nsight)
    _output_options(nsight, lambda r: r["summary"])


def _window_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--device", type=int, default=0, help="Device index in a Systems timeline.")
    parser.add_argument("--start-us", type=float, help="From the first recorded device event.")
    parser.add_argument("--end-us", type=float, help="Exclusive end of the window.")


def _model_commands(
    command: Callable[[str, Callable[..., dict[str, Any]], str], argparse.ArgumentParser],
) -> None:
    analyze = command("analyze", analyze_model, "Measure and profile a warmed PyTorch model.")
    analyze.add_argument("script", help="Python file exporting prepare_profile().")
    analyze.add_argument("-n", type=int, default=20, help="Number of measured calls.")
    analyze.add_argument("--top", type=int, default=10, help="Rows per profile table.")
    analyze.add_argument("--try-compile", action="store_true", help="Benchmark torch.compile.")
    _output_options(analyze, render_summary)
    _html_option(analyze)
    parser = command(
        "optimize", optimize_model, "Compare model variants and validate on held-out data."
    )
    parser.add_argument("script", help="Trusted Python file exporting prepare_optimization().")
    parser.add_argument(
        "--precisions",
        nargs="+",
        metavar="NAME",
        help=f"Override adapter or GPU defaults with a list from {', '.join(MODEL_PRECISIONS)}.",
    )
    parser.add_argument(
        "--max-loss",
        type=float,
        default=0.0,
        help="Allowed drop per metric, 0 to 1 (default 0). For one percentage point, pass 0.01.",
    )
    parser.add_argument(
        "--min-agreement",
        type=float,
        default=0.0,
        help="Minimum agreement with the reference on both sets, 0 to 1.",
    )
    parser.add_argument("--cwd", help="Working directory for the model script.")
    parser.add_argument(
        "--timeout", type=int, default=DEFAULT_TIMEOUT, help="Worker timeout in seconds."
    )
    parser.add_argument("--save", metavar="PATH", help="Save the result to a fresh .json file.")
    _output_options(parser, lambda result: result["summary"])
    _html_option(parser)
    parser.add_argument(
        "--args", nargs=argparse.REMAINDER, help="Pass all remaining arguments to the model script."
    )


def _serving_command(
    command: Callable[[str, Callable[..., dict[str, Any]], str], argparse.ArgumentParser],
) -> None:
    audit = command(
        "analyze-serving",
        analyze_serving,
        "Inspect prefix reuse and traces from any local runtime.",
    )
    audit.add_argument("workload", help="Tokenized request JSON.")
    audit.add_argument("--captures", nargs="+", help="Compatible local capture JSON files.")
    audit.add_argument("--block-sizes", type=int, nargs="+", help="Block sizes in tokens.")
    audit.add_argument("--save", metavar="PATH", help="Save to a fresh .json file.")
    _output_options(audit, lambda result: result["summary"])
    _html_option(audit)
    parser = command(
        "optimize-serving", optimize_serving, "Tune local vLLM or SGLang on matched requests."
    )
    for action in (audit, parser):
        action.add_argument(
            "--max-ttft-ms", type=float, help="First-token latency limit for goodput."
        )
        action.add_argument(
            "--max-response-ms", type=float, help="Full response latency limit for goodput."
        )
        action.add_argument(
            "--by-category",
            action="store_true",
            help="Report public task labels, timings and agreement.",
        )
    _engine_options(parser, "JSON file with tokenized warmup and measured requests.")
    parser.add_argument(
        "--experiment",
        choices=EXPERIMENTS,
        default="tune",
        help=(
            "Use adaptive for GPU trials, decode for priority and drafts, full_vocab to keep "
            "all output scores in BF16, draft for verified lookahead or nvfp4 to compare ranking "
            "with --engines vllm --replay invariant. Use "
            "nsight for profile-guided trials or scheduler for prefill budgets."
        ),
    )
    parser.add_argument(
        "--draft-head", help="Local .safetensors predictor for the draft experiment."
    )
    parser.add_argument(
        "--queue-policy",
        choices=QUEUE_POLICIES,
        default="default",
        help="Retest the best decoder or set the same queue for both draft trials.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Engine and Python hash seed.")
    parser.add_argument(
        "--min-speedup", type=float, default=1.03, help="Required requests/s ratio in every pass."
    )
    parser.add_argument(
        "--require-faster-ttft",
        action="store_true",
        help="Require first-token p95 below both baseline launches.",
    )

    retrieval = command(
        "optimize-retrieval",
        optimize_retrieval,
        "Tune context and passage counts for extractive QA.",
    )
    _engine_options(retrieval, "JSON file with labeled tune and check questions.")
    retrieval.set_defaults(concurrency=1, repeats=3, timeout=1200, replay="invariant")
    retrieval.add_argument("--context-sizes", nargs="+", type=int, help="Token limits to test.")
    retrieval.add_argument("--fragment-counts", nargs="+", type=int, help="Passage counts to test.")
    retrieval.add_argument("--output-tokens", type=int, default=64, help="Reserved answer length.")
    retrieval.add_argument("--reader", help="Optional local extractive QA model.")
    retrieval.add_argument("--reader-margin", type=float, help="Stop after a strong first passage.")


def _engine_options(parser: argparse.ArgumentParser, workload: str) -> None:
    parser.add_argument("model", help="Local model directory.")
    parser.add_argument("workload", help=workload)
    parser.add_argument(
        "--replay",
        choices=REPLAY_MODES,
        default="continuous",
        help="Refill slots, wait for fixed waves or request batch-invariant kernels.",
    )
    parser.add_argument(
        "--engines",
        nargs="+",
        choices=ENGINES,
        help="Engines to test, baseline first (default: vllm sglang).",
    )
    parser.add_argument("--concurrency", type=int, default=16, help="Maximum active requests.")
    parser.add_argument(
        "--sglang-backend", default="auto", help="SGLang attention backend (auto by default)."
    )
    parser.add_argument("--repeats", type=int, default=2, help="Measured passes per trial.")
    parser.add_argument("--max-model-len", type=int, default=4096, help="Context limit in tokens.")
    parser.add_argument(
        "--memory-fraction",
        type=float,
        default=0.23,
        help="SGLang and automatic vLLM memory fraction.",
    )
    parser.add_argument(
        "--sglang-memory-fraction",
        type=float,
        help="Override only the SGLang static memory fraction.",
    )
    cache = parser.add_mutually_exclusive_group()
    cache.add_argument("--kv-cache-mib", type=int, default=1024, help="Fixed vLLM KV cache in MiB.")
    cache.add_argument(
        "--auto-kv-cache",
        action="store_const",
        dest="kv_cache_mib",
        const=None,
        help="Let vLLM size its KV cache from the memory fraction.",
    )
    parser.add_argument(
        "--timeout", type=int, default=DEFAULT_TIMEOUT, help="Seconds per worker trial."
    )
    parser.add_argument("--save", metavar="PATH", help="Save the result to a fresh .json file.")
    parser.add_argument(
        "--evidence-dir",
        metavar="PATH",
        help="Keep raw output tokens in a fresh private directory.",
    )
    _output_options(parser, lambda result: result["summary"])
    _html_option(parser)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hotkernel", description="With no command, start the MCP server (stdio)."
    )
    parser.add_argument("-V", "--version", action="version", version=f"hotkernel {__version__}")
    parser.add_argument(
        "--offline", action="store_true", help="Disable Hub integration in the CLI or MCP server."
    )
    parser.add_argument(
        "--reports-only", action="store_true", help="Serve only MCP queries on existing results."
    )
    commands = parser.add_subparsers(metavar="command")
    commands.add_parser(
        "new", parents=[new_parser()], add_help=False, help="Scaffold a target from your function."
    ).set_defaults(tool=new_target)

    def command(
        name: str, tool: Callable[..., dict[str, Any]], text: str
    ) -> argparse.ArgumentParser:
        sub = commands.add_parser(name, help=text, description=text)
        sub.set_defaults(tool=tool)
        return sub

    _cpu_commands(command)
    combined = command(
        "report", report_results, "Create offline HTML from JSON or Nsight profiles."
    )
    _window_options(combined)
    combined.add_argument(
        "--include-source",
        action="store_true",
        help="Read instruction samples from native Compute captures.",
    )
    searches = command(
        "cpu-report", report_cpu, "Compare CPU searches in a self-contained HTML file."
    )
    for report in (combined, searches):
        report.add_argument("results", nargs="+", help="One or more saved measurements.")
        report.add_argument("--output", required=True, help="Unused HTML path.")
        _output_options(report)
    explain = command(
        "explain", explain_result, "Explain saved results without rerunning any workload."
    )
    explain.add_argument(
        "result_file", help="CPU or model JSON, Nsight CSV, SQLite or native report."
    )
    _output_options(explain, lambda result: result["summary"])
    suggest = command(
        "suggest",
        suggest_optimizations,
        "Choose experiments from a saved profile or serving result.",
    )
    suggest.add_argument("result_file", help="Model or serving result, or Nsight capture.")
    suggest.add_argument("--configuration", help="Exact name of a measured serving configuration.")
    suggest.add_argument("--variant", choices=get_args(Variant), default="auto")
    suggest.add_argument("--limit", type=int, default=3)
    _output_options(suggest, lambda result: result["summary"])
    _nsight_command(command)
    hub = command("hub", compare_hub, "Compare pinned Hub kernels with a HotKernel target.")
    hub.add_argument("baseline")
    hub.add_argument("--operation", help="Defaults to the name of the baseline target.")
    hub.add_argument("-n", type=int, default=5, help="Number of measured pairs per candidate.")
    hub.add_argument("--warmup", type=int, default=1, help="Warmup pairs per candidate.")
    _model_commands(command)
    _serving_command(command)
    trt = command("tensorrt", profile_tensorrt, "Profile an engine or read trtexec exports.")
    trt.add_argument("engine", nargs="?", default="")
    trt.add_argument("--shapes", default="", help="trtexec input shapes, e.g. input:1x3x224x224")
    trt.add_argument("--load-inputs", default="", help="trtexec input files, e.g. input:pixels.bin")
    trt.add_argument("-n", type=int, default=40, help="Minimum number of timed inferences")
    trt.add_argument("--top", type=int, default=10)
    trt.add_argument("--times", dest="times_file", default="", help="Saved --exportTimes JSON")
    trt.add_argument("--layers", dest="layers_file", default="", help="Saved --exportProfile JSON")
    trt.add_argument("--out-dir", default="results/profiles")
    transfers = command(
        "transfers", memory_transfers, "Read CUDA copy volumes and times by direction."
    )
    transfers.add_argument("sqlite_file", help="Nsight Systems SQLite export")
    cal = command(
        "calibrate",
        calibrate,
        "Measure read, write and copy bandwidth and GEMM TFLOPS on this GPU and cache them.",
    )
    cal.add_argument("--force", action="store_true", help="Measure again despite a cached result.")
    return parser


def _run(tool: Callable[..., dict[str, Any]], options: dict[str, Any]) -> dict[str, Any]:
    html = options.pop("html", None)
    if html is not None and (error := check_output(html)) is not None:
        return {"error": error}
    result = tool(**options)
    if html and ("error" not in result or "event" in result or "pairs_requested" in result):
        report = render_report([result], html)
        if "report" in report:
            result["report"] = report["report"]
        else:
            result.setdefault("error", report["error"])
    return result


def main() -> None:
    """Start the MCP server over stdio or dispatch a HotKernel CLI subcommand."""
    parser = _parser()
    options = vars(parser.parse_args())
    reports_only = options.pop("reports_only")
    if reports_only and "tool" in options:
        parser.error("--reports-only starts the MCP server. Omit the CLI command.")
    if options.pop("offline") or reports_only:
        os.environ["HOTKERNEL_OFFLINE"] = "1"
    tool = options.pop("tool", None)
    summary = options.pop("summary", False)
    if tool is None:
        service = server.reports_server() if reports_only else server.mcp
        service.run()
        return
    visual = options.pop("visual", False)
    tty = sys.stdout.isatty()
    result = _run(tool, options)
    if summary and ("error" not in result or "diagnosis" in result):
        output = summary(result)
        if (error := result.get("error")) and error not in output:
            output += f"\n! Error  {error}"
    elif summary:
        output = result["error"]
    elif visual or (visual is None and tty):
        color = tty and "NO_COLOR" not in os.environ and os.environ.get("TERM") != "dumb"
        output = render_terminal(result, color=color)
    else:
        output = json.dumps(result, indent=2)
    print(output)  # noqa: T201 -- CLI output
    failed = "error" in result or result.get("status") in {"unavailable", "rejected"}
    sys.exit(int(failed or result.get("verdict") in {"incorrect", "invalid"}))


if __name__ == "__main__":
    main()
