"""hotkernel MCP server.

Tools (all return JSON-serialisable dicts; errors come back as {"error": ...} so the agent
can read them instead of crashing):

  gpu_info      what card is in this machine, driver, memory, power limit, SM count, derived peaks
  roofline      ridge point for this card; optionally where a kernel sits given flops/bytes
  calibrate     measure copy bandwidth and GEMM TFLOPS on this card and cache them for roofline
  bench         run a script n times, collect the JSON timing line it prints, return mean/std/min
  torch_trace   run a script under torch.profiler, return the top CUDA kernels by GPU time
  analyze_model measure a prepared model, profile hotspots, and optionally try torch.compile
  profile_tensorrt measure an engine with trtexec or read its timing and layer exports
  profile       run a command under Nsight Systems or Nsight Compute, return a parsed report
  memory_transfers read CUDA copy volumes and times from a saved Nsight Systems SQLite export
  top_kernels   read a saved profile report and return the n heaviest kernels
  disasm        PTX/SASS for a cubin/ptx file or a Triton-cache kernel via cuobjdump/nvdisasm
  verify        baseline vs candidate, interleaved, n runs each: speedup + verdict
                (faster / slower / inconclusive / incorrect / invalid)
  compare_hub   benchmark pinned Hugging Face kernels and compare their warmed CUDA traces
  record        write a verify result to results/<target>/ and append the LEADERBOARD row
  new_target    scaffold baseline + blank candidate + vendored contract from the user's function

Design rules:
  * hotkernel's own environment stays light (no torch). Anything that needs the user's
    PyTorch/Triton runs in the user's interpreter (HOTKERNEL_PYTHON or `python` on PATH).
  * every timing result carries n, mean, std, min and the exact command, so the agent can
    write an honest LEADERBOARD row ("measured, not claimed").
"""

from __future__ import annotations

import argparse
import functools
import json
import sys
from typing import TYPE_CHECKING, Any

from hotkernel import __version__
from hotkernel.device.calibration import calibrate
from hotkernel.device.info import gpu_info
from hotkernel.hub.compare import compare_hub
from hotkernel.measurement.leaderboard import record
from hotkernel.measurement.timing import bench, verify
from hotkernel.models.analyze import analyze_model
from hotkernel.profiling.disasm import disasm
from hotkernel.profiling.nsight import profile
from hotkernel.profiling.reports import top_kernels
from hotkernel.profiling.torch_profiler import torch_trace
from hotkernel.profiling.transfers import memory_transfers
from hotkernel.roofline.tool import roofline
from hotkernel.targets import scaffold
from hotkernel.targets.scaffold import new_target
from hotkernel.tensorrt.trtexec import profile_tensorrt

if TYPE_CHECKING:
    from collections.abc import Callable

    from mcp.server.mcpserver import MCPServer

_INSTRUCTIONS = (
    "GPU kernel profiling tools for the card in this machine. Start with gpu_info, then "
    "bench(baseline, n>=5) for the number to beat, then torch_trace to find the dominant "
    "kernel, roofline to classify it (run calibrate once per card for measured peaks), "
    "disasm('triton-cache', kernel=...) to read its SASS. "
    "bench and torch_trace run the script with HOTKERNEL_PYTHON (your torch/Triton "
    "interpreter). profile needs nsys/ncu on PATH; without them use torch_trace. Every "
    "timing carries n/mean/std; report speedups only against the measured baseline. "
    "For a full PyTorch workload with prepare_profile(), start with analyze_model. "
    "For a TensorRT engine, use profile_tensorrt for latency and layer timings. "
    "For supported operations, compare_hub tries ready Hugging Face kernels first."
)


@functools.cache
def _mcp_server() -> MCPServer:
    from mcp.server.mcpserver import MCPServer  # noqa: PLC0415 -- the CLI skips the MCP runtime

    server = MCPServer("hotkernel", version=__version__, instructions=_INSTRUCTIONS)
    for func in _TOOLS:
        # Text-only results as before; dict[str, Any] hints would otherwise add structured output.
        server.tool(structured_output=False)(func)
    return server


def __getattr__(name: str) -> MCPServer:
    if name == "mcp":  # Keep hotkernel.server:mcp available to MCP loaders.
        return _mcp_server()
    raise AttributeError(name)


# --------------------------------------------------------------------------- tools


# --------------------------------------------------------------------------- verify / record


_TOOLS = (
    gpu_info,
    roofline,
    calibrate,
    bench,
    torch_trace,
    profile,
    top_kernels,
    memory_transfers,
    profile_tensorrt,
    disasm,
    verify,
    compare_hub,
    analyze_model,
    record,
    new_target,
)


def main() -> None:
    """Start the MCP server over stdio or dispatch a HotKernel CLI subcommand."""
    argv = sys.argv[1:]
    if argv[:1] == ["new"]:
        sys.exit(scaffold.main(argv[1:]))
    parser = argparse.ArgumentParser(
        prog="hotkernel", description="With no command, start the MCP server (stdio)."
    )
    parser.add_argument("-V", "--version", action="version", version=f"hotkernel {__version__}")
    commands = parser.add_subparsers(metavar="command")
    commands.add_parser("new", help="Scaffold a target from your function (see hotkernel new -h).")

    def command(
        name: str, tool: Callable[..., dict[str, Any]], text: str
    ) -> argparse.ArgumentParser:
        sub = commands.add_parser(name, help=text, description=text)
        sub.set_defaults(tool=tool)
        return sub

    hub = command("hub", compare_hub, "Compare pinned Hub kernels with a HotKernel target.")
    hub.add_argument("baseline")
    hub.add_argument("--operation", help="Defaults to the name of the baseline target.")
    hub.add_argument("-n", type=int, default=5, help="Number of measured pairs per candidate.")
    hub.add_argument("--warmup", type=int, default=1, help="Warmup pairs per candidate.")
    analyze = command("analyze", analyze_model, "Measure and profile a warmed PyTorch model.")
    analyze.add_argument("script", help="Python file exporting prepare_profile().")
    analyze.add_argument("-n", type=int, default=20, help="Number of measured calls.")
    analyze.add_argument("--top", type=int, default=10, help="Rows per profile table.")
    analyze.add_argument("--try-compile", action="store_true", help="Benchmark torch.compile.")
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
        "Measure copy bandwidth and GEMM TFLOPS on this GPU and cache them for roofline.",
    )
    cal.add_argument("--force", action="store_true", help="Measure again despite a cached result.")
    options = vars(parser.parse_args(argv))
    tool = options.pop("tool", None)
    if tool is None:
        _mcp_server().run()
        return
    result = tool(**options)
    print(json.dumps(result, indent=2))  # noqa: T201 -- CLI output
    sys.exit(int("error" in result or result.get("status") == "unavailable"))


if __name__ == "__main__":
    main()
