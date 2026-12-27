"""hotkernel MCP server: registers the tools below, which live in their domain packages.

Tools (all return JSON-serialisable dicts; errors come back as {"error": ...} so the agent
can read them instead of crashing):

  search_cpu    explore CPU settings, shortlist and recheck a finalist on held-out data
  report_cpu    render portable HTML from one or more CPU searches
  cpu_info      Linux CPU model, allowed logical CPUs, SMT siblings and ISA flags
  profile_cpu   find the hottest functions of a command with Linux perf
  verify_cpu    compare pinned CPU commands, checking their complete binary output
  gpu_info      card, driver, memory, power limit, SM count, derived peaks, tile limits (smem/regs)
  roofline      ridge point for this card; optionally where a kernel sits given flops/bytes
  calibrate     measure read/write/copy bandwidth and GEMM TFLOPS on this card, cache for roofline
  bench         run a script n times, collect the JSON timing line it prints, return mean/std/min
  torch_trace   run a script under torch.profiler, return the top CUDA kernels by GPU time
  analyze_model measure a prepared model, profile hotspots, offer targets for hot ops, and
                compare prepare_candidate() or torch.compile with the model as it is
  profile_tensorrt measure an engine with trtexec or read its timing and layer exports
  profile       run a command under Nsight Systems or Nsight Compute, return a parsed report
  memory_transfers read CUDA copy volumes and times from a saved Nsight Systems SQLite export
  top_kernels   read a saved profile report and return the n heaviest kernels
  disasm        PTX/SASS of a binary or a cached kernel: tensor-core types, copies, resources
  verify        baseline vs candidate, interleaved, n runs each, every run held to the
                baseline's contract: speedup + verdict
                (faster / slower / inconclusive / incorrect / invalid)
  compare_hub   benchmark pinned Hugging Face kernels and compare their warmed CUDA traces
  record        write a verify result and the candidate file to results/<target>/ and
                rebuild the LEADERBOARD
  new_target    scaffold baseline + blank candidate + vendored contract from the user's function

Design rules:
  * hotkernel's own environment stays light (no torch). Anything that needs the user's
    PyTorch/Triton runs in the user's interpreter (HOTKERNEL_PYTHON or `python` on PATH).
  * every timing result carries n, mean, std, min and the exact command, so the agent can
    write an honest LEADERBOARD row ("measured, not claimed").
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

from hotkernel import __version__
from hotkernel.cpu.host import cpu_info
from hotkernel.cpu.profile import profile_cpu
from hotkernel.cpu.report import report_cpu
from hotkernel.cpu.search import search_cpu
from hotkernel.cpu.verify import verify_cpu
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
from hotkernel.targets.scaffold import new_target
from hotkernel.tensorrt.trtexec import profile_tensorrt

if TYPE_CHECKING:
    from mcp.server.mcpserver import MCPServer

_INSTRUCTIONS = (
    "For a Linux CPU command, use cpu_info, profile_cpu for perf hotspots, then "
    "verify_cpu to compare commands with identical non-empty stdout. "
    "For autonomous CPU tuning use search_cpu with a trusted JSON plan, and report_cpu "
    "to combine searches in one offline HTML file. For a PyTorch or TensorRT workload on the "
    "card in this machine, start with gpu_info (it gives the "
    "shared-memory, register and thread limits a tile has to fit), then "
    "bench(baseline, n>=5) for the number to beat, then torch_trace to find the dominant "
    "kernel, roofline to classify it (run calibrate once per card for measured peaks), "
    "disasm('cache', kernel=...) to read its SASS from the Triton, CuTe DSL, TileLang, cuTile "
    "or torch-extension cache; its sass_summary names the tensor-core types, TMA/cp.async "
    "use and local memory. "
    "bench and torch_trace run the script with HOTKERNEL_PYTHON (your torch/Triton "
    "interpreter). profile needs nsys/ncu on PATH; without them use torch_trace. Every "
    "timing carries n/mean/std; report speedups only against the measured baseline. "
    "For a full PyTorch workload with prepare_profile(), start with analyze_model; add "
    "prepare_candidate() to it to get the verdict for the whole model after a kernel win. "
    "For a TensorRT engine, use profile_tensorrt for latency and layer timings. "
    "For supported operations, compare_hub tries ready Hugging Face kernels first."
)

_TOOLS = (
    cpu_info,
    search_cpu,
    report_cpu,
    profile_cpu,
    verify_cpu,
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
