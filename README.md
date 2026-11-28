<div align="center">

# hotkernel

**Find the hot kernel, cool it down.**

An MCP server that gives your coding agent hands on Nsight and SASS, a verify-and-record contract it cannot fudge, and a kernel-speedrun loop it runs on its own on the GPU on your desk.

[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](./LICENSE)
![MCP](https://img.shields.io/badge/MCP-Claude%20Code%20·%20Codex%20·%20any%20MCP%20client-black)

English | [中文](./README_zh.md)

</div>

Ask Claude to "make this kernel faster" today and it guesses: it cannot see the Nsight report, does not know which kernel eats 60% of the step, has never read the SASS the compiler produced, and cannot benchmark its own rewrite on your card. hotkernel is the missing pair of hands. Its tools wrap `nsys`, `ncu`, `cuobjdump`, `torch.profiler`, `trtexec` and a strict verify-and-record contract; one skill turns them into a loop: profile, pick the hot kernel, read its SASS, check it against the roofline, rewrite it in Triton, verify against the baseline, record the verdict, keep or revert, repeat.

## Install

Claude Code, one command (Claude Code 2.1.275 or later): it adds this repository as a plugin marketplace and installs the plugin, which is the MCP server plus the kernel-speedrun skill.

```bash
claude plugin install hotkernel --marketplace gulldan/hotkernel
```

Inside a session the same is `/plugin marketplace add gulldan/hotkernel` followed by `/plugin install hotkernel@hotkernel`. The plugin has one option, the Python that has your PyTorch and Triton: set it with `/plugin configure hotkernel@hotkernel`, or at install time with `claude plugin install hotkernel@hotkernel --config hotkernel_python=$HOME/venvs/mytorch/bin/python`. Left empty, hotkernel uses the first `python` on PATH that can import torch, and says so if there is none. The server itself stays torch-free and runs as `uvx --from git+https://github.com/gulldan/hotkernel.git@main hotkernel`.

Codex and other MCP clients (Cursor, DSH) keep the plain MCP setup:

```bash
codex mcp add --env HOTKERNEL_PYTHON=$HOME/venvs/mytorch/bin/python hotkernel -- uvx --from git+https://github.com/gulldan/hotkernel.git@main hotkernel
```

or `{"command": "uvx", "args": ["--from", "git+https://github.com/gulldan/hotkernel.git@main", "hotkernel"], "env": {"HOTKERNEL_PYTHON": "..."}}` in the client's MCP config, plus a copy of [`skills/kernel-speedrun/`](./skills/kernel-speedrun) in the agent's skills directory. Claude Code without the plugin works the same way: `claude mcp add -e HOTKERNEL_PYTHON=... hotkernel -- uvx --from git+https://github.com/gulldan/hotkernel.git@main hotkernel`.

## Point it at your own kernel

`hotkernel new` turns any PyTorch function into a target with the same contract as the examples: the function becomes the baseline, its fp32 result the reference, tolerances default by dtype, and the protocol-3 timer is vendored next to the scripts, so they run in your torch interpreter whether or not hotkernel is installed there.

```bash
hotkernel new gelu --from torch.nn.functional:gelu --shape 4096x8192 --dtype bf16 --out targets
```

writes `targets/gelu_baseline.py`, `targets/gelu_candidate.py` (starts as the baseline; this is the file the loop edits) and `targets/_hotkernel_contract.py`. A function of your own works the same way, with extra inputs in call order: `--from ./mykernels.py:fused --extra w:8192`. Then `bench` the baseline for the number to beat, and `verify` the untouched candidate against it, which must come back `inconclusive` before anything changed. Agents get the same through the `new_target` tool.

For a kernel that must reproduce a library or a CPU path bit for bit, add `--exact`: the baseline then compares dtype, shape and every byte instead of using tolerances, on the first call and on every timed output. To cover what one random input set never reaches (odd sizes, tails, strided views), give the baseline's `Target` a `cases=` function that returns more input tuples in call order; a candidate that gets any of them wrong prints `ok: false` with the index in `cases_failed_at`.

## Analyze a model

```bash
export HOTKERNEL_PYTHON=/path/to/torch/bin/python
uv run hotkernel analyze examples/swiglu_model.py
uv run hotkernel analyze examples/swiglu_model.py --try-compile
```

The script exports `prepare_profile()`. Load the model in eval mode, prepare representative
inputs for one CUDA device, and return a zero-argument inference function. Include preprocessing
or postprocessing in that function to measure it. Keep calls repeatable with the same inputs.
Inference, timing and profiling share one PyTorch process. The JSON report includes synchronized
p50 and p95 latency, serial calls per second, peak PyTorch allocations, CPU and GPU hotspots,
device information, and Hub kernel leads based on the operators present. Mark any stages you
want to see separately with `torch.profiler.record_function`. Use `compare_hub` on
an isolated compatible target before swapping a kernel. The MCP entry point is `analyze_model`.

`--try-compile` adds compile setup time, a correctness check against eager PyTorch, interleaved
warm timings, and a trace of the compiled path. A workload can define
`assert_output(actual, expected)` to enforce its own acceptance criteria. Validate on representative
inputs and task-level metrics before deploying a candidate.

`ROOFLINE = {"dtype": "bf16"}` enables an ideal compute-time floor for the operations for
which PyTorch estimates FLOPs, such as matrix multiplication and 2D convolution. Add `flops` and
`bytes` to give a workload with known operation count and minimum DRAM traffic its own estimate.
Profile latency and estimates cover the workload and settings you supply.

### Profile a TensorRT engine

`hotkernel tensorrt` runs a warmed inference benchmark and a separate layer profiling pass.
Supply the input shape for a dynamic engine and a binary input file to reproduce a workload.

```bash
hotkernel tensorrt model.plan --shapes input:1x3x224x224 --load-inputs input:pixels.bin
hotkernel tensorrt --times path/to/times.json --layers path/to/layers.json --top 5
```

The report gives p50 and p95 inference and GPU compute times. Layer shares use the sum of
the profiled layer times. You can reopen both exports from `results/profiles` on a CPU
machine. The MCP tool is `profile_tensorrt`.

An Nsight Systems capture from `profile` also reports CUDA memory copies by GPU and
direction, with event counts, bytes and summed durations. Read the same measurements
from an existing export with `hotkernel transfers capture.sqlite`.

## Compare kernels from Hugging Face

`compare_hub` tries the supported kernels from Hugging Face in the same benchmark as your
baseline. It pins each Hub revision, uses the target's correctness check and timing contract,
and recommends the fastest observed candidate with a `faster` verdict. Warm traces show the
dominant kernels, CUDA activity, and extra Torch copies to investigate.

Install `kernels` in the interpreter that runs your PyTorch targets.

```bash
export HOTKERNEL_PYTHON=/path/to/torch/bin/python
uv pip install --python "$HOTKERNEL_PYTHON" 'kernels>=0.19.1'
uv run hotkernel hub examples/silu_and_mul_baseline.py -n 7
```

The MCP call is `compare_hub(baseline="examples/silu_and_mul_baseline.py", n=7)`. The catalog
supports `silu_and_mul` (packed gate and values along the last dimension) and `rmsnorm` (input
and weight, with `EPS` in the baseline). The baseline exports `TARGET` and `run(fn, impl, extra)`.
The operation comes from the baseline filename by default. Use `--operation` or the MCP
`operation` argument when the file has another name. The Hub extra in the checkout is also
available when the server and Torch use the same interpreter.

Use `uv run --project /path/to/hotkernel hotkernel` as the MCP server command for this
checkout. The Hub tool runs in `HOTKERNEL_PYTHON`.

`torch_trace(..., warm=True)` captures eight calls on prepared inputs after warmup. A custom
script can export `prepare_profile()` returning a no-argument callable to prepare a model or
pipeline before tracing. Use `verify()` for the standalone timings.

## What the agent gets

| Tool | What it does | Needs |
|---|---|---|
| `gpu_info` | card, driver, memory, power limit, compute capability, and the limits a tile has to fit: opt-in shared memory per block, shared memory and registers per SM, registers per block, threads per SM, L2 | `nvidia-smi` |
| `roofline` | ridge point for this card; memory- or compute-bound verdict and attainable time for a kernel given flops and bytes, against the spec sheet or the measured bandwidth; `precisions` gives the same floors for every type the card's tensor cores take | nothing |
| `calibrate` | measure this card's streaming copy bandwidth and GEMM TFLOPS/TOPS for every type torch runs on it (fp64, fp32, tf32, fp16, bf16, int8, fp8, mxfp8, nvfp4, mxfp4), each checked against an fp32 reference, under the repo's timer, and cache them for `roofline` | your torch |
| `torch_trace` | top CUDA kernels of a script by device time, via `torch.profiler` | your torch |
| `profile` | run a command under Nsight Systems or Nsight Compute, parsed | `nsys` / `ncu` |
| `memory_transfers` | read CUDA copy volumes and durations from an Nsight Systems SQLite export | nothing |
| `top_kernels` | the n heaviest kernels from a saved report, with ncu throughput and occupancy | nothing |
| `disasm` | PTX or SASS of a cubin or .so, or of the newest kernel by name from the Triton (Gluon, Helion), CuTe DSL, TileLang, cuTile or torch-extension cache, with each match's cache, time and Triton config; `sass_summary` counts the tensor-core instructions by opcode and input type and the local-memory spills | `cuobjdump` |
| `bench` | run a script n times, collect its `{"ms": …, "ok": …}` line, return mean/std/min and, if the line states `flops`, the achieved TFLOPS | your torch |
| `verify` | run baseline and candidate interleaved, n times each; each side's mean/std (and TFLOPS when the target states `flops`), speedup and a verdict: `faster`, `slower`, `inconclusive`, `incorrect` (any `ok=false`, no speedup reported), `invalid` (shape, dtype, seed or timing protocol changed) | your torch |
| `analyze_model` | measure and profile a prepared inference workload and optionally try `torch.compile` | your torch |
| `profile_tensorrt` | measure engine latency and rank layers, or re-read saved JSON exports | `trtexec` for capture |
| `compare_hub` | verify pinned Hub kernels and profile warmed calls | your torch + kernels |
| `record` | write the verify result to `results/<target>/`, regenerate the leaderboard from the logs, and say whether the change beats the run's best so far | nothing |
| `new_target` | scaffold a target from your own function: baseline, blank candidate and the vendored contract, the same as `hotkernel new` | nothing |

`torch_trace`, `bench`, `verify` and `record` work on any machine with PyTorch. Nsight is optional and only makes the picture sharper.

## The loop

The skill in [`skills/kernel-speedrun/SKILL.md`](./skills/kernel-speedrun/SKILL.md) is the whole method:

1. `calibrate` once per device: streaming bandwidth and GEMM peaks under the same timer, cached per GPU, driver, torch and power limit.
2. `bench` the baseline. That is the number to beat. If `roofline` already puts it within 10% of the measured floor, stop: there is nothing to win.
3. `torch_trace` or `profile` to find the kernel that actually dominates.
4. `roofline` with the kernel's flops and bytes: memory-bound kernels want fusion, compute-bound kernels want tensor cores and bigger tiles. Its `precisions` rows show what the same work would take in fp8, int8, nvfp4 or any other type the card runs.
5. `disasm('cache', kernel=...)` the kernel after its first compile: its `sass_summary` says whether the tensor cores run the intended type and whether registers spill; uncoalesced loads and long dependency chains are visible in the SASS.
6. One hypothesis, one change, then `verify(candidate, baseline, n=7)`. It returns `faster` only when the gap beats `2 * sqrt(std_b²/n + std_c²/n)` and every candidate run passed the correctness check.
7. `record()` the result, win or lose. It writes the log and the leaderboard; the agent never edits the board. Keep the change only if `record()` says it beats the run's best so far and two more `verify()` runs of it also come back `faster`; otherwise revert.
8. Stop after three changes in a row that do not beat the best, or when the kernel is within 10% of the measured floor (`attainable_ms_measured`).

It is [autoresearch](https://github.com/karpathy/autoresearch) with kernel wall-clock as the metric instead of training loss.

### Lower precision

When maximum speed is the goal, computing in fewer bits is a hypothesis like any other. `gpu_info` lists the types the card's tensor cores take (`tensor_types`, from the PTX ISA per architecture: nvfp4 and mxfp4 from Blackwell, fp8 from Ada, int4 only up to Ada), and `roofline(flops=..., bytes=..., dtype="bf16")["precisions"]` gives each one's peak, its source (`spec`, `measured` or `manual`) and `attainable_ms`, with all traffic scaled by element width and block scales counted (nvfp4 is 4.5 bits, mx formats 4.25/6.25/8.25). The baseline's tolerances still decide: `verify` returns `invalid` for a candidate that changes rtol/atol, so scaffold the target with the tolerances the result must meet (`hotkernel new ... --rtol 0.05 --atol 0.05`) or with quantized inputs and reference (`--derive`, `--reference`).

## Measured, not claimed

LLMs writing CUDA kernels have a credibility problem: the AI CUDA Engineer claimed 10 to 100× in 2025 and was found to be bypassing its own correctness checks, and KernelBench exists because "the kernel compiles" and "the kernel is correct and faster" are different things. hotkernel's answer is structural:

- **The contract lives in the baseline.** Shape, dtype, seed, reference, tolerances and the timer are in the baseline file the agent cannot edit; the candidate only supplies a function. `verify` returns `invalid` if anything in the contract differs.
- **The timer was wrong twice and fixed in the open.** Version 1 reused one input, so the L2 kept part of it between calls and posed as DRAM. Version 2 flushed L2 by zeroing a buffer before every call, and the write-back of those dirty lines landed inside the next timed call. Version 3 rotates input and output buffers larger than twice the L2: each call reads a cold input and pays exactly its own DRAM traffic, the steady-state cost of a real pipeline. `verify` returns `invalid` when the baseline and the candidate report different protocols.
- **Wrong is loud.** `verify` reports no speedup for a run whose `ok` is false, every row carries n and std, and the baseline is in the repo so anyone can rerun it.

## A shared or remote GPU

- **One GPU, several people or agents:** set `HOTKERNEL_LOCK` to a lock file they all use. Every run that times or profiles the GPU (`bench`, `verify`, `profile`, `torch_trace`, `calibrate`, `analyze_model`, `compare_hub`, `profile_tensorrt`) then waits for an exclusive `flock` on that file, so nobody times their kernel while someone else's runs. `bench` and `verify` hold it from their first run to their last, so no other run lands between a baseline and its candidate. `flock "$HOTKERNEL_LOCK" <command>` queues any other job on the same lock.
- **GPU on another machine:** the server talks MCP over stdio, so ssh carries it: `claude mcp add hotkernel -- ssh <gpu-host> env HOTKERNEL_PYTHON=<python with torch> <path>/hotkernel`. Every path in a tool call is then a path on that host, and the target files live there.

## Platforms

- **CUDA architecture.** PyTorch and Triton target the active CUDA device. `gpu_info()` reports its compute capability as an SM target, such as `sm_89` or `sm_121`. Profiling and timing work with devices outside the roofline table when the installed workload libraries support their architecture.
- **Roofline estimates.** `roofline()` detects the device. Known cards (5090, 4090, 3090, H100) use their spec sheets; any other card gets bandwidth and FP32 from the CUDA driver's attributes. Run `calibrate` (or `hotkernel calibrate`) once per device: it measures the copy bandwidth and GEMM peaks that `roofline` and `analyze_model` report as `*_measured`, and `sources` says where each number came from. For an offline calculation, pass `arch="sm_121"` and optionally the device's `peak_tflops` for the chosen dtype and its `mem_gbs`; the same SM can have different peaks on different GPU models. The workload's `ROOFLINE` dictionary accepts the same rates.
- **Linux only.** Windows and WSL2 are not supported. `nsys` and `ncu` come from NVIDIA's CUDA apt repo; extracting their .deb packages with `dpkg-deb -x` under `~/opt/nvidia` needs no sudo, and the server finds them there. Triton wheels bundle `cuobjdump` and `nvdisasm`, so reading SASS needs no CUDA toolkit. `ncu` needs GPU performance-counter access once: `options nvidia NVreg_RestrictProfilingToAdminUsers=0` in `/etc/modprobe.d/`, then reboot, or run `ncu` as root.

## Code layout

`src/hotkernel/` is cut by domain, and each MCP tool lives in its domain's folder:

| Folder | What it holds |
|--------|---------------|
| `server.py`, `cli.py` | The interfaces: the MCP server that registers the tools (`hotkernel.server:mcp`) and the `hotkernel` command |
| `runtime/` | Running commands, the GPU lock (`HOTKERNEL_LOCK`), finding the interpreter with torch, finding nsys, ncu, cuobjdump and trtexec |
| `workers/` | Scripts that run in the interpreter with torch, started by path: the torch.profiler and calibration worker, and the script runner `profile` uses |
| `device/` | `gpu_info`, `calibrate`: nvidia-smi, driver rates, spec sheets, tensor-core types per architecture, the calibration cache |
| `roofline/` | `roofline`: floors, bound and attainable time, per precision |
| `measurement/` | `bench`, `verify`, `record`: the verdict rules, `results/` logs and `LEADERBOARD.md` |
| `profiling/` | `torch_trace`, `profile`, `top_kernels`, `memory_transfers`, `disasm` |
| `targets/` | `new_target` and `templates/contract.py`, the contract every target vendors |
| `hub/`, `models/`, `tensorrt/` | `compare_hub`, `analyze_model`, `profile_tensorrt` |

Imports go one way: the interfaces import the domains, the domains import `runtime/`, and nothing imports `server.py` or `cli.py`. The tests in `tests/` follow the same split.

## License

Apache-2.0.
