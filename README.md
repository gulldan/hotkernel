# hotkernel

**Take a model apart, find its hot kernels, make them faster, and prove it on your GPU.**

English | [中文](./README_zh.md)

hotkernel is an MCP server and one skill, `kernel-speedrun`, for coding agents such as Claude Code and Codex. It lets the agent speed up a PyTorch or TensorRT workload on the NVIDIA GPU in your Linux machine. The agent profiles the model, picks the kernels that cost the most, changes one thing at a time, and keeps a change only when a strict benchmark says it is faster and still correct.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/how-it-works-dark.svg"><img alt="How hotkernel works: analyze the model, isolate a hot op, learn the GPU, then look, change, verify, keep or revert, and put the winner back into the model" src="docs/how-it-works.svg"></picture>

## How it works

1. **Analyze the model.** `analyze_model` runs your script and reports latency p50/p95, peak memory, CPU and GPU hotspots, the top kernels and ops, a compute floor for the profiled ops, Hugging Face kernels that could replace an op, and for each hot op it can rebuild from shapes alone the ready `hotkernel new` command. `--try-compile` adds a `torch.compile` comparison. For a TensorRT engine, `profile_tensorrt` does the same job.
2. **Isolate a hot op.** `new_target` turns any PyTorch function into a target: a fixed baseline, a candidate to edit, and the contract both import. For `silu_and_mul` and `rmsnorm`, `compare_hub` first tries ready-made Hub kernels.
3. **Learn this GPU.** `gpu_info` gives the architecture, tensor-core types and the limits a tile must fit. `calibrate` measures read, write and copy bandwidth with kernels on the SMs and library GEMM peaks per type, which `roofline` uses as a realistic reference next to the spec sheet: a call's read and write bytes each count at their own measured rate. It is a reference, not a hard floor: a well-tuned kernel can beat it.
4. **Look, in NVIDIA's order.** `torch_trace` or `profile` (nsys) finds the dominant kernel. First check the numbers can be trusted (`gpu_state`, `launch_bound`) and the grid fills the GPU (`waves_per_sm`). Then `roofline` and ncu's triage in `profile` (`triage.decision`, the top warp stalls) name the one limiter. A memory-heavy kernel goes coalescing, bytes in flight, L2 reuse and tile order, then fusion; a compute-heavy one goes busiest pipe, tile size and stages, then persistent or stream-K, and lower precision (`precisions`) within the baseline's tolerances. Occupancy only when warps starve for issue. `disasm` reads the SASS: tensor-core types, copies, local memory. After every kept change, look again: the limiter moves.
5. **Change one thing** in the candidate.
6. **Verify** it. `verify` runs baseline and candidate interleaved and returns `faster`, `slower`, `inconclusive`, `incorrect` or `invalid`.
7. **Keep or revert.** `record` logs every result and says if it beats the best so far; a kept change must reproduce twice more. The loop stops after three changes in a row that do not beat the best, or when the best is within 10% of the measured reference. Then put the winner into the model: export `prepare_candidate()` next to `prepare_profile()`, and `analyze_model` checks its output and gives the same verdict for the whole model.

## Install

Claude Code 2.1.292 or later installs the server and the skill as one plugin:

```bash
claude plugin install hotkernel --marketplace gulldan/hotkernel
```

On older versions, run `claude plugin marketplace add gulldan/hotkernel`, then `claude plugin install hotkernel@hotkernel`. Add `--config hotkernel_python=$HOME/venvs/mytorch/bin/python` to the install command to choose the Python that has your PyTorch.

Other MCP clients run the server with `uvx` and need a copy of [`skills/kernel-speedrun/`](./skills/kernel-speedrun) in the agent's skills folder. In a JSON config: `{"command": "uvx", "args": ["--from", "git+https://github.com/gulldan/hotkernel.git@main", "hotkernel"], "env": {"HOTKERNEL_PYTHON": "..."}}`. For Codex:

```bash
codex mcp add --env HOTKERNEL_PYTHON=$HOME/venvs/mytorch/bin/python hotkernel -- uvx --from git+https://github.com/gulldan/hotkernel.git@main hotkernel
```

`HOTKERNEL_PYTHON` is the interpreter with your PyTorch, and Triton if your kernels use it. The server itself does not need torch: it runs every GPU job in that interpreter. If the variable is empty, hotkernel uses the first `python` on PATH that can import torch.

## Quick start

```bash
# In a clone of this repository, with HOTKERNEL_PYTHON set
# 1. Measure the model and find its hot kernels
uv run hotkernel analyze examples/swiglu_model.py --summary
# 2. Turn a hot op into a target: targets/silu_baseline.py, silu_candidate.py, _hotkernel_contract.py
uv run hotkernel new silu --from torch.nn.functional:silu --shape 512x4096 --dtype bf16 --out targets
```

3. Ask the agent: *"Run kernel-speedrun on targets/silu_candidate.py against targets/silu_baseline.py."* It benches the baseline, loops through `verify` and `record`, and logs every result under `results/silu/`.

Your own model and kernels:

- A model script needs `prepare_profile()`: load the model in eval mode, build representative inputs on one GPU, and return a no-argument function that runs one inference ([example](./examples/swiglu_model.py)). `--summary` prints a text report locally, with JSON as the default. There is no need to connect an agent.
- Set `ROOFLINE = {"dtype": "bf16"}` to compare the effective rate at whole-model p50 with the hardware peak for that type. The default FLOP estimate covers the GPU operations PyTorch can count. For an opaque backend, supply `flops` per call if known. Supply `bytes` per call to add an effective bandwidth estimate. `hotkernel calibrate` adds measured GPU references. `--try-compile` can use `assert_output(actual, expected)` to check accuracy.
- To measure a change on the whole model, add `prepare_candidate()`: the same workload with the change in place, returning its own no-argument function. The report then has `candidate`: the output check against `prepare_profile()`'s workload (with `assert_output` if you define it) and the two timed interleaved, with a verdict. Both models are on the GPU at once, so share the weights if memory is tight.
- `hotkernel new` takes your own function too: `--from ./mykernels.py:fused --extra w:4096`. Add `--exact` when the output must match bit for bit.
- An unattended run on a bundled example: `scripts/run_agent_loop.sh --target rmsnorm` (headless Claude Code with a time and `verify` budget).

## Tools

| Tool | CLI | What it does |
|---|---|---|
| `analyze_model` | `hotkernel analyze` | Measure the full model call, profile its CPU and CUDA activity, and compare effective throughput with GPU peaks. Ready `new_target` arguments for hot ops, a verdict for `prepare_candidate()` against the model as it is, an optional text summary and `torch.compile` trial |
| `profile_tensorrt` | `hotkernel tensorrt` | Time a TensorRT engine with `trtexec` and rank its layers, or re-read saved exports |
| `compare_hub` | `hotkernel hub` | Check and time pinned Hugging Face kernels for `silu_and_mul` and `rmsnorm` against your baseline |
| `new_target` | `hotkernel new` | Make a baseline, a candidate and the contract from any PyTorch function |
| `gpu_info` | | Architecture, tensor-core types, shared-memory, register and thread limits, L2 |
| `calibrate` | `hotkernel calibrate` | Measure read, write and copy bandwidth and GEMM peaks for every type torch runs on this GPU, with the GPU state over the run, and cache them |
| `roofline` | | Bound and attainable time for given flops and bytes; `precisions` repeats it for every tensor-core type |
| `bench` | | Run a target n times: mean, std, min, achieved TFLOPS, effective GB/s and its share of the measured bandwidth, and the GPU state (throttling, other processes) |
| `torch_trace` | | Top CUDA kernels and ops by device time, via `torch.profiler` |
| `profile` | | Run a command under Nsight Systems or Nsight Compute and parse the result. nsys: kernels inside CUDA Graphs too, and the timed loop alone (`timed`). ncu: `ncu_triage` gives warp stalls, memory checks and NVIDIA's triage decision per kernel, `ncu_source` the hottest SASS instructions. Where ncu has no DRAM metrics, the kernel's share of the calibrated bandwidth (`memory_share_measured_pct`) decides memory-bound versus latency |
| `top_kernels` | | Re-read a saved nsys or ncu CSV |
| `memory_transfers` | `hotkernel transfers` | CUDA copy volume and time by GPU and direction, from an nsys SQLite export |
| `disasm` | | PTX or SASS of a binary or of a kernel from the Triton, CuTe DSL, TileLang, cuTile or torch-extension cache; `sass_summary` lists tensor-core types, TMA and cp.async use, access widths, local memory, per-kernel resources and the source lines with the most instructions |
| `verify` | | Baseline against candidate, interleaved: speedup and verdict, each side's `launch_bound` and effective GB/s, the GPU state, and each script's path and SHA-256; `invalid` on `stream_escape` or when any timed run leaves the baseline's contract |
| `record` | | Write the result and a copy of the candidate file to `results/<target>/`, rebuild `LEADERBOARD.md`, and say whether to keep the change or which saved file to go back to |

## Why the numbers can be trusted

- **The contract lives in the baseline.** Shape, dtype, seed, reference, tolerances, input rotation and the timer are in the baseline and its `_hotkernel_contract.py`. The candidate only supplies one function, and only `record` writes results.
- **Tolerances are locked.** `verify` returns `invalid` if the candidate differs from the baseline in shape, dtype, iterations, seed, rtol/atol, exact mode, reference, timing protocol or GPU. To try lower precision, set the tolerances you accept when you create the target (`--rtol`, `--atol`), or start from quantized inputs (`--derive`, `--reference`).
- **Timed outputs are checked.** The first call, every extra test case, and every timed output still in memory at the end are compared with the reference: first dtype and shape, then the values. One failure makes the verdict `incorrect`, and no speedup is reported. A script that exits with an error after printing its result is a failed run, not a sample.
- **Every run is held to the contract.** The baseline's result names its contract fields, and `verify` compares them in every timed run of both scripts, not only the first. A candidate can add fields to its result line and cannot replace the line's own.
- **A row can be run again.** `record` saves the candidate file as `verify` ran it next to the log, so the code behind a number is on disk even when it was never committed, and going back to the best is a file copy.
- **Faster means beyond the noise.** Baseline and candidate run interleaved on the same GPU, n times each. `faster` needs the gap to exceed `2 * sqrt(std_b²/n + std_c²/n)`; a smaller gap is `inconclusive`. `record` holds a new best to the same rule against the previous best.
- **No warm cache.** The timer cycles through input and output buffers larger than twice the L2 and at least 512 MiB, so every call reads cold data and pays for its own memory traffic.
- **No hidden work.** The timed loops are also timed on the host clock. Work on a stream the timer does not see makes the host wait longer than the CUDA events measured; the target then prints `stream_escape` and `verify` returns `invalid`.

## Requirements

- Linux with an NVIDIA GPU (Windows and WSL2 are not supported), `uv` to run the server, and PyTorch in `HOTKERNEL_PYTHON`.
- Optional: `nsys` and `ncu` for `profile` (found on PATH, under `/opt/nvidia` or `~/opt/nvidia`, or in `HOTKERNEL_TOOL_DIRS`); `cuobjdump` for `disasm` (Triton wheels include it); `trtexec` for `profile_tensorrt`; `kernels>=0.19.1` in `HOTKERNEL_PYTHON` for `compare_hub`. `ncu` needs access to GPU counters: from driver R610, read access to the `/dev/nvidia-caps` profiler nodes, after writing `DeviceFileModify: 0` into their `/proc/driver/nvidia/capabilities/` files so `nvidia-modprobe` does not reset the mode when CUDA starts (or `CAP_PERFMON` from R565; if it does not take effect, run `ncu` as root); the legacy route, `options nvidia NVreg_RestrictProfilingToAdminUsers=0` in `/etc/modprobe.d/` plus an initrd rebuild and a reboot, will be removed. See [NVIDIA's ERR_NVGPUCTRPERM page](https://developer.nvidia.com/nvidia-development-tools-solutions-err_nvgpuctrperm-permission-issue-performance-counters).
- A shared GPU: point `HOTKERNEL_LOCK` at one lock file, and every run that times or profiles the GPU waits for the others. A remote GPU: the server speaks MCP over stdio, so ssh carries it: `claude mcp add hotkernel -- ssh <gpu-host> env HOTKERNEL_PYTHON=<python> <path>/hotkernel`.

## Code layout

`src/hotkernel/` is split by domain, one folder per group of tools: `models/`, `tensorrt/`, `hub/`, `targets/`, `device/`, `roofline/`, `profiling/` and `measurement/`. `server.py` is the MCP server and `cli.py` the `hotkernel` command. `runtime/` runs commands, holds the GPU lock and finds the tools; `workers/` holds the scripts that run in your torch interpreter. `tests/` follows the same split.

## License

Apache-2.0, see [LICENSE](./LICENSE).
