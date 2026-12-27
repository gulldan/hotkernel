**English** · [Русский](README.ru.md)

[中文](README_zh.md)

# hotkernel

**Did a faster GPU kernel actually speed up your model?** Profile a PyTorch workload, isolate a costly operation, then compare the original and modified models on the same NVIDIA GPU. For TensorRT engines, inspect latency and per-layer timings.

Use the command line for the first profile. The MCP server lets a coding agent run experiments, check outputs and save the code behind each result.

**A result you can inspect.** On an RTX 4090 with PyTorch 2.11.0+cu128, the Triton implementation of RMSNorm ran **3.25× faster** than the baseline in an isolated test. In the same test series, the verifier rejected both an unexpected output type and an extra dimension. The full model gets a separate measurement. [Test report, PR #12](https://github.com/gulldan/hotkernel/pull/12) · [Baseline](examples/rmsnorm_baseline.py) · [Triton kernel](examples/rmsnorm_candidate.py)

This repository builds on [Xinhua Gu’s original hotkernel](https://github.com/gulldan/hotkernel/tree/5df1f7c6c9dbf6d79e7487b27edb487fbeeb66f2). Here, **@gulldan** added [TensorRT profiling](https://github.com/gulldan/hotkernel/commit/7f7d48dab93943a001414369ca88363cc3343574), [Nsight diagnostics on RTX 4090 and GB10](https://github.com/gulldan/hotkernel/pull/11), [stricter output checks and whole-model comparisons](https://github.com/gulldan/hotkernel/pull/12).

## Compare Linux CPU programs

Use a Linux host with `taskset` from util-linux. Only profiling requires `perf` and access to
user-space performance counters. The CPU tools run without CUDA, PyTorch or an NVIDIA GPU.
The [audio example](examples/cpu/README.md) includes build commands for an x86-64 AVX2 CPU.

```sh
uv run hotkernel cpu-info
uv run hotkernel cpu-profile 'build/energy portable 4096'
uv run hotkernel cpu-verify 'build/energy portable 2048' 'build/energy reuse-avx2 2048' > comparison.json
```

Pass each command as a quoted argument. hotkernel splits arguments without a shell. Use
trusted programs, the same fixed inputs and a deterministic, nonempty result on standard
output. Send diagnostics to standard error. Set `--core` to an allowed logical CPU, or use
the first one. Keep its sibling idle. The workload starts with one CPU in its affinity
mask and one thread requested from OpenMP, OpenBLAS, MKL and Rayon.

- `cpu-profile` runs the command twice with stdout discarded. It samples user-space cycles
  for function names, then counts instructions, cycles, branches and branch misses. Keep
  symbols in the executable. A missing counter is null. Use a long enough workload to
  collect samples.
- `cpu-verify` alternates AB and BA for two warmup pairs and 16 measured pairs by default.
  A separate process runs each command. The wall clock includes startup, computation and
  writing stdout to a temporary file. SHA-256 and length checks happen after timing, on
  every run including warmups. A changed baseline is invalid. A different candidate is
  incorrect. Both return a nonzero status without a speedup.
- `speedup` is the median of the paired baseline/candidate time ratios. A two-sided
  distribution-free 95% interval for the median must lie above 1.01 for `faster` or below
  1/1.01 for `slower`. Other results are `inconclusive`. The interval assumes independent
  pairs. Run a control with the same command on both sides and repeat a win twice.
- Save JSON using redirection. It includes samples, commands and executable hashes. For a
  script the executable may be the interpreter. Keep the scripts, libraries, input hashes
  and build flags separately. Use read-only inputs and avoid caches shared across launches.
  A matching result establishes parity on those inputs only. CPU results stay separate
  from the GPU leaderboard.

## Profile the GPU example

Use Linux, an NVIDIA GPU with BF16 support for this example, Git, `uv` and Python 3.11+ for hotkernel. The workload runs in a separate Python environment with CUDA-enabled PyTorch and `torch.nn.RMSNorm`. Windows and WSL2 are unsupported.

Replace the interpreter path below with your PyTorch interpreter. Run the commands on the GPU host.

```bash
git clone https://github.com/gulldan/hotkernel.git
cd hotkernel
export HOTKERNEL_PYTHON="$HOME/venvs/mytorch/bin/python"
uv run hotkernel analyze examples/swiglu_model.py --summary
```

[The example](examples/swiglu_model.py) runs four SwiGLU blocks on a fixed 512 × 1024 input. Look for `Whole model` with median and 95th-percentile latency, `Peak PyTorch allocation` and the CUDA kernel breakdown. Kernel times can overlap. Use whole-model latency for the end-to-end result.

Add `--try-compile` to check the output of `torch.compile` and time both variants in alternating order. Omit `--summary` for JSON. A comparison can fail even when the baseline succeeds, so inspect the `torch.compile` line or the JSON `compile` field.

## Verify a kernel change

Create a standalone test for the SiLU activation in the example. This command generates three files in `targets/`. Only edit `silu_candidate.py`. It initially calls the baseline, so a first comparison will usually be `inconclusive`.

```bash
uv run hotkernel new silu --from torch.nn.functional:silu \
  --shape 512x4096 --dtype bf16 --out targets
```

Once you connect an agent, ask it to run the following experiment.

> Run kernel-speedrun on targets/silu_candidate.py against targets/silu_baseline.py. Verify the unchanged candidate first. Record every comparison and report the verdict, GPU and saved code path.

The [kernel-speedrun workflow](skills/kernel-speedrun/SKILL.md) measures the baseline, identifies a bottleneck and changes one thing per trial. `verify` checks the output and alternates the two implementations. `record` saves the result and candidate under `results/silu/` and rebuilds `LEADERBOARD.md`.

| Kernel verdict | Interpretation |
| --- | --- |
| `faster` or `slower` | The gap between mean times exceeds the noise threshold. |
| `inconclusive` | The observed gap is too small to call. |
| `incorrect` | The candidate failed an output check. No speedup is reported. |
| `invalid` | The benchmark settings changed, the baseline failed or the timer missed work on another stream. |

A crashed process yields an error. A new best must also beat the previous best beyond the noise for a comparable run. The skill requires two further `faster` checks before keeping a change.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/how-it-works-dark.svg"><img alt="Profile the model, isolate a kernel, measure one change at a time and retest the model" src="docs/how-it-works.svg"></picture>

## Test the whole model

1. Export `prepare_profile()` from your script. Load the model in evaluation mode, create representative inputs on one GPU and return a zero-argument callable for one inference.
2. Export `prepare_candidate()` for the changed model with the same inputs and weights. Both variants reside on the GPU together. Share weights if memory is tight. Define `assert_output(actual, expected)` if your workload needs custom tolerances.
3. Run `uv run hotkernel analyze your_model.py --summary`. Read the `prepare_candidate()` line or inspect `candidate.comparison.verdict` in JSON after a successful output check. A kernel gain can disappear at model scale.

<details>
<summary>Connect Codex, Claude Code or another MCP client</summary>

Run only scripts you trust. The server executes workloads in `HOTKERNEL_PYTHON`. Include Triton in that environment for Triton kernels. If the variable is unset, hotkernel tries `python3` and `python` on PATH for a working PyTorch installation.

**Codex.** From the clone, with the interpreter set as above, register the local server. Copy [the skill directory](skills/kernel-speedrun) into the client's skills directory.

```bash
codex mcp add --env HOTKERNEL_PYTHON="$HOTKERNEL_PYTHON" hotkernel -- uv run --project "$PWD" hotkernel
```

**Claude Code.** Install the plugin to get both the server and skill.

```bash
claude plugin install hotkernel --marketplace gulldan/hotkernel --config hotkernel_python="$HOTKERNEL_PYTHON"
```

If your version lacks `--marketplace`, run `claude plugin marketplace add gulldan/hotkernel` followed by `claude plugin install hotkernel@hotkernel`.

**Other clients.** Use the following stdio server entry with an absolute interpreter path and install the skill separately. The plugin and this entry use the moving `main` branch. To reproduce a specific run, pin a reviewed commit in the Git URL.

```json
{
  "command": "uvx",
  "args": ["--from", "git+https://github.com/gulldan/hotkernel.git@main", "hotkernel"],
  "env": {"HOTKERNEL_PYTHON": "/absolute/path/to/torch/bin/python"}
}
```

On a shared GPU, point `HOTKERNEL_LOCK` at a common lock file for all participating processes. An SSH command can carry stdio to a remote server. For unattended Claude Code runs, review [the runner](scripts/run_agent_loop.sh) first. It resets the example agent candidate unless you pass `--keep-candidate`.

</details>

<details>
<summary>How the benchmark handles accuracy and timing</summary>

- The baseline and [shared contract](src/hotkernel/targets/templates/contract.py) fix shapes, types, seed, reference, tolerances, input rotation and the timer. `verify` checks the contract in every timed run.
- The first output, extra test cases and retained timed outputs are checked for device, shape, type and values. Set `--rtol` and `--atol` when creating a target, or `--exact` for bitwise equality. Derived inputs can use `--derive`, `--inputs` and `--reference`.
- The timer rotates buffers to reduce cache reuse. It aims to exceed both twice the L2 size and 512 MiB, capped at 512 sets. It checks CUDA events against the host clock to flag `stream_escape`.
- The [timing rule](src/hotkernel/measurement/verdict.py) requires a gap greater than `2 × sqrt(std_b²/n_b + std_c²/n_c)`. Treat the result as evidence for that workload, GPU and measurement protocol.
- Set `ROOFLINE = {"dtype": "bf16"}` in the model script for a throughput comparison. Supply per-call `flops` for opaque operations and `bytes` for a bandwidth estimate. `hotkernel calibrate` adds measured reference rates that a tuned kernel may exceed.

</details>

<details>
<summary>Tool reference and optional dependencies</summary>

| MCP tool | CLI subcommand | Purpose |
| --- | --- | --- |
| `cpu_info` | `cpu-info` | List CPU capabilities, affinity and siblings. |
| `profile_cpu` | `cpu-profile` | Find hot functions and count hardware events with Linux perf. |
| `verify_cpu` | `cpu-verify` | Compare two commands and check every output. |
| `analyze_model` | `analyze` | Time a model, rank operations and compare variants. |
| `profile_tensorrt` | `tensorrt` | Run `trtexec` or read saved timing and layer exports. |
| `new_target` | `new` | Generate baseline, candidate and contract files. |
| `compare_hub` | `hub` | Test pinned Hugging Face kernels for `silu_and_mul` or `rmsnorm`. Requires `kernels>=0.19.1` in the workload environment. |
| `gpu_info`, `roofline` | — | Inspect hardware limits and estimate time from arithmetic and memory traffic. |
| `calibrate` | `calibrate` | Measure bandwidth and matrix multiplication throughput on this GPU. |
| `bench`, `torch_trace` | — | Time a target, inspect GPU state and rank CUDA work with PyTorch Profiler. |
| `profile`, `top_kernels` | — | Capture Nsight Systems or Compute traces with `nsys` or `ncu`, or reread CSV exports. |
| `memory_transfers` | `transfers` | Summarize CUDA copies from an Nsight Systems SQLite export. |
| `disasm` | — | Inspect PTX or SASS with `cuobjdump`. |
| `verify`, `record` | — | Compare implementations, save evidence and update the leaderboard. |

Set `HOTKERNEL_TOOL_DIRS` if the profiler tools are outside PATH, `/opt/nvidia` or `~/opt/nvidia`. Nsight Compute may require [permission to read GPU performance counters](https://developer.nvidia.com/nvidia-development-tools-solutions-err_nvgpuctrperm-permission-issue-performance-counters).

[CLI](src/hotkernel/cli.py) · [MCP server](src/hotkernel/server.py) · [Tests](tests)

</details>

[Apache License 2.0](LICENSE)
