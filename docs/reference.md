# HotKernel command and measurement reference

[Quick start](../README.md) · [MCP setup](#connect-codex-claude-code-or-another-mcp-client) · [Tool index](#tool-reference-and-optional-dependencies) · [Development](#development-checks)

Run commands from the repository root. All example inputs and output paths are local.

## Find the bottleneck offline

Prepare a checkout with `uv sync --frozen` or use `uv sync --offline --frozen` if the Python
runtime and packages are cached. Live GPU analysis also needs the local PyTorch interpreter
in `HOTKERNEL_PYTHON` and local inputs and weights. Open the HTML in a browser offline.
The last command combines the model with the [CPU search below](#search-cpu-settings-and-read-the-report).

```sh
.venv/bin/hotkernel --offline analyze examples/swiglu_model.py --html results/model.html > model.json
.venv/bin/hotkernel --offline explain model.json
.venv/bin/hotkernel --offline suggest model.json --summary
.venv/bin/hotkernel --offline report model.json results/energy/search.json --output results/overview.html
```

`analyze`, `cpu-profile` and `cpu-verify` can save a chart during measurement with
`--html PATH`. `cpu-search` writes `report.html` and `search.json` in its output directory.
`explain` reads one saved result. `report` combines saved results in one file. Both accept
the original JSON from the three commands above, the search directory's `search.json`
and [Nsight profiles](#inspect-nsight-profiles-offline) without rerunning the workloads.
Use an unused `.html` path. The file embeds measurements,
commands and paths.

For repeated GPU measurements, supply several JSON files to `report`. **Compare** aligns
calls from the same script path and GPU model with equal sample counts. Move the pointer
or use the arrow keys to inspect a call across runs. Orange marks calls at least twice as
slow as their run median. Check that inputs and model weights match before drawing conclusions.

The interactive terminal and HTML reports use English labels. These commands and
`cpu-report` show charts for measurements and a path for generated reports. Redirecting stdout or
piping it to another program gives JSON. Force a format with `--visual` or `--json`.
Set `NO_COLOR=1` to disable color. The four measurement commands and `explain` also
accept `--summary` for plain text.

Read the whole-run verdict first. A stage share uses the sum of reported stages in a
separate run. A perf share uses sampled user-space cycles and excludes off-CPU waits.
CUDA event times can overlap. These percentages cannot predict an end-to-end gain.
Check for other GPU processes or throttling in the model report before judging timings.

To register the local MCP server from the checkout, run the command below. For CPU only,
omit the environment option and its value.

```sh
codex mcp add --env HOTKERNEL_PYTHON="$HOTKERNEL_PYTHON" hotkernel -- "$PWD/.venv/bin/hotkernel" --offline
```

Clients supporting MCP prompts can request `bottleneck(kind, target)`. Pair `saved` with
a JSON path, `nsight` with a profiler file, `cpu` with a trusted command, `search` with a reviewed
plan, `model` with a PyTorch script, `optimize` with a precision search adapter or `serving`
with a tokenized workload. Use `retrieval` with a [labeled question set](retrieval.md).
Paths are local to the server. Read JSON from
`structuredContent`. The text part of `inspect_nsight` contains a short explanation or a
terminal chart. Look for `diagnosis` with the finding, scope, limitations and next measurement.
Subscribe to progress for CPU searches, or call `explain_result` on the saved snapshot.
For a visual report, call `report_results(results=["model.json", "results/energy/search.json"],
output="results/review.html")`. Lead with the main finding and link to the local chart
using the path in `report`. Explain in plain language what the measurements leave
uncertain and what to measure next.

`--offline` or `HOTKERNEL_OFFLINE=1` disables the Hub integration and sets `HF_HUB_OFFLINE=1`
and `UV_OFFLINE=1` for subprocesses. The Claude Code plugin starts the installed copy
with uv. Set `UV_OFFLINE=1` before launching the client as well for an offline plugin start.
Workload scripts and the MCP client still control their own network access. Use a local
model for offline chat or the CLI without an agent.

## Compare FP32, FP16, FP8 and INT8

Call `optimize_model` from MCP with a trusted `prepare_optimization()` script. HotKernel
profiles the original model, times candidates on matched batches and rechecks the fastest
eligible implementation on a separate set. By default, the search tests FP32 and the FP16,
FP8 and INT8 paths listed as native on the workload GPU. For example, Ampere skips FP8 and
Ada includes it. Pass `precisions` to override the list. Use `max_loss=0` to reject any drop in average
task scores. Add `min_agreement` to protect output stability, such as the order of search hits.

For [LFM2.5 generation](model-optimization.md#check-lfm2-generation-offline), the adapter compares
cached Transformers BF16 with CUDA Graph replay and fused decode kernels. Measure the first
token separately from full requests. A single changed token rejects a variant.

Start with `analyze_serving` to check context coverage and estimate prompt reuse.
[Prepare real chat and document workloads](serving.md#measure-small-models-on-real-tasks)
and use `by_category=True` with public labels to compare per-task latency and output limits.
Compare traces from any compatible runtime offline, with per-pass output checksums.
For concurrent requests, [tune vLLM and SGLang](serving.md) with `optimize_serving`.
It checks throughput, tail latency and exact token agreement against the first engine
on the same mix of prompts and output limits.

E5 also tests compensated FP16 (`fp16x3`) on GPUs with FP16 Tensor Cores. This example
requires identical ordered top-five IDs and limits the score difference at every rank.
The offline report compares data transfers, explicit waits and tensor views.
The [E5 guide](model-optimization.md#compare-fused-onnx-runtime-and-pytorch) covers
ONNX Runtime, single-query latency and queued throughput. You can also
[export E5 to ONNX or TensorRT](model-optimization.md#export-e5-to-onnx-or-tensorrt)
and test both engines on the same graph through MCP.

```sh
hotkernel --offline optimize examples/e5_search.py --min-agreement 1 \
  --summary --save results/search.json --html results/search.html \
  --args --model /models/multilingual-e5-base --pairs /data/pairs.json --score-atol 0.000002
```

Only `status="confirmed"` identifies a verified speedup. The [workload guide](model-optimization.md)
covers local E5 files, the API for your own model, how to interpret the score limits and how
to use `suggest_optimizations` on the finalist's profile.

## Inspect Nsight profiles offline

Start with the sample files in this checkout. No GPU or NVIDIA tools are needed to
read these exports. Choose `--summary` for text, `--visual` for a terminal chart or
`--json` for a script. Open the generated HTML locally.

```sh
source .venv/bin/activate
hotkernel --offline explain tests/fixtures/nsys_cuda_gpu_kern_sum.csv --summary
hotkernel --offline explain tests/fixtures/ncu_raw.csv --visual
hotkernel --offline nsight tests/fixtures/ncu_raw.csv --view kernels --kernel transpose --order-by dram
hotkernel --offline report tests/fixtures/nsys_cuda_gpu_kern_sum.csv tests/fixtures/ncu_raw.csv --output report.html
```

| Local input | What it contains |
| --- | --- |
| JSON saved from MCP `profile` or `top_kernels` | The rows returned by the tool. A Systems result uses the `timed` range when present. Save the original capture for events or rows omitted from the JSON. |
| Nsight Systems CSV | `cuda_gpu_kern_sum` covers the capture. `nvtx_kern_sum` selects launches inside the `hotkernel:timed` range. |
| Nsight Systems `.sqlite` | Recorded kernels, copies and memory fills by stream, with a selectable GPU and time window. |
| Nsight Compute CSV | Per-launch metrics from the details page or the raw page in base units. Missing counters remain unknown. |
| `.nsys-rep`, `.ncu-rep`, `.ncu-repz` | Hotkernel uses the corresponding local `nsys` or `ncu` executable to make a temporary export. |

For your own files, use `--view summary` first. Request individual rows with `--view kernels`,
filter by name with `--kernel TEXT` and page with `--offset 0 --limit 5`. Follow
`next_offset` for the next page (1–100 rows). The diagnosis covers the selected window
even when only a few rows are shown. Sort by `time`
or, for Compute captures with the corresponding metrics, by `dram` (memory throughput),
`traffic` (DRAM bytes) or `sm` (compute throughput).

```sh
hotkernel --offline nsight run.sqlite --view timeline --device 0 --start-us 100 --end-us 600
hotkernel --offline report run.sqlite --device 0 --start-us 100 --end-us 600 --output window.html
hotkernel --offline nsight after.ncu-rep --baseline-file before.ncu-rep
```

Times start at the first event on the selected GPU. A window includes its start and
excludes its end. Busy time counts overlapping streams once. Copy overlap counts the
time a kernel and a copy ran together. A gap means no recorded kernel, copy or memory
fill in that interval. Other work may still be running. Summed kernel durations can
exceed elapsed time. The HTML chart displays up to 2,000 events. Totals cover the entire
window. Follow `next_offset` until it is null to retrieve all events. Reuse `sqlite_file`
from `profile` for paging. Each native file query would otherwise repeat the export.

Select a kernel row to highlight its longest visible launch. Arrow keys move between
events. Use + and − to zoom, then drag the slider to pan. In Compute reports, select
a column to sort launches. Open **Agent brief** for the text summary and JSON download.
Use `explain` to read a saved brief. For charts and further queries, keep the original
profile. A filtered page only contains part of the capture.

Use `--baseline-file` with the same profiler, device and range. Systems
compares summed durations by kernel name. Compute compares median replay times for each
kernel, grid and block combination. Check the GPU, inputs, launch counts and capture
settings before interpreting the differences. Confirm any speedup with an unprofiled
whole-model run.

**For agents.** Request the MCP prompt `bottleneck(kind="nsight", target="run.sqlite")`
or call `inspect_nsight(result_file="run.sqlite", view="timeline", device=0,
start_us=100, end_us=600)`. The tool also accepts `kernel`, `order_by`, `offset`,
`limit` and `baseline_file`. Use `report_results` with the original files for a local chart.

**Match requests to the GPU clock.** Use a single serving pass with HotKernel NVTX
markers in a Systems SQLite export. Omit time filters.

```sh
hotkernel --offline nsight run.sqlite --view requests --limit 20 --summary
```

In MCP, call `inspect_nsight(result_file="run.sqlite", view="requests", limit=20)`.
Follow `next_offset` and join `requests[].trace_index` to the same pass's sample.
`start_us`, `first_us` and `end_us` are timestamps relative to the selected GPU's
first activity. Negative offsets are valid. `ttft_us` and `elapsed_us` measure time
from submission. `request_stats` covers the full pass, including peak concurrency
and both p95 durations. Concurrent requests can share kernels. Overlap alone
cannot establish which request caused a launch. Older traces without these
markers require a fresh capture for this view.

**Estimate the impact of gaps.** In a Systems trace, `timeline.coverage` counts
overlapping kernels once. `kernel_pct` measures elapsed time with a kernel running.
`idle_pct` covers periods without recorded work. `exposed_copy_us` counts copies
outside kernels, including any overlap with memory fills. `ideal_speedup_x` shows
optimistic limits for that window with all other timings fixed. A trace can miss
work. These figures cannot tell you how busy the compute units were.

**Check a specific launch.** Use `inspect_nsight` on a Compute CSV with
`SchedulerStats`, `WarpStateStats`, `LaunchStats` and `Occupancy`. Match the launch
ID and grid to the shape of interest. Compare active warps with those ready
to issue instructions. A long scoreboard stall means a pending data dependency.
Check its source before changing prefetch depth. For barriers, inspect the work
before synchronization. Compare stalls per issue as well as shares of recorded
stalls. Verify outputs and measure latency with profiling off.

**Check launch sizes.** In `view="kernels"`, Systems exports with unambiguous GPU
metadata expose `geometry` per symbol. `hottest` groups the grid and block dimensions
with the most summed time. `small_grid_ns` counts the time in launches with fewer
blocks than multiprocessors. `hottest_small_grid` identifies their costliest layout
when it differs from `hottest`. Compare `measured_ns` to `total_ns` to check coverage.
Times include overlap between streams and are clipped to the selected window.
Partitioned green contexts and incomplete layouts are excluded. The field is omitted
above 4,096 distinct symbol and layout combinations.

For costly small grids, first try [smaller independent output tiles](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html).
Measure the extra memory traffic and check identical outputs. Splitting the reduction
dimension can change rounding. Grid size alone cannot establish occupancy or speedup.

**Compare an external kernel.** Look up the exact operation on the
[Hugging Face Kernels Hub](https://huggingface.co/kernels),
[FlashInfer](https://docs.flashinfer.ai/) or
[Helion](https://github.com/pytorch/helion/tree/main/pretuned_kernels).
In the target environment, the optional Hugging Face `kernels` CLI can
[check build variants](https://huggingface.co/docs/kernels/cli-variants)
without importing the kernel.

```sh
kernels variants kernels-community/activation --only-compatible --json
```

Pin the revision before testing. Check the GPU instruction set, tensor layout,
rounding and cache updates. A fused activation alone cannot replace a matrix
multiply that decodes packed weights. Compare outputs and updated state on
partial batches, then rerun the whole workload across engine restarts.

**To collect a fresh trace**, run the MCP tool
`profile(cmd=["python", "examples/profile_swiglu.py"], tool="nsys", capture_range=True)`
on a GPU host with `nsys` and `HOTKERNEL_PYTHON` set up. The [example](../examples/profile_swiglu.py)
warms up five calls and captures ten. With `capture_range=True`, your script must call
`cudaProfilerStart()` after warmup and `cudaProfilerStop()` after synchronization.
Pass the returned `sqlite_file`, when available, to the timeline view.

### Choose one experiment

Use a Systems SQLite export offline, even on a machine without a GPU.

```sh
hotkernel --offline nsight run.sqlite --view opportunities --reduction-pct 25
hotkernel --offline nsight run.sqlite --view gaps
hotkernel --offline nsight run.sqlite --view patterns
hotkernel --offline nsight run.sqlite --view pipeline --summary
```

| View | What to check |
| --- | --- |
| `opportunities` | Up to three experiments with evidence, a proposed change and a verification step. Compute profiles also support this view. |
| `gaps` | The five longest gaps in recorded GPU work. Where available, check the next launch, overlapping synchronization and the NVTX range. Timing alone cannot establish cause. |
| `patterns` | Kernel categories inferred from names, time by stream, NCCL overlap with compute, copies outside kernel activity and repeated runs of 2–4 short kernels (≤10 µs each) on one stream. |
| `pipeline` | Repeated copies suggest checking where inputs expand or outputs shrink. Adjacent kernels on one stream may be candidates for fusion. Confirm the data flow in the model before changing either. |

The MCP equivalent is `inspect_nsight(result_file="run.sqlite", view="opportunities", reduction_pct=25)`.
Where an interval can be isolated, this models shortening just that interval. Cutting
200 µs of gaps by 25% saves 50 µs in a 1 ms window (5%) if all other work stays fixed.
**Never add scenarios.** Two experiments may target the same time.

**Check the full pipeline.** In MCP, use `inspect_nsight(result_file="run.sqlite", view="pipeline")`.
On a CUDA host, the [image classifier](../examples/pipeline_model.py) compares CPU normalization
and class selection with uploading raw pixels and downloading only the winning class indices.

```sh
mkdir -p results
hotkernel --offline analyze examples/pipeline_model.py --json > results/pipeline.json
hotkernel --offline report results/pipeline.json --output results/pipeline.html
```

In your model, wrap CPU input preparation in `with torch.profiler.record_function("preprocess"):`
and CPU output processing in a separate `"postprocess"` block. Use `"roundtrip"` around an
intermediate GPU → CPU → GPU transfer, including both copies. Check `diagnosis.pipeline`,
output agreement and paired end-to-end timing.

**Choose the next experiment.** `suggest` reads a saved GPU profile without running the workload.
In MCP, use `suggest_optimizations(result_file="model.json", variant="auto", limit=3)`.
`--variant auto` prefers a checked `candidate`, then `compile`, then `baseline`.
Select any of these explicitly. `--limit` accepts 1–5 actions (default 3).

```sh
hotkernel --offline analyze examples/batched_output.py --json > results/labels.json
hotkernel --offline suggest results/labels.json --variant baseline --limit 1 --summary
```

The [example](../examples/batched_output.py) compares 64 individual `.item()` reads with one
download. HotKernel counts scalar reads linked to GPU copies. A `roundtrip` requires a
download followed by an upload on the same GPU in one marked call. Check whether they
share data. A unique literal stage label can point to the file and line of its annotation.

`diagnosis.pipeline` proposes experiments. `diagnosis.trials` reports checked comparisons.
The whole-model verdict uses **mean** call times and a noise threshold. For 6–1,000 pairs,
`median_saved_ci95_ms` gives a 95% interval for the **median** paired difference in milliseconds
(baseline minus variant). Positive differences mean time saved.

In the offline report, **Pairs** shows both timings. **Saved** plots their difference.
Use the arrow keys to inspect a pair. If the workload supplies `prepare_candidate()` and
you pass `--try-compile`, switch between **Candidate** and **torch.compile**. Each has its
own baseline. **Agent brief** copies the same advice as `suggest` for the selected profile.

An `assert_output(actual, expected)` hook can raise on mismatch and return `None` on success,
or return a Python boolean. A false or ambiguous result stops that comparison before timing.

For Systems traces, `exposed_us` excludes kernels. The directional what-if calculation uses
`exclusive_us`, which also excludes other transfers and memory fills. For a fused epilogue,
`epilogue_us` counts only the operations after the matched matmul or convolution. A small
fraction can make replacing a tuned matmul a poor trade. Time the entire step to decide.

**Test CUDA Graph replay.** On a GPU host, set `HOTKERNEL_PYTHON` to a CUDA-enabled
PyTorch interpreter. Collect timings outside the profiler and open the local report.

```sh
"$HOTKERNEL_PYTHON" examples/launch_overhead.py --mode compare > compare.json
hotkernel --offline report compare.json --output replay.html
```

The [example](../examples/launch_overhead.py) checks outputs on
changing inputs and times 21 eager/replay pairs with fixed shapes. For separate traces,
call `profile(cmd=["python", "examples/launch_overhead.py", "--mode", "eager"], tool="nsys", capture_range=True)`
and repeat with `"graph"`. Inspect each `sqlite_file` with `patterns`. Pass both SQLite files and `compare.json`
to `report` to see the traces and the paired measurements side by side in the navigation.
Under **Capture details**, save the displayed GPU events as a Perfetto trace. If the
report only displays part of the trace, the download includes that same subset.

Related projects include [nsys-ai](https://github.com/GindaChen/nsys-ai) for terminal
timelines, [Nsight Agent](https://github.com/liubingjun1207/nsight-agent) for Systems
over MCP, [ncu-cli](https://github.com/KuangjuX/ncu-cli) for Compute CSV diagnostics,
[HTA](https://github.com/facebookresearch/HolisticTraceAnalysis) for PyTorch traces
and [TraceLens](https://github.com/AMD-AGI/TraceLens) for automated trace analysis.
HotKernel performs these checks locally without installing any of these projects.

### Trace a stall to an instruction

Collect a Compute profile with `tool="ncu", ncu_source=True`. To inspect the result on
a machine without NVIDIA tools, save the full `profile` response as `profile.json`.

```sh
hotkernel --offline nsight profile.json --view instructions --limit 5 --summary
hotkernel --offline report profile.json --output stalls.html
hotkernel --offline report run.ncu-rep --include-source --output native.html
```

In **Instruction stalls**, select a kernel and expand a row for its full GPU instruction,
address, leading stall reason and CUDA line when available. Each share uses the first
recorded launch of that kernel and includes samples outside the ten displayed instructions
in the denominator. Shares describe samples, not elapsed time. MCP accepts
`inspect_nsight(result_file="profile.json", view="instructions", kernel="gemm")`
and `report_results(results=["run.ncu-rep"], output="native.html", include_source=True)`.

**Check the grid before splitting work.** A [wave](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)
includes all blocks that can run concurrently. With 128 streaming multiprocessors (SMs)
and 12 resident blocks per SM, 512 blocks fill 0.33 waves and can still reach every SM.
Compare `grid_blocks` with `sm_count` in the same launch. If blocks are fewer than SMs,
check for saturated compute or memory first. Test smaller independent output tiles at
fixed work. Splitting a reduction, such as the K dimension in matrix multiplication,
requires combining partial results and can change rounding. Check identical outputs
and time the full step including the merge without profiling.

## Compare Linux CPU programs

Use a Linux host with `taskset` from util-linux. Only profiling requires `perf` and access to
user-space performance counters. The CPU tools run without CUDA, PyTorch or an NVIDIA GPU.
The [audio example](../examples/cpu/README.md) includes build commands for an x86-64 AVX2 CPU.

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

### Search CPU settings and read the report

Run from the repository root on Linux x86-64 with AVX2 and GCC. Choose an unused directory
for each search. The [energy plan](../examples/cpu/energy.json) tests three alternatives to
`portable`. It varies the repeat count on a single synthetic clip. This demonstrates the
search procedure and measures frame energy only.

```sh
mkdir -p build
gcc -std=c11 -O3 -march=native examples/cpu/energy.c -o build/energy
uv run hotkernel cpu-search examples/cpu/energy.json --out-dir results/energy
uv run hotkernel cpu-report results/*/search.json --output results/cpu.html
```

Open `results/energy/report.html` locally. Reload it during a search to see progress.
`cpu-report` combines one or more saved searches into a fresh offline HTML file without
running the programs again. Choose a measurement in the sidebar or menu. Check the verdict and
whole-command times first, then the three confirmation runs. With stage data, switch
between baseline and candidate in the stage chart. Select a stage to see a
suggested experiment. The slider estimates savings across the stages shown. Doubling
the speed of a stage that takes 20% of the total would save 10% if other stages stay
unchanged. Test the whole command to verify that projection. `perf` reports the share of
CPU cycles sampled in each function of the local command. Profile any remote service
separately. The report embeds `search.json`, including commands, paths and possible error
messages. Keep secrets out of these fields.

**Adapt the plan.** Set `name`, `command`, `parameters`, `screen` and `holdout`. For example,
`build/{variant} --block {block} {case}` can compare prebuilt programs with
`{"variant":["ref","simd"],"block":["64","128"]}`. The first value of each list forms the
baseline. Use 1–16 named lists of distinct nonempty strings, 2–4096 combinations in all.
Include every parameter in the command and keep `{case}` separate from tunable arguments.
Arguments are split before substitution. Commands run from the caller's working directory
without a shell. Review every program and plan first. The search executes them with your
permissions and never deploys a winner.

| Plan fields | Meaning |
| --- | --- |
| `screen`, `holdout`, optional `audit` | Strings substituted for `{case}`. Use separate representative data for selection and confirmation. Use the complete input for the optional final check. |
| `budget`, `finalists`, `pairs` | Defaults are 12 candidates (1–128), 2 finalists (1–8), and 10 measured pairs per control, retest and confirmation series (6–100). |
| `core`, `timeout` | First allowed logical CPU by default. Timeout per invocation in seconds, default 60 (1–3600). |
| `profile`, `stages` | Separate diagnostics on the holdout for both programs. Linux perf defaults to `true` and application timings to `false`. |

**How to judge a result.** Each statistical comparison starts with one warmup pair and
checks every output as in `cpu-verify`. The baseline must give `inconclusive` against itself.
The search tries one-parameter changes around the fastest improvement or the baseline,
then any remaining combinations within budget. Each trial uses six measured pairs on
`screen`. Finalists repeat on `screen`. The geometric mean of the two speedups selects one
configuration before any `holdout` run. The reported speedup is the median of three
holdout estimates. `confirmed` requires all three 95% intervals above 1.01. If requested,
`audit` also requires matching output and a median ratio above 1.01 over just two pairs
(AB, BA). Treat this last number as descriptive. Check `status` even on a successful exit.
Keep the baseline on `unconfirmed`. On `rejected` or `error`, check the command, output
and control before trying again.

**Stage times.** To fill the breakdown, set `"stages": true` and instrument your program to
time nonoverlapping steps when `HK_STAGES=1`. Let hotkernel set that variable on the
diagnostic runs. Write a final one-line JSON object to stderr, e.g.
`{"read_ms":1.2,"compute_ms":12.4,"write_ms":0.8,"frames":1000}`. Include at least one
finite nonnegative `*_ms` value and omit the total to avoid double counting. Keep stdout
unchanged. These extra runs do not affect the verdict. The energy example times signal
generation, frame energy and output. For the [assembly plan](../examples/cpu/energy_asm.json),
[build with `-DENERGY_ASM`](../examples/cpu/README.md#isolate-handwritten-assembly).

To customize a chart, add the optional `stage_labels` and `tips` objects to the plan.
Map each `*_ms` key from the program to a name and an experiment to try, e.g.
`"stage_labels": {"read_ms": "Read audio"}` and
`"tips": {"read_ms": "Try larger read buffers and compare the full output."}`.

## Profile the GPU example

Use Linux, an NVIDIA GPU with BF16 support for this example, Git, `uv` and Python 3.11+ for hotkernel. The workload runs in a separate Python environment with CUDA-enabled PyTorch and `torch.nn.RMSNorm`. Windows and WSL2 are unsupported.

Replace the interpreter path below with your PyTorch interpreter. Run the commands on the GPU host.

```bash
git clone https://github.com/gulldan/hotkernel.git
cd hotkernel
export HOTKERNEL_PYTHON="$HOME/venvs/mytorch/bin/python"
uv run hotkernel analyze examples/swiglu_model.py --summary
```

[The example](../examples/swiglu_model.py) runs four SwiGLU blocks on a fixed 512 × 1024 input. Look for `Whole model` with median and 95th-percentile latency, `Peak PyTorch allocation` and the CUDA kernel breakdown. Kernel times can overlap. Use whole-model latency for the end-to-end result.

Add `--try-compile` to check the output of `torch.compile` and time both variants in alternating order. Replace `--summary` with `--json` for JSON. A comparison can fail even when the baseline succeeds, so inspect the `torch.compile` line or the JSON `compile` field.

## Verify a kernel change

Create a standalone test for the SiLU activation in the example. This command generates three files in `targets/`. Only edit `silu_candidate.py`. It initially calls the baseline, so a first comparison will usually be `inconclusive`.

```bash
uv run hotkernel new silu --from torch.nn.functional:silu \
  --shape 512x4096 --dtype bf16 --out targets
```

Once you connect an agent, ask it to run the following experiment.

> Run kernel-speedrun on targets/silu_candidate.py against targets/silu_baseline.py. Verify the unchanged candidate first. Record every comparison and report the verdict, GPU and saved code path.

The [kernel-speedrun workflow](../skills/kernel-speedrun/SKILL.md) measures the baseline, identifies a bottleneck and changes one thing per trial. `verify` checks the output and alternates the two implementations. `record` saves the result and candidate under `results/silu/` and rebuilds `LEADERBOARD.md`.

| Kernel verdict | Interpretation |
| --- | --- |
| `faster` or `slower` | The gap between mean times exceeds the noise threshold. |
| `inconclusive` | The observed gap is too small to call. |
| `incorrect` | The candidate failed an output check. No speedup is reported. |
| `invalid` | The benchmark settings changed, the baseline failed or the timer missed work on another stream. |

A crashed process yields an error. A new best must also beat the previous best beyond the noise for a comparable run. The skill requires two further `faster` checks before keeping a change.

<picture><source media="(prefers-color-scheme: dark)" srcset="how-it-works-dark.svg"><img alt="Profile the model, isolate a kernel, measure one change at a time and retest the model" src="how-it-works.svg"></picture>

## Test the whole model

1. Export `prepare_profile()` from your script. Load the model in evaluation mode, create representative inputs on one GPU and return a zero-argument callable for one inference.
2. Export `prepare_candidate()` for the changed model with the same inputs and weights. Both variants reside on the GPU together. Share weights if memory is tight. Define `assert_output(actual, expected)` if your workload needs custom tolerances.
3. Run `uv run hotkernel analyze your_model.py --summary`. Read the `prepare_candidate()` line or inspect `candidate.comparison.verdict` in JSON after a successful output check. A kernel gain can disappear at model scale.

## Connect Codex, Claude Code or another MCP client

Run only scripts you trust. The server executes workloads in `HOTKERNEL_PYTHON`. Include Triton in that environment for Triton kernels. If the variable is unset, hotkernel tries `python3` and `python` on PATH for a working PyTorch installation.

**Codex.** From the clone, with the interpreter set as above, register the local server. Copy [the skill directory](../skills/kernel-speedrun) into the client's skills directory.

```bash
codex mcp add --env HOTKERNEL_PYTHON="$HOTKERNEL_PYTHON" hotkernel -- uv run --project "$PWD" hotkernel
```

**Claude Code.** Install the plugin to get both the server and skill.

```bash
claude plugin install hotkernel --marketplace gulldan/hotkernel --config hotkernel_python="$HOTKERNEL_PYTHON"
```

If your version lacks `--marketplace`, run `claude plugin marketplace add gulldan/hotkernel` followed by `claude plugin install hotkernel@hotkernel`.

**Other clients.** Use absolute paths for the local stdio server and the workload interpreter. Install the skill separately.

```json
{
  "command": "/absolute/path/to/hotkernel/.venv/bin/hotkernel",
  "args": ["--offline"],
  "env": {"HOTKERNEL_PYTHON": "/absolute/path/to/torch/bin/python"}
}
```

On a shared GPU, point `HOTKERNEL_LOCK` at a common lock file for all participating processes. An SSH command can carry stdio to a remote server. For unattended Claude Code runs, review [the runner](../scripts/run_agent_loop.sh) first. It resets the example agent candidate unless you pass `--keep-candidate`.

### MCP protocol

Start `.venv/bin/hotkernel` over stdio. Choose the smallest tool set for the task.

| Flag | Tools | Access |
| --- | ---: | --- |
| `--reports-only` | 5 | Inspect existing results with `explain_result`, `inspect_nsight`, `suggest_optimizations`, `top_kernels` and `memory_transfers` |
| `--offline` | 27 | Add local workloads, profiling, verification and file writes |
| No flag | 28 | Also allow `compare_hub` to download and run pinned kernels |

In reports-only mode, native captures can invoke the local Nsight exporter in a temporary directory. Restrict filesystem access through the OS. The server can read paths available to its user. Workload code controls its own network access.

The Python SDK handles [MCP 2026-07-28](https://github.com/modelcontextprotocol/modelcontextprotocol/blob/main/docs/specification/2026-07-28/server/tools.mdx) discovery and earlier `initialize` handshakes. Use `tools/list` for schemas and side effects. Read `hotkernel://tools/<name>` via `resources/read` for full instructions. Use `completion/complete` for the `kind` argument of the `bottleneck` prompt.

| Response | Agent action |
| --- | --- |
| JSON-RPC error `-32602` | Check the method parameters, visible tool names, prompt arguments or resource URI. |
| `isError: true` | Read `structuredContent.error`. Correct the arguments or resolve the execution failure before retrying. |
| Successful call | Read `structuredContent` for evidence. Only recommend a search winner with `status=confirmed` or a verified improvement with `verdict=faster`. |

Text contains a readable summary. Clients predating structured results (2024-11-05 and 2025-03-26) receive serialized JSON in text. Use the advertised argument types. Unknown keys are rejected before execution.

For CPU, serving and retrieval searches, include `_meta.progressToken` to receive `notifications/progress`. Cancel with `notifications/cancelled` using the original request ID. HotKernel interrupts a waiting GPU lock or a running workload process group. In-process analysis can finish after cancellation. Files already written remain on disk.

Run `uv run --extra dev pytest -q tests/test_mcp_protocol.py` without a GPU. For validation against the [published schemas](https://github.com/modelcontextprotocol/modelcontextprotocol/tree/main/schema), set `HOTKERNEL_MCP_SCHEMAS` to the checked-out `schema` directory containing `2025-11-25/schema.json` and `2026-07-28/schema.json`.

## How the benchmark handles accuracy and timing

- The baseline and [shared contract](../src/hotkernel/targets/templates/contract.py) fix shapes, types, seed, reference, tolerances, input rotation and the timer. `verify` checks the contract in every timed run.
- The first output, extra test cases and retained timed outputs are checked for device, shape, type and values. Set `--rtol` and `--atol` when creating a target, or `--exact` for bitwise equality. Derived inputs can use `--derive`, `--inputs` and `--reference`.
- The timer rotates buffers to reduce cache reuse. It aims to exceed both twice the L2 size and 512 MiB, capped at 512 sets. It checks CUDA events against the host clock to flag `stream_escape`.
- The [timing rule](../src/hotkernel/measurement/verdict.py) requires a gap greater than `2 × sqrt(std_b²/n_b + std_c²/n_c)`. Treat the result as evidence for that workload, GPU and measurement protocol.
- Set `ROOFLINE = {"dtype": "bf16"}` in the model script for a throughput comparison. Supply per-call `flops` for opaque operations and `bytes` for a bandwidth estimate. `hotkernel calibrate` adds measured reference rates that a tuned kernel may exceed.

## Tool reference and optional dependencies

| MCP tool | CLI subcommand | Purpose |
| --- | --- | --- |
| `cpu_info` | `cpu-info` | List CPU capabilities, affinity and siblings. |
| `profile_cpu` | `cpu-profile` | Find hot functions and count hardware events with Linux perf. |
| `verify_cpu` | `cpu-verify` | Compare two commands and check every output. |
| `search_cpu(plan_file, out_dir)` | `cpu-search` | Explore a trusted plan, confirm one configuration and save JSON and HTML. |
| `report_cpu(results, output)` | `cpu-report` | Render one or more `search.json` paths as an offline HTML report. |
| `explain_result(result_file)` | `explain` | Summarize a saved CPU, model or Nsight result. |
| `suggest_optimizations` | `suggest` | Rank experiments from a saved model or Nsight profile. |
| `analyze_serving(workload)` | `analyze-serving` | Estimate prefix reuse or compare token-level traces offline. |
| `optimize_retrieval(model, workload)` | `optimize-retrieval` | [Tune passage count and token limits](retrieval.md) on labeled QA data. |
| `optimize_serving(model, workload)` | `optimize-serving` | Tune vLLM and SGLang under concurrent load and verify every response. |
| `report_results(results, output)` | `report` | Combine CPU, model, retrieval, serving and Nsight results in an offline HTML report. |
| `inspect_nsight` | `nsight` | Inspect recorded launches, select a time window or compare matching kernel groups. |
| `analyze_model` | `analyze` | Time a model, rank operations and compare variants. |
| `profile_tensorrt` | `tensorrt` | Run `trtexec` or read saved timing and layer exports. |
| `new_target` | `new` | Generate baseline, candidate and contract files. |
| `compare_hub` | `hub` | Test pinned Hugging Face kernels for `silu_and_mul` or `rmsnorm`. Requires `kernels>=0.19.3` in the workload environment. |
| `gpu_info`, `roofline` | — | Inspect hardware limits and estimate time from arithmetic and memory traffic. |
| `calibrate` | `calibrate` | Measure bandwidth and matrix multiplication throughput on this GPU. |
| `bench`, `torch_trace` | — | Time a target, inspect GPU state and rank CUDA work with PyTorch Profiler. |
| `profile`, `top_kernels` | — | Capture Nsight Systems or Compute traces with `nsys` or `ncu`, or reread CSV exports. |
| `memory_transfers` | `transfers` | Summarize CUDA copies from an Nsight Systems SQLite export. |
| `disasm` | — | Inspect PTX or SASS with `cuobjdump`. |
| `verify`, `record` | — | Compare implementations, save evidence and update the leaderboard. |

Set `HOTKERNEL_TOOL_DIRS` if the profiler tools are outside PATH, `/opt/nvidia` or `~/opt/nvidia`. Nsight Compute may require [permission to read GPU performance counters](https://developer.nvidia.com/nvidia-development-tools-solutions-err_nvgpuctrperm-permission-issue-performance-counters).

[CLI](../src/hotkernel/cli.py) · [MCP server](../src/hotkernel/server.py) · [Tests](../tests)

## Benchmark provenance

The [RMSNorm verification](https://github.com/gulldan/hotkernel/pull/12) measured a
3.25× kernel speedup on an RTX 4090 with PyTorch 2.11.0+cu128 and rejected outputs
with an unexpected dtype or dimension. See the [baseline](../examples/rmsnorm_baseline.py)
and [Triton implementation](../examples/rmsnorm_candidate.py). Measure the full model separately.

This repository builds on [Xinhua Gu’s original hotkernel](https://github.com/gulldan/hotkernel/tree/5df1f7c6c9dbf6d79e7487b27edb487fbeeb66f2). Here, **@gulldan** added [TensorRT profiling](https://github.com/gulldan/hotkernel/commit/7f7d48dab93943a001414369ca88363cc3343574), [Nsight diagnostics on RTX 4090 and GB10](https://github.com/gulldan/hotkernel/pull/11), [stricter output checks and whole-model comparisons](https://github.com/gulldan/hotkernel/pull/12).

## Development checks

Use uv and Bun from the repository root. Bun is only needed to develop the reports. Ruff checks and formats Python, ty checks types, and Biome checks and formats JavaScript and CSS. The checks also lint the assembled report script to catch missing references between views.

```sh
uv sync --locked --extra dev
bun install --frozen-lockfile --ignore-scripts
bun run format
bun run check
uv run --locked --extra dev pytest -q
```

[Apache License 2.0](../LICENSE)
