# HotKernel

Profile Linux CPU programs and NVIDIA GPU workloads. Compare implementations on the same inputs, check output quality and inspect timings in an offline HTML report. Available as a command-line tool and an MCP server.

[Русский](README.ru.md) · [中文](README_zh.md) · [Tool reference](docs/reference.md#tool-reference-and-optional-dependencies) · [Apache 2.0](LICENSE)

## Which speedup would you keep?

In this E5 retrieval run, INT8 was fast but often changed the order of the first five results. FP16 kept the first result on all 1,768 held-out queries and the top five in order on 97.4%. Mean time per batch of 16 fell from **13.37 ms to 3.15 ms** across 112 paired batches. The RTX 4090 was shared, so timings can vary.

![HotKernel's offline report confirms FP16 at 4.24× on held-out data. The development checks reject FP8 and INT8 on ranking quality.](docs/preview/e5.png)

Building on [Xinhua Gu’s HotKernel](https://github.com/gulldan/hotkernel/tree/5df1f7c6c9dbf6d79e7487b27edb487fbeeb66f2), I added [TensorRT profiling](https://github.com/gulldan/hotkernel/commit/7f7d48dab93943a001414369ca88363cc3343574), [Nsight metric selection for the RTX 4090 and GB10](https://github.com/gulldan/hotkernel/pull/11) and [whole-model comparisons that check the outputs](https://github.com/gulldan/hotkernel/pull/12).

## Run locally

Use Python 3.11+ and [uv](https://docs.astral.sh/uv/). From the repository root, inspect the bundled Nsight exports without a GPU.

```sh
uv sync --frozen
.venv/bin/hotkernel --offline explain tests/fixtures/nsys_cuda_gpu_kern_sum.csv --summary
.venv/bin/hotkernel --offline report tests/fixtures/nsys_cuda_gpu_kern_sum.csv \
  tests/fixtures/ncu_raw.csv --output report.html
```

Open `report.html` locally. Choose a fresh output path for each report. Use `uv sync --offline --frozen` when Python and dependencies are cached.

## Measure a workload

| Workload | What to measure | Guide |
| --- | --- | --- |
| Linux CPU | Hot functions, hardware counters, command output and latency | [perf and CPU search](docs/reference.md#compare-linux-cpu-programs) |
| CUDA and Triton | Kernel time, memory traffic, synchronization and numerical agreement | [Nsight](docs/reference.md#inspect-nsight-profiles-offline) · [Verification](docs/reference.md#verify-a-kernel-change) |
| PyTorch, ONNX Runtime, TensorRT | Whole-model latency, precision and task quality | [Model optimization](docs/model-optimization.md) |
| vLLM and SGLang | CUDA hotspots, fusion trials, requests/s, latency and exact token agreement | [Serving](docs/serving.md) · [Adaptive vLLM tuning](docs/serving.md#choose-trials-for-the-gpu) · [Nsight search](docs/serving.md#profile-and-test-serving-changes) |
| Extractive question answering | Context size, passage count, exact answers and latency | [Retrieval](docs/retrieval.md) |

For live GPU profiling, point `HOTKERNEL_PYTHON` at a Python environment with CUDA-enabled PyTorch.

```sh
export HOTKERNEL_PYTHON=/path/to/torch/bin/python
.venv/bin/hotkernel --offline analyze examples/swiglu_model.py --html model.html > model.json
.venv/bin/hotkernel --offline suggest model.json --summary
```

## Connect an agent

```sh
codex mcp add --env HOTKERNEL_PYTHON="$HOTKERNEL_PYTHON" hotkernel -- \
  "$PWD/.venv/bin/hotkernel" --offline
```

Use `inspect_nsight` for a trace, `optimize_model` for model variants, `optimize_serving` for engine settings or `optimize_retrieval` for a labeled question set. Save the result and pass its path to `report_results`. Check the measured scope and validation gates before applying a change.

Use [`--reports-only`](docs/reference.md#mcp-protocol) for existing profiles without workload execution or report writes. `--offline` disables Hub tools. Only run trusted workloads, which retain their own network access.

[Other MCP clients](docs/reference.md#connect-codex-claude-code-or-another-mcp-client) · [Timing and accuracy](docs/reference.md#how-the-benchmark-handles-accuracy-and-timing) · [Development](docs/reference.md#development-checks) · [Credits](docs/reference.md#benchmark-provenance)
