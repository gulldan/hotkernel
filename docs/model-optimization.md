# Choosing a model precision with HotKernel

Use `optimize_model` for a trusted inference workload with a measurable task score. One call profiles the FP32 baseline, tries the requested implementations, checks their scores and times, then verifies one finalist on held-out batches. Only `status="confirmed"` supports a speedup claim. Otherwise keep the reference.

The tool runs code supplied by the workload. It does not edit serving code, replace model weights on disk or deploy an implementation.

## How HotKernel chooses formats

Omit `precisions` to use the GPU selected by the workload after `prepare_optimization()`. The FP32 reference stays fixed. The FP32 candidate can use a different implementation at the same precision. HotKernel adds FP16, FP8 and INT8 candidates when its Tensor Core table lists a native path.

| Recorded GPU | Automatic candidates |
| --- | --- |
| Turing SM 7.5 and Ampere SM 8.0, 8.6, 8.7 | FP32, FP16, INT8 |
| Ada SM 8.9 and Hopper SM 9.0 | FP32, FP16, FP8, INT8 |
| Blackwell SM 10.0, 12.0, 12.1 | FP32, FP16, FP8, INT8 |
| Blackwell SM 10.3 | FP32, FP16, FP8 |
| Unlisted target | FP32 |

Inspect `precision_plan` on each GPU returned by `gpu_info`. Set `precisions=["fp16", "fp8"]` or `--precisions fp16 fp8` to test specific implementations, including custom fallback kernels. The list keeps its order. An implementation can still report `unsupported` or fail during measurement.

Inspect `architecture.skipped` for automatic exclusions and `trials` for actual results. When a matrix kernel dominates, `architecture.advice` in the search and `diagnosis.architecture` in the model profile explain an experiment for that GPU. A confirmed run uses the finalist's profile. On a saved file, `suggest_optimizations` uses the recorded device. A kernel named `ampere_sgemm` can run on Ada. For Nsight Compute each launch has its own compute capability and counters. An unknown target never justifies a precision recommendation.

## Try multilingual E5 offline

Set `HOTKERNEL_PYTHON` to the CUDA-enabled Python interpreter containing PyTorch, Triton and Transformers. The adapter was exercised on an RTX 4090 with PyTorch 2.11.0+cu128, Triton 3.6.0 and Transformers 5.22.2. Keep the HotKernel environment separate.

Use a local `intfloat/multilingual-e5-base` checkpoint and a UTF-8 JSON array of paired sentences, each with `en` and `ru` string fields. For example, export the `en-ru` column of the `haoranxu/FLORES-200` English–Russian test parquet file with PyArrow. Keep models, data and reports local.

```sh
export HOTKERNEL_PYTHON=/path/to/gpu-venv/bin/python
export MODEL=/path/to/multilingual-e5-base
export PAIRS=/path/to/pairs.json

uv run hotkernel --offline optimize examples/e5_search.py \
  --max-loss 0 --min-agreement 0.95 \
  --save results/e5-search.json --html results/e5-search.html --summary \
  --args --model "$MODEL" --pairs "$PAIRS" --batch 16
```

Place `--args` last. For a harder check add `--prefix-words 5` after the model arguments and use fresh output paths. The first 128 pairs form the development set by default. Change the boundary with `--split`. Each split builds its own FP32 document index in each direction. Index construction, model loading, graph capture and scoring are outside the timed call. The timed path starts with input strings and ends when the top five IDs and scores reach the CPU. The last batch in each direction can be smaller. It counts in both quality and timing.

The E5 adapter concatenates query, key and value projections per layer. It packs unpadded tokens, bounds attention by sentence and replays a CUDA graph sized for the current batch. Long or partial batches run eagerly. Pooling, layer normalization, the reference indexes and ranking use FP32. FP16 runs dense layers and attention in half precision. FP8 uses E4M3 operands and FP32 accumulation output. INT8 uses signed operands and INT32 output. Both 8-bit variants quantize activations per row, scale weights per output channel, apply scales and bias, and use FP16 attention. These are mixed-precision paths. Runtime quantization is timed.

The fast path relies on PyTorch CUDA operators including `_efficient_attention_forward`, `_scaled_mm` and `_int_mm`. Hardware and build support vary. Recheck the installed combination with `"$HOTKERNEL_PYTHON" scripts/check_e5.py "$MODEL"`. An unavailable or failed candidate cannot win. Check the implementation label and the kernels in `holdout.profile` before attributing a gain to hardware.

## Run the cycle from an MCP client

Request the `bottleneck` prompt with `kind="optimize"` or call the tools directly. The following values are tool arguments. File paths belong to the server.

```python
optimize_model(
    script="examples/e5_search.py",
    args=["--model", "/models/e5", "--pairs", "/data/pairs.json", "--batch", "16"],
    max_loss=0.0,
    min_agreement=0.95,
    save="results/precision.json",
)
explain_result(result_file="results/precision.json")
suggest_optimizations(result_file="results/precision.json")
report_results(results=["results/precision.json"], output="results/precision.html")
```

Read `structuredContent` and check `error`, `status`, `selected`, `holdout.quality` and `holdout.timing`. Give the user the measured holdout result, both scores and any loss of agreement. Inspect `diagnosis.finalist` for remaining costs. The follow-up suggestion uses the confirmed profile by default. If there is no winner it returns to the reference. A secondary profiling failure is recorded in `profile_error`.

### How to read quality

- `max_loss` is the largest permitted absolute drop in **each** average task score on **each** split. Zero is the default. A value of 0.001 permits a drop of 0.1 percentage points.
- E5 reports the fraction of translations ranked first (`hit1`), the fraction found in the first five (`hit5`) and mean reciprocal rank within five (`mrr5`, zero for a miss).
- A correct translation can stay first while nearby results trade places. `same_top1` compares first IDs and `ranked_top5` requires all five IDs in the same order. `min_agreement` sets a separate floor for **each** comparison. Zero disables this additional gate. A positive floor requires agreement data. Choose 1 for exact list agreement.
- Pick tolerances before the search. Reusing a validation set for repeated tuning weakens the evidence. Reserve a fresh set for final release evaluation.

## Adapt another model

Supply a Python script defining `prepare_optimization()`. It runs once under `torch.inference_mode()` in the workload interpreter. Return an object with the following interface.

| Member | Contract |
| --- | --- |
| `development`, `heldout` | Lists containing an even number of batches, at least six per split. Each batch is a nonempty list or tuple of globally unique string sample IDs. Keep text and label leakage out of both sets. |
| `prepare(precision)` | Return a callable accepting a tuple of IDs. Support `"baseline"` for the fixed FP32 reference and the precision names you offer. The candidate callable must expose a nonempty `backend` string. Raise `NotImplementedError` for unsupported paths. |
| `score(batch, output)` | Return a dictionary mapping each metric to a list of finite numbers in [0, 1], one per ID. Higher is better. |
| `agreement(reference, candidate)` | Optional. Same dictionary shape for per-sample agreement. Required when the minimum is positive. |
| `label` | Optional short workload name for the report. |

Keep the reference immutable and give each call fresh inputs. Share the same preprocessing contract and weights across variants. Exclude any service, queueing or calibration costs from claims unless those operations are part of the callable. Do not cache answers between calls.
Return outputs that support Python deep copying. The first response in each pair is copied outside
the timer to prevent reuse of a shared output buffer. HotKernel records the reference scores
on development inputs before trying any candidate and checks them again before confirmation.

HotKernel warms each implementation on development inputs, synchronizes CUDA and alternates the two execution orders on successive batches. It resamples blocks of two pairs 5,000 times. A candidate must pass the quality checks, run faster in both orders and have a 95% speedup interval entirely above one. Among eligible candidates the lowest mean candidate latency wins. The same backend is prepared again for one held-out comparison. A failed confirmation keeps the baseline. Raw samples, timing intervals, metric deltas and failures remain in the saved JSON. Shared GPU load can still change timings between runs.
