# Choosing a model implementation with HotKernel

Use `optimize_model` for a trusted inference workload with a measurable task score. One call profiles a fixed reference, tries the requested implementations, checks their scores and times, then verifies one finalist on held-out batches. Only `status="confirmed"` supports a speedup claim. Otherwise keep the reference.

The tool runs code supplied by the workload. It does not edit serving code, replace model weights on disk or deploy an implementation.

## How HotKernel chooses formats

Omit `precisions` to use the adapter’s `default_variants` if provided. Otherwise HotKernel chooses formats for the GPU selected after `prepare_optimization()`. The default reference for this search is FP32. The FP32 candidate can use a different implementation at the same precision. HotKernel adds FP16, FP8 and INT8 candidates when its Tensor Core table lists a native path.

| Recorded GPU | Automatic candidates |
| --- | --- |
| Turing SM 7.5 and Ampere SM 8.0, 8.6, 8.7 | FP32, FP16, INT8 |
| Ada SM 8.9 and Hopper SM 9.0 | FP32, FP16, FP8, INT8 |
| Blackwell SM 10.0, 12.0, 12.1 | FP32, FP16, FP8, INT8 |
| Blackwell SM 10.3 | FP32, FP16, FP8 |
| Unlisted target | FP32 |

An adapter with `compensated_fp16 = True` also gets a `fp16x3` trial when the GPU supports native FP16. This algorithm uses three FP16 products to approximate a matrix product with FP32 inputs. The search lists it separately from native hardware types.

Inspect `precision_plan` on each GPU returned by `gpu_info`. Set `precisions=["fp16", "fp8"]` or `--precisions fp16 fp8` to test specific implementations, including custom fallback kernels. The list keeps its order. An implementation can still report `unsupported` or fail during measurement.

Inspect `architecture.skipped` for automatic exclusions and `trials` for actual results. When a matrix kernel dominates, `architecture.advice` in the search and `diagnosis.architecture` in the model profile explain an experiment for that GPU. A confirmed run uses the finalist's profile. On a saved file, `suggest_optimizations` uses the recorded device. A kernel named `ampere_sgemm` can run on Ada. For Nsight Compute each launch has its own compute capability and counters. An unknown target never justifies a precision recommendation.

## Check LFM2 generation offline

Use [LiquidAI/LFM2.5-350M](https://huggingface.co/LiquidAI/LFM2.5-350M) from a local directory. The workload interpreter needs native CUDA BF16 support, Transformers with the LFM2 hybrid cache API and PyTorch. The fused variant also uses Triton. Tested on an RTX 4090 with PyTorch 2.11.0+cu128, Transformers 5.22.2 and Triton 3.6.0. No network access or external model code is needed once the checkpoint and dependencies are available.

Provide a UTF-8 JSON array of strings. With the defaults, each string must have at least 25 tokens including any leading special token. The first 24 form a prompt, the 25th gives its next-token label. Use unique tokenized prefixes. The first 48 strings form the development set. Both splits require an even number of prompts and at least six each. Keep a fresh set for confirmation after tuning.

```sh
export HOTKERNEL_PYTHON=/path/to/gpu-venv/bin/python
export MODEL=/models/LFM2.5-350M
export TEXTS=/data/texts.json

"$HOTKERNEL_PYTHON" scripts/check_lfm.py --model "$MODEL" --texts "$TEXTS"
for n in 1 32; do
  uv run hotkernel --offline optimize examples/lfm_generate.py \
    --max-loss 0 --min-agreement 1 --summary \
    --save "results/lfm-$n.json" --html "results/lfm-$n.html" \
    --args --model "$MODEL" --name LFM2.5-350M --texts "$TEXTS" --tokens "$n"
done
```

For MCP, call `optimize_model` twice with `script="examples/lfm_generate.py"` and the workload arguments above in `args`. Use a fresh `save` path per run. Pass both saved paths to `report_results` to switch between them offline.

| Run | What the measurement includes |
| --- | --- |
| `--tokens 1` | Prompt processing and first greedy token selection. Check median and P95 time to first token. |
| `--tokens 32` | Prompt processing, first token and 31 cached decode steps. Tokens/s counts all 32 output tokens and includes prompt processing. |

One prompt starts on the GPU. The timed call ends after the generated IDs are ready on that device. Setup, graph capture, tokenization, network latency, queueing, host transfers and quality checks are outside the measurement. The fixed-length graph completes the entire request before returning. The one-token run measures a separate workload. It does not measure streaming latency of the longer graph. The example accepts 1 to 64 output tokens to bound graph size. It continues past EOS to make the amount of work identical. Do not count this as a serving benchmark with variable answer lengths.

- The BF16 Transformers reference uses the KV and convolution caches and computes vocabulary logits only for the last position.
- `cuda-graph` replays that complete greedy request with a fresh cache each time. It reuses the captured shape. The graph belongs to one caller at a time.
- `cuda-graph-fused` adds packed feed-forward projections, precomputed rotary embeddings, a three-tap convolution with an in-place state update and a fused RMSNorm scaling step during decode. It preserves the reference reduction order and keeps attention in Transformers. This variant needs at least two output tokens.
- `next_token_accuracy` measures the first generated token against the source text. `exact_sequence` compares **every generated ID** with the reference, including any EOS. One mismatch rejects the candidate even if next-token accuracy is unchanged. These checks say nothing about sampling, untested inputs or the factual correctness of an answer.

If the finalist profile reports missing copy events, run `analyze_model` on the same script in a fresh worker. Append `["--profile-variant", selected]` to the original `args`, where `selected` is the confirmed variant. This profiles only the first development prompt. Retain the original paired timings and quality decision.

Use `profile` with Nsight Systems and `nsys_cuda_graph_trace="node"` to count the kernels inside replay. One graph launch can execute thousands of kernels. Check host copies and device copies separately. If matrix-vector products dominate, test multiple **ready** requests separately for throughput. A different batch shape can change BF16 rounding and the entire continuation. Check each sequence against its individual reference before recommending batching.

## Try multilingual E5 offline

Set `HOTKERNEL_PYTHON` to the CUDA-enabled Python interpreter containing PyTorch, Triton and Transformers. The adapter was exercised on an RTX 4090 with PyTorch 2.11.0+cu128, Triton 3.6.0 and Transformers 5.22.2. Keep the HotKernel environment separate.

Use a local `intfloat/multilingual-e5-base` checkpoint and a UTF-8 JSON array of paired sentences, each with `en` and `ru` string fields. For example, export the `en-ru` column of the `haoranxu/FLORES-200` English–Russian test parquet file with PyArrow. Keep models, data and reports local.

```sh
export HOTKERNEL_PYTHON=/path/to/gpu-venv/bin/python
export MODEL=/path/to/multilingual-e5-base
export PAIRS=/path/to/pairs.json

uv run hotkernel --offline optimize examples/e5_search.py \
  --max-loss 0 --min-agreement 1 \
  --save results/e5-search.json --html results/e5-search.html --summary \
  --args --model "$MODEL" --pairs "$PAIRS" --batch 16 --score-atol 0.000002
```

Place `--args` last. For a harder check add `--prefix-words 5` after the model arguments and use fresh output paths. The first 128 pairs form the development set by default. Change the boundary with `--split`. Each split builds its own FP32 document index in each direction. Index construction, model loading, graph capture and scoring are outside the timed call. The default `--io host` path starts with input strings and ends when the top five IDs and scores reach the CPU. The last batch in each direction can be smaller. It counts in both quality and timing.

In host mode the packed encoder uploads the tokens, positions and boundaries together. Top-five IDs and scores share a single download buffer. Use `--io cuda` only for a pipeline that already has tokenized inputs in GPU memory and consumes results there. Both models receive preloaded inputs, compute fresh rankings and return CUDA tensors. Timing includes waiting for completion. It excludes tokenization, upload and the later CPU checks. Compare speeds only within the same I/O mode.

The E5 adapter concatenates query, key and value projections per layer. It packs unpadded tokens, bounds attention by sentence and replays a CUDA graph sized for the current batch. Long or partial batches run eagerly. Pooling, layer normalization, the reference indexes and ranking use FP32. FP16 runs dense layers and attention in half precision. FP8 uses E4M3 operands and FP32 accumulation output. INT8 uses signed operands and INT32 output. Both 8-bit variants quantize activations per row, scale weights per output channel, apply scales and bias, and use FP16 attention. These are mixed-precision paths. Runtime quantization is timed.

The `fp16x3` path splits weights and activations into an FP16 leading term and a scaled residual. It adds the main product and both cross products with FP32 accumulation, omitting the product of the residuals. It keeps FP32 attention, uses FP32 for short feed-forward reductions and fuses the expansion with GELU. A single kernel combines each residual addition and layer normalization. This approximation can change scores or break ties. Check it on your data.

The fast path relies on PyTorch CUDA operators including `_efficient_attention_forward`, `_scaled_mm` and `_int_mm`. Hardware and build support vary. Recheck the installed combination with `"$HOTKERNEL_PYTHON" scripts/check_e5.py "$MODEL"`. An unavailable or failed candidate cannot win. Check the implementation label and the kernels in `holdout.profile` before attributing a gain to hardware.

## Compare fused ONNX Runtime and PyTorch

Install `onnx` and `onnxruntime-gpu` in the CUDA workload environment. They are optional. Check that the provider matches the installed CUDA and cuDNN libraries. The example was exercised with ONNX 1.24.0 and ONNX Runtime GPU 1.32.0 on an RTX 4090.

```sh
"$HOTKERNEL_PYTHON" scripts/check_e5.py "$MODEL" --onnx
uv run hotkernel --offline optimize examples/e5_search.py \
  --precisions fp32 fp16x3 onnx-fp32 onnx-fp16 fp16 \
  --max-loss 0 --min-agreement 1 --summary \
  --save results/engines.json --html results/engines.html \
  --args --model "$MODEL" --pairs "$PAIRS" --batch 16 --score-atol 0.000002
```

The two ONNX modes are explicit experiments. They build the 12 transformer blocks in memory using the local checkpoint. Each block combines the query, key and value projections and uses [SkipLayerNormalization and BiasGelu](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md). PyTorch computes embeddings, mean pooling, normalization and retrieval on the GPU.

FP16 uses PackedAttention. The token offsets and unpadded inputs travel in one upload. FP32 uses Attention with a dense mask. This costs extra work on padding but avoids [a synchronous flag read in the unfused PackedAttention path](https://github.com/microsoft/onnxruntime/blob/main/onnxruntime/contrib_ops/cuda/bert/packed_attention_impl.cu#L46-L80) in each layer. Check the actual copies on the installed version with Nsight Systems. With host input, look for one upload and one download per call. With CUDA input, check for zero host transfers.

The [CUDA execution provider](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html) binds GPU buffers on a dedicated stream. Events order the inputs and outputs across streams. CPU fallback and TF32 are disabled. Session initialization and weight packing are outside timing. Check top-five agreement independently for FP16, even if hit rates are unchanged.

## Export E5 to ONNX or TensorRT

Use the same local checkpoint as the search. The export includes token and position embeddings, all 12 transformer layers, masked mean pooling and L2 normalization. Keep the tokenizer, document index and top-five retrieval in the caller.

Install `onnx` in the workload interpreter. For `.plan` files, add the TensorRT Python bindings and libraries that match the GPU and CUDA installation. We tested TensorRT 11.5.0.63 for CUDA 13 on an RTX 4090. Use the [NVIDIA installation guide](https://docs.nvidia.com/deeplearning/tensorrt/latest/installing-tensorrt/overview.html) when selecting packages. After setup, both commands run offline. They refuse to overwrite an existing file.

```sh
"$HOTKERNEL_PYTHON" scripts/export_e5.py --model "$MODEL" --output results/e5.onnx
"$HOTKERNEL_PYTHON" scripts/export_e5.py --model "$MODEL" --output results/e5.plan --max-batch 16
```

The ONNX file uses standard opset 17. Both commands default to FP32. With `--precision fp16`, embeddings, linear layers and attention use FP16 while residual sums, layer normalization and pooling use FP32. Test both precisions on the intended task before using the result. A high cosine similarity can still change the order of near ties.

| Name | Type and shape | Meaning |
| --- | --- | --- |
| `input_ids` | INT32 [batch, length] | Tokenize with the local XLM-R tokenizer. Use the same text prefixes, include special tokens, truncate at 512 and pad on the right with ID 1. |
| `position_ids` | INT32 [batch, length] | Count non-padding IDs starting at 2. Set every ID 1 position to 1, including a literal padding token in the text. |
| `attention_mask` | INT32 [batch, length] | Use the tokenizer mask. Mark real tokens with 1 and added padding with 0. Each row needs a real token. |
| `embeddings` | FP32 [batch, 768] | Unit vectors in input order. |

Build a TensorRT plan on the deployment GPU. The profile accepts 1 through `--max-batch` rows and lengths 1 through 512. Its tuning point is the configured maximum batch at 32 tokens. Rebuild when changing the runtime or target GPU. Load only plans you trust. A separate export recompiles the graph and may choose different kernels, so recheck the file used for deployment.

### Compare the same graph on CUDA

For ONNX Runtime, `--portable-onnx` selects the full standard export in place of the default Microsoft fused blocks. TensorRT always uses the full export. The search constructs the graphs and plans in memory and writes only the requested measurements. Each TensorRT finalist reuses its own serialized plan with a fresh execution context. Compilation and warmup are outside the timing window.

```sh
"$HOTKERNEL_PYTHON" scripts/check_e5.py "$MODEL" --onnx --tensorrt
uv run hotkernel --offline optimize examples/e5_search.py \
  --precisions fp32 fp16x3 onnx-fp32 onnx-fp16 trt-fp32 trt-fp16 \
  --max-loss 0 --min-agreement 1 --summary \
  --save results/runtime.json --html results/runtime.html \
  --args --model "$MODEL" --pairs "$PAIRS" --batch 16 --portable-onnx --score-atol 0.000002
```

Both engines use explicit CUDA buffers and disable TF32. TensorRT accepts GPU inputs on a dedicated stream. Host mode uploads all three aligned tensors together and downloads only the top-five IDs and scores. For a pipeline that already consumes and returns CUDA tensors, measure `--io cuda` separately.

### Latency and queue throughput

Run each configuration with fresh output paths. Keep the same texts, direction, quality limits and index for each comparison.

| Workload argument | Timed comparison |
| --- | --- |
| `--batch 1` | One request at a time on both paths. Short single requests can replay a CUDA graph up to 128 tokens. |
| `--batch 16` | The same batch on both paths, including any partial batch. |
| `--batch 16 --compare-serial` | Independent FP32 requests served one by one versus the same ready requests processed in one batch. Both return ordered results to the CPU. |

Use at least three batches per language in each split. For example, testing up to 128 requests per batch needs at least 257 sentence pairs in each split. Keep the split fixed across batch sizes.

The queue experiment requires host input. Waiting for requests to arrive is excluded. Report this gain as throughput relative to serial service. It includes the benefit of batching. The chart and `serial_baseline` identify this comparison. Throughput is the number of samples divided by the total time of all measured batches, including the final partial ones. Use the matched-batch experiment to isolate execution speed.

## Run the cycle from an MCP client

Request the `bottleneck` prompt with `kind="optimize"` or call the tools directly. The following values are tool arguments. File paths belong to the server.

```python
optimize_model(
    script="examples/e5_search.py",
    args=["--model", "/models/e5", "--pairs", "/data/pairs.json", "--batch", "16",
          "--portable-onnx", "--score-atol", "0.000002"],
    precisions=["fp32", "fp16x3", "onnx-fp32", "onnx-fp16", "trt-fp32", "trt-fp16"],
    max_loss=0.0,
    min_agreement=1,
    save="results/precision.json",
)
explain_result(result_file="results/precision.json")
suggest_optimizations(result_file="results/precision.json")
report_results(results=["results/precision.json"], output="results/precision.html")
```

Read `structuredContent` and check `error`, `status`, `selected`, `holdout.quality` and `holdout.timing`. Give the user the measured holdout result, both scores and any loss of agreement. Inspect `diagnosis.finalist` for remaining costs. The follow-up suggestion uses the confirmed profile by default. If there is no winner it returns to the reference. A secondary profiling failure is recorded in `profile_error`.

### Where the time went

Compare `profile.movement` and `holdout.profile.movement` or open **Data movement** in the offline report. Both profiles use the same warmed development batch. The latency and quality check uses separate held-out samples. Counts and times are per model call.

- `device` separates kernel launches from memory fills. Kernel counts include copy kernels. The profile records the top CUDA event separately from the total count.
- `transfers` groups CUDA copy events by direction. `copy_kernels` tracks observed copy kernels separately. Use Nsight Systems with CUDA graph node tracing to verify the launches and bytes. If a model search sees more CUDA copy API calls than recorded transfer events, it profiles the same development batch once more. Check `movement.previous_warning` for the initial mismatch and `movement.warning` for an unresolved discrepancy. This retry never changes the timed pairs.
- `synchronizations` covers explicit wait calls inside the profiled region. Blocking memory copies and unobserved waits can also cost time.
- `materializations` groups tensor copies, clones and conversions. A copy operation may include a transfer or a copy kernel. Times overlap.
- `views` counts metadata operations without linked GPU work. Graph replay hides some CPU operations. A view alone does not establish that bytes moved.

### How to read quality

- `max_loss` is the largest permitted absolute drop in **each** average task score on **each** split. Zero is the default. A value of 0.001 permits a drop of 0.1 percentage points.
- E5 reports the fraction of translations ranked first (`hit1`), the fraction found in the first five (`hit5`) and mean reciprocal rank within five (`mrr5`, zero for a miss).
- A correct translation can stay first while nearby results trade places. `same_top1` compares first IDs and `ranked_top5` requires all five IDs in the same order. `min_agreement` sets a separate floor for **each** comparison. Zero disables this additional gate. A positive floor requires agreement data. Choose 1 for exact list agreement.
- In this example `--score-atol 0.000002` adds a check on the largest absolute score difference among all five positions per query. With `min_agreement=1`, every query must meet that limit and match all five IDs in order. Use `--score-atol 0` to require numerically equal scores. Without `--score-atol`, agreement covers IDs only.
- Pick tolerances before the search. Reusing a validation set for repeated tuning weakens the evidence. Reserve a fresh set for final release evaluation.

## Adapt another model

Supply a Python script defining `prepare_optimization()`. It runs once under `torch.inference_mode()` in the workload interpreter. Return an object with the following interface.

| Member | Contract |
| --- | --- |
| `development`, `heldout` | Lists containing an even number of batches, at least six per split. Each batch is a nonempty list or tuple of globally unique string sample IDs. Keep text and label leakage out of both sets. |
| `prepare(precision)` | Return a callable accepting a tuple of IDs. Support `"baseline"` for the fixed reference and the variant names you offer. The candidate callable must expose a nonempty `backend` string. Raise `NotImplementedError` for unsupported paths. |
| `score(batch, output)` | Return a dictionary mapping each metric to a list of finite numbers in [0, 1], one per ID. Higher is better. |
| `agreement(reference, candidate)` | Optional. Same dictionary shape for per-sample agreement. Required when the minimum is positive. |
| `label`, `reference_label` | Optional short workload name and reference description. The default reference label is FP32. |
| `default_variants` | Optional list or tuple of distinct supported variant names. Explicit `precisions` override these defaults. |
| `require_exact_agreement` | Set to `True` to enforce `min_agreement=1` on every agreement metric. The adapter defines what counts as a match. |
| `generated_tokens_per_sample` | Optional positive integer for fixed-length generation only. Use a single pretokenized GPU prompt per batch. Include prefill and return GPU results. |

Keep the reference immutable and give each call fresh inputs. Share the same preprocessing contract and weights across variants. Exclude any service, queueing or calibration costs from claims unless those operations are part of the callable. Do not cache answers between calls.
Return outputs that support Python deep copying. The first response in each pair is copied outside
the timer to prevent reuse of a shared output buffer. HotKernel records the reference scores
on development inputs before trying any candidate and checks them again before confirmation.

HotKernel warms each implementation on development inputs, synchronizes CUDA and alternates the two execution orders on successive batches. It resamples blocks of two pairs 5,000 times. A candidate must pass the quality checks, run faster in both orders and have a 95% speedup interval entirely above one. Among eligible candidates the lowest mean candidate latency wins. The same backend is prepared again for one held-out comparison. A failed confirmation keeps the baseline. Raw samples, timing intervals, metric deltas and failures remain in the saved JSON. Shared GPU load can still change timings between runs.
