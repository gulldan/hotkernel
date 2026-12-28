# Can a different serving configuration handle more requests?

`optimize_serving` compares local vLLM and SGLang configurations on one GPU.
The first engine's tuned configuration sets the baseline. HotKernel varies CUDA
graph sizes, scheduling and the number of prompt tokens processed per batch.
It tests vLLM with and without a dedicated compile size for the concurrency limit
and Q/K normalization fused with rotary position encoding. These are requested
settings. The backend determines which layer patterns can actually be fused.
It runs the experiments locally and leaves your live service unchanged.

## Prepare a representative workload

Use the model's tokenizer and chat template once, including the generation prompt.
Keep the mix of short and long prompts and output limits you expect in production.
This example shows the file shape with illustrative token IDs.

```json
{
  "eos": 7,
  "warm": [{"id": "warmup", "prompt": [1, 30, 56], "limit": 16}],
  "queries": [
    {"id": "brief", "prompt": [1, 52, 12], "limit": 64},
    {"id": "long", "prompt": [1, 46, 81, 92, 25], "limit": 512}
  ]
}
```

Set `eos` to the model's end-of-sequence token ID. Each `prompt` must be a nonempty
list of token IDs. Keep both IDs and prompt sequences unique across the two arrays.
The prompt length plus the maximum number of generated tokens (`limit`) must fit
within `max_model_len` (default 4,096). Include at least one warmup request.
For a 120-request test at concurrency 16, put all 120 in `queries` and use separate
warmups. The two-query illustration only supports concurrency 1 or 2.

## Run on the GPU host

Use a local checkpoint, a GPU with BF16 support and an environment for each engine.
Set these variables before starting the CLI or MCP server. Each interpreter defaults
to `HOTKERNEL_PYTHON` if its engine-specific variable is unset.

```sh
export HOTKERNEL_VLLM_PYTHON=/opt/vllm/bin/python
export HOTKERNEL_SGLANG_PYTHON=/opt/sglang/bin/python
hotkernel --offline optimize-serving /models/LFM2.5-350M /data/requests.json \
  --engines vllm sglang --concurrency 16 --repeats 2 --summary \
  --save results/serving.json --html results/serving.html
```

For MCP guidance, request `bottleneck(kind="serving", target="/data/requests.json")`.
The agent can then run the same experiment and render the saved result offline.

```python
optimize_serving(model="/models/LFM2.5-350M", workload="/data/requests.json",
                 engines=["vllm", "sglang"], concurrency=16, repeats=2,
                 save="results/agent.json")
report_results(results=["results/agent.json"], output="results/agent.html")
```

Clients that subscribe to MCP progress receive the configuration name and
request rate after each trial. Progress messages omit prompt and response tokens.

Choose fresh paths. To retain raw output tokens, supply `evidence_dir` with a new,
private directory. Treat tokens as sensitive text. The default timeout is 600 seconds
per configuration. Use a single engine in `engines` to tune it on its own.

By default, vLLM reserves 1,024 MiB for its key/value cache. Change this with
`kv_cache_mib` or pass `null` (CLI `--auto-kv-cache`) to let vLLM size the cache.
`memory_fraction` defaults to 0.23 for SGLang and vLLM automatic sizing. A fixed
cache takes precedence in vLLM. Neither setting caps total process memory.
SGLang uses at least 40,960 token slots. Check free GPU memory before running.

## Decide whether to switch

Recommend `selected` only when `status="confirmed"`. All three conditions must hold.

* Greedy BF16 generation repeats exactly on the baseline. Every candidate response
  matches the baseline token for token, including the end token when present.
* Each measured pass completes at least 3% more requests per second than the
  corresponding baseline pass (default `min_speedup=1.03`).
* The time to complete 95% of requests, pooled across passes, stays the same or falls.

If a candidate passes, HotKernel repeats the baseline after the search to check
for performance drift. A recommendation must pass against both baseline runs.
The second run must reproduce the first run's outputs.

A response that reaches its token limit without an end token counts as a limit hit.
Exact agreement covers only the generated tokens. Concurrent batches can change
even greedy outputs. The report also counts how many prompts with stable baseline
answers still match on every candidate pass. If the baseline varies or a
trial fails, its timing cannot establish a quality-preserving gain. Exact agreement
applies only to the measured workload. Verify on fresh traffic before deploying.
