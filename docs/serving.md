# Can a different serving configuration handle more requests?

For short answers copied from a document collection, [tune context and passage count](retrieval.md) against labeled questions.


1. Run `analyze_serving` on the exact input tokens. This costs no GPU time.
2. Check whether the reference repeats its own answers. If it varies, try batch
   invariance on the same model and compare both engines under that policy.
3. Use a cache trial for shared input or a tuning trial for scheduling and decode.
   Check the complete response, including time after the first token.
4. Keep the reference unless the improvement survives a second baseline run.
   Score correctness on a separate task with known answers before deployment.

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

## Measure small models on real tasks

Start with an authorized sample from the target app. Keep chat history, system
instructions, tools and documents intact. If traffic is unavailable, use held-out
public data and publish the mix. Equal task counts give each task coverage. Overall
rates then describe that mix only. Weight a separate run by production frequencies
when those are known.

| Task family | Example sources | Quality check |
| --- | --- | --- |
| Assistant, chat history, reply drafting, rewriting | OpenAssistant, HH-RLHF, DialogSum | Review helpfulness, fidelity and tone on held-out conversations |
| Support routing, spam filtering, sentiment | BANKING77, SMS Spam Collection, IMDb | Class accuracy, per-class errors and the majority-class baseline |
| Name extraction, tool selection | CoNLL-2003, tool-plannings | Parse the required structure and compare every field without executing tools |
| Translation, chat and news summaries | OPUS Books, DialogSum, Multi-News | Compare references and review omissions and invented facts |
| Meeting notes, report briefs | QMSum, GovReport | Check decisions, numbers and actions against complete source documents |
| Document questions, multi-hop questions | SQuAD, MultiFieldQA, HotpotQA | Exact answers and word overlap with held-out references |

Choose realistic output limits per task. Classifiers often need just a label.
Check how many summaries stop at the limit. An output that repeats exactly can
still be incorrect or incomplete.

### Prepare local messages

From the repository root, use a local checkpoint with a supported chat template.
The source JSON has separate `warm` and `queries` arrays. Each entry needs `id`,
`messages` in the model's chat format and a positive `limit`. Give each measured
entry a short public `category`. Include optional `tools` for function calling.
End each chat immediately before the answer to measure. Keep the reference
answer outside the messages. The script drops extra metadata and never executes tools.

```sh
uv run --with transformers --with jinja2 python scripts/prepare_serving.py \
  /models/assistant /data/chats.json /data/requests.json --context 32768
hotkernel --offline analyze-serving /data/requests.json --summary
```

The tokenizer runs locally with remote code disabled. Use `uv run --offline` once
the dependencies are cached. The script rejects overflow without clipping the
question or adding padding. Use `--eos` if the template needs a different single
stop token. Keep the tokenizer revision, input hash and references for scoring.
Treat token IDs as private data.

### Separate everyday traffic from context limits

1. Read the published context window for this checkpoint. Check `context.input_p50`,
   `input_p95`, `input_max` and `max_requested` from `analyze_serving`. The last value
   is the largest **per-request** sum of prompt length and output allowance.
2. Test the same mix with one active request, then under sustained concurrency.
   Single-request GPU timings describe that GPU. Use a capture from the target
   phone to measure the mobile experience.
3. In a separate test, keep the questions, answers and reply budget fixed. Grow
   the library from the relevant passage alone through intermediate sizes to the
   full window using distinct real passages. Balance the evidence across beginning,
   middle and end. Run a burst of full windows separately to expose queueing.
4. Record the exact prompt and generated lengths. With a 32,768-token window,
   a 32,704-token prompt leaves 64 tokens for an answer. `metrics.max_used`
   counts the longest **observed** input plus generation, including a terminal
   token when present. `empty_outputs` counts responses containing just an end
   token. These still consume time and count as completed requests. `output_tokens` and `output_p50` exclude that token.
5. Test longer context limits separately. A position limit in a config alone
   cannot establish useful recall. If recall falls, try selecting passages
   locally. Include retrieval time and score the resulting answers again.

```sh
for cap in 1 16; do
  hotkernel --offline optimize-serving /models/assistant /data/requests.json \
    --engines vllm --experiment control --replay invariant --concurrency "$cap" \
    --max-model-len 32768 --repeats 3 --by-category --summary \
    --save "results/tasks-$cap.json" --html "results/tasks-$cap.html"
done
```

Size the cache for the model and available device memory before running this
example. A concurrency cap specifies how many requests can be in flight.
The scheduler may queue some of them. The task view pools individual response
times across passes. It does not divide overlapping requests into artificial
per-task throughput figures.


## Estimate cache reuse offline

`analyze_serving` accepts the same workload without `warm`. It also accepts repeated
prompts with different IDs. Set an optional string `scope` on each request to mark
isolation boundaries such as tenants or adapters. Omission places requests in the
same group. Never merge tenants to improve a hit rate. Replay one scope at a time
on a live engine, including warmup.

```sh
hotkernel --offline analyze-serving /data/requests.json \
  --block-sizes 16 32 64 832 --summary --html results/prefix.html
```

The report shows the largest possible saving in prompt tokens during **one cold
pass**. It always includes the token-level ceiling and any block sizes reported by
the engines. The block selector changes the estimate only. For example, if the
longest shared start is 49 tokens, a 64-token cache cannot reuse a block.

HotKernel sorts token sequences within each scope and counts the common starting
tokens in adjacent pairs. A shared start present in five prompts appears in four
adjacent pairs. With a block size of `B`, a match of length `n` contributes
`B * floor(n / B)` reusable tokens. Later matching text after a difference adds
nothing. The result is independent of arrival order. This assumes unlimited cache
space and sequential availability. Concurrency, eviction, partial blocks, model
state alignment and reprocessing the final token can reduce actual reuse. Generated
tokens, warmup and previous passes are outside this estimate.

If a shared system prompt or tool schema is part of the workload, keep its
serialization stable. Move volatile fields later only if the prompt still has the
same meaning. Treat a template change as a separate workload and rescore quality.
See the [KV Handbook](https://kvhandbook.tech/llms.txt) and its
[measurements](https://kvhandbook.tech/en/reference/benchmarks.md) for examples
of cache alignment, long-context reuse, FP8 cache trade-offs and stream pauses.
A warm, identical prompt is a different workload from mixed traffic.

## Run on the GPU host

Use a local checkpoint, a GPU with BF16 support and an environment for each engine.
Set these variables before starting the CLI or MCP server. Each interpreter defaults
to `HOTKERNEL_PYTHON` if its engine-specific variable is unset.

```sh
export HOTKERNEL_VLLM_PYTHON=/opt/vllm/bin/python
export HOTKERNEL_SGLANG_PYTHON=/opt/sglang/bin/python
hotkernel --offline optimize-serving /models/assistant /data/requests.json \
  --engines vllm sglang --concurrency 16 --repeats 2 --summary \
  --save results/serving.json --html results/serving.html
```

For MCP guidance, request `bottleneck(kind="serving", target="/data/requests.json")`.
The agent can inspect the workload, then run the same experiment and render the result offline.

```python
analyze_serving(workload="/data/requests.json", block_sizes=[16, 32, 64])
optimize_serving(model="/models/assistant", workload="/data/requests.json",
                 engines=["vllm", "sglang"], concurrency=16, repeats=3,
                 experiment="control", replay="invariant", seed=42,
                 save="results/agent.json")
suggest_optimizations(result_file="results/agent.json", limit=5)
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
Set `sglang_memory_fraction` (CLI `--sglang-memory-fraction`) to override the SGLang
static pool fraction independently. SGLang uses at least 40,960 token slots. Check free GPU memory before running.

### Use the official vLLM image

From a checkout on the Linux GPU host, pull the image once while online. The
launcher uses the pinned manifest digest of `vllm/vllm-openai:v0.36.0`. The host
needs `uv`, Docker and the NVIDIA Container Toolkit. Use a local Docker daemon.

```sh
docker pull vllm/vllm-openai@sha256:690e6f539ad5745f0637f6eb0aff180733778e80c3a15fbed66952b131456aa2
export HOTKERNEL_VLLM_PYTHON="$PWD/scripts/vllm_docker.py"
.venv/bin/hotkernel --offline optimize-serving /models/assistant /data/requests.json \
  --engines vllm --experiment control --replay invariant --concurrency 16 \
  --repeats 3 --summary --save results/image.json --html results/image.html
```

Set the same absolute launcher path in the MCP server environment to use the
image from `optimize_serving`. The container runs one worker with networking
disabled and no published ports. It uses the first GPU in `CUDA_VISIBLE_DEVICES`
(default 0) and the caller's numeric user and group. Give it a readable, trusted
local model. The launcher mounts the model and inputs read-only, including only
the blobs referenced by the selected Hugging Face snapshot. Only the trial output file
is writable on the host. Each container starts with a fresh compilation cache.
Allow extra startup time in `timeout`. Startup and warmup are outside the timed passes.

For Python workers use separate environments. These two releases require different
PyTorch versions. Let each engine resolve its own compatible packages.

```sh
uv venv --python 3.12 venvs/vllm
uv pip install --python venvs/vllm/bin/python --upgrade vllm==0.36.0
uv pip check --python venvs/vllm/bin/python
uv venv --python 3.12 venvs/sglang
uv pip install --python venvs/sglang/bin/python --upgrade sglang==1.0.1
uv pip check --python venvs/sglang/bin/python
export HOTKERNEL_VLLM_PYTHON="$PWD/venvs/vllm/bin/python"
export HOTKERNEL_SGLANG_PYTHON="$PWD/venvs/sglang/bin/python"
```

Keep the image digest or `uv pip freeze --python <engine-python>` with each set
of measurements. The image and PyPI package can ship different CUDA, PyTorch
or Transformers builds even at the same engine version. Recheck token equality
and throughput separately after upgrades.

## Choose trials for the GPU

Use `experiment="adaptive"` with `engines=["vllm"]` and `replay="invariant"`.
HotKernel checks reference repeatability and selects trials using the worker's
GPU capabilities and request timings. No Nsight installation is required.

```python
optimize_serving(model="/models/assistant", workload="/data/requests.json",
                 engines=["vllm"], experiment="adaptive", replay="invariant",
                 concurrency=16, repeats=4, seed=42, min_speedup=1.03,
                 save="results/adaptive.json")
report_results(results=["results/adaptive.json"], output="results/adaptive.html")
```

The equivalent CLI options are `--experiment adaptive --engines vllm --replay invariant`.
Read `architecture.device` and `architecture.trials[].phases`. If at least
half the total response time follows the first token, `architecture.priority`
is `decode`. HotKernel then tests the output layer before grouped prompt
processing when both qualify. First-token latency includes queueing and
the remaining time includes stream completion.

| Trial | What to check |
| --- | --- |
| Prompt processing | Try a different token budget or group BF16 projections to reuse weights across prompt rows. Check first-token latency and gaps between tokens. |
| Generation | Compare BF16 projection kernels and the query/key normalization and rotary embedding (RoPE) fusion switch. A compiler setting alone cannot confirm fusion. |
| Output layer | An extra FP8 copy of the output weights selects 32 candidates. The worker keeps the BF16 weights to rescore them. |

The CUDA trials require SM 80 or later and at least 96 KiB of shared memory
per block. The FP8 trial also requires SM 89 or later and a single-rank,
unpadded, bias-free output layer with compatible BF16 weights. Adaptive
trials use the full projection beyond 16 rows. An incompatible layer or
an unused kernel cannot qualify an experiment.

**Precision.** The top-level `precision` describes the BF16 reference.
`architecture.trials[].head` names the scoring method. Check
`trials[].runtime.projections` for the kernels that ran.
Both FP8 and [NVFP4](#compare-fp8-and-nvfp4) shortlists require greedy decoding.
They change sampling probabilities. On new prompts, either format can drop
the best token before BF16 rescoring. Compare replies with the full BF16
output layer on unseen prompts with known answers.

**Token budget.** HotKernel can run one extra trial with the leading eligible
configuration. It halves the per-step budget if at least half that trial's
response time followed the first token. Otherwise it doubles the budget.
Prompt lengths, context window and output limits stay fixed.

**Confirmation.** Use `selected` only when `status="confirmed"`. Report the
selected trial's initial rate and its `verification` rate from a fresh engine.
Both must pass the [same checks](#decide-whether-to-switch) against the
reference and `trials[0].recheck`. Read `diagnosis.comparison.restart` for
the second launch and `diagnosis.comparison.combined` for total requests
divided by total replay time. Compare ordinary continuous vLLM separately.

## Reduce first-token delay and test drafts

```python
optimize_serving(model="/models/assistant", workload="/data/requests.json",
                 engines=["vllm"], experiment="decode", replay="invariant",
                 require_faster_ttft=True, concurrency=16, repeats=4)
```

The client sends the same requests in the same order. The engine can admit
shorter waiting prompts first. Their token counts are the priorities. Queue
time counts toward first-token latency. Inspect long prompts separately
because a priority queue may delay them.

Set `queue_policy="tiered"` in MCP or `--queue-policy tiered` on the CLI with
`decode` or `full_vocab` to test one additional queue. HotKernel keeps the
leading configuration fixed, including the token budget and draft method.
If none passes, it tests the stable control with the new queue. A variable
control stops this comparison. Selection and restart checks stay the same.

The client sends an integer priority with each request to vLLM's standard
priority scheduler. Prompts up to a quarter of the step budget get the lowest
cost. Among larger prompts, longer inputs get a head start up to two budgets.
Each later submission adds a penalty. After twelve times the sequence limit,
a later request can no longer outrank an earlier waiting request. This bounds
overtaking in the queue. Actual wait time still depends on available capacity.
With `require_faster_ttft=true`, HotKernel rejects the tiered trial if the
median of its per-pass first-token p95 values for long inputs exceeds either
control. This check runs again on restart. It applies when the workload
has a distinct long-input group with at least two prompts.
The trial appears as
`Tiered queue` with `architecture.trials[].queue_policy` set to `tiered`.

The per-step budget fits the 95th percentile prompt length and one decode
slot per client, rounded up to 256 tokens and clamped to 512–4,096. On
SM 89 and later the search compares native vLLM prompt projections with
HotKernel CUDA projections, using the same greedy FP8 shortlist. Native
prefill keeps matrices over 16 rows on the engine's BF16 kernel.

With `require_faster_ttft=True`, the budget probe can start from a faster
queue for the first token. The two confirmed trials must differ only in
queue policy. In every paired pass and overall, first-token p95 must drop,
the throughput ratio (leader to alternative) must stay within the smaller
of 1.01 and `min_speedup`, and on-time throughput must hold if specified.
This changes only which budget to test. The winner still has to pass the
same checks after a restart.

On SM 80 through 88, the projection trial scores the full vocabulary in BF16.
On newer GPUs, HotKernel tests that path if every FP8 trial fails to run or
changes at least one output. It keeps the priority queue and token budget.
Both paths require at least 96 KiB of shared memory per block and a workload
that generates tokens after the first.

Two independent trials use the full BF16 output layer. GPU n-grams propose
up to three tokens and suffix matching proposes up to four. Both use only
the current request's history. Shared suffix history and prefix caching
are disabled. vLLM verifies the proposals, then HotKernel compares the
completed sequences with a separate invariant run. Unsupported options
or modified engine settings exclude the trial from selection.

On SM 120 and 121, HotKernel checks the leader after tuning the token budget.
If the fastest passing trial uses native prefill with FP8 ranking
(`DecodeWorker`), it runs one more trial with NVFP4 ranking. The scheduler
and token budget stay fixed.

### Reversible BF16 packing

In `adaptive` and `decode`, HotKernel retests the highest-ranked compatible
projection that passed the initial checks, even if a scheduler-only trial
ranked higher. It keeps the scheduler and output head fixed. The packed trial
must pass the same checks as every other candidate.

The CUDA kernel restores the BF16 bits in registers before multiplication.
It handles up to 16 rows during ordinary decoding and up to 64 during draft
verification. Storage uses 97 to 100 bytes per 64 weights. Each exception
table holds up to four distinct values.

For 32- and 64-column tiles on compatible NVIDIA devices, HotKernel first tries
storing the low byte intact. Four-bit codes select one of twelve common high
bytes or a local exception. A byte permutation assembles the original weights.
This path requires Triton 3.8 or later, compute capability 8.0 or later and
at least 96 KiB of configurable shared memory per block.

During draft verification, a four-warp byte-permutation kernel handles
33 to 48 rows as three groups of 16. All three reuse each decoded weight
tile. When there are fewer blocks than GPU multiprocessors, long reductions
can overlap up to four load stages for these 64-column tiles or eight for
32-column tiles. The device's shared memory limit bounds the pipeline depth.

Before enabling a layer, the worker checks both partial and aligned batches
at every 16-row boundary through 64 rows. This compiles the relevant Triton
variants before replay. If a projection changes any BF16 bits or Triton
reports insufficient resources, the layer keeps its original implementation.

One table of rare values can cover four or two consecutive 64-weight groups
of a channel. The worker lays out neighboring output tiles together at each
reduction step. It tries this layout with 32 columns or a full grid of 64-column
tiles, starting at 16 reduction steps. Wider tiles also support sharing across
adjacent rows. If a table overflows, the entire matrix is retried with another
layout, down to one table per group. The layouts use 97, 98 or 100 bytes per
group. Sharing counts are in units of 4,096 weights.

If the high bytes do not fit, HotKernel stores signs and mantissas directly
and encodes twelve consecutive exponents. Layers that fit neither format keep
their original path.

During draft verification, the decode worker splits prompts above 64 tokens
into row blocks that share each weight tile. Up to 192 or 320 rows, depending
on tile width, it reads the packed weights. Taller prompts use the original
weights, with the gate, up and SiLU steps in one kernel when SwiGLU is fused.
The row limits were measured on GB10. The worker warms up each block layout
with aligned and partial inputs for every weight shape and compares BF16 bits
against vLLM before serving. Other prompts keep the engine's persistent kernel.
The original weights remain available for longer prompts. The packed copy
adds 75.78% to 78.125% of the weight size of each packed layer. Check
`architecture.trials[].packing` for the layer count, distinct shapes dispatched
and extra buffer bytes. Shape counts include warmup and graph capture. Use a
warmed Systems trace to verify `_packed_linear` during the measured pass.
Buffer size excludes temporary workspace and allocator overhead.
The worker reserves any explicit KV budget and caps extra buffers at half the
remaining headroom. Shared weights, biased layers and LoRA are excluded.

The weight conversion is lossless. A change of compiler, GPU or tile shape
can still affect floating-point accumulation. HotKernel checks the compiled
projection against invariant vLLM and compares every output token after replay.
An FP8 or NVFP4 shortlist remains approximate.

### Score the full vocabulary

Use `experiment="full_vocab"` with `engines=["vllm"]` and `replay="invariant"`
when every token must remain eligible. This skips FP8 and NVFP4 ranking.
HotKernel compares arrival order with short prompts first, tests the prompt
budget and tries reversible weight packing on compatible BF16 projections.
vLLM scores all output tokens when verifying drafts, too.

The search still checks complete responses after a restart. Compare the
paired passes in `diagnosis.comparison.paired`. The speedup uses the total
time for both launches. `minimum_speedup` is the smallest per-pass ratio.
`faster_ttft_passes` counts passes with lower first-token p95 than the
corresponding control. The first-token gate uses each launch's pooled p95.

### Combine packing and suffix drafts

In `decode` and `full_vocab`, HotKernel can retest a leading packed decoder
with one or two draft tokens. The standalone suffix trial must have
repeated every reference response exactly. The scheduler and token budget
stay fixed. Each request draws proposals only from its own history.

For a draft of length *k*, the median response must exceed *k* output tokens.
Verifying a full batch needs `concurrency × (1 + k)` rows. This must fit both
the step budget and the 64-row limit. With 16 clients, the two tests need
32 and 48 rows. The worker can use packed projections and a shortlist
through 64 rows on this path.

Read `architecture.trials[].draft.max_tokens` alongside `packing` and `head`.
This is the proposal limit. Accepted token counts can vary. A combined
trial must pass the same exact-output, throughput, latency and restart
checks against the original BF16 control.

### Reuse unused predictions

When the fastest confirmed trial uses a packed suffix decoder, HotKernel
can test one more change. A rejected draft leaves predictions for later
positions in the same request. If the next suffix lookup finds no match,
the lookahead trial can use those predictions as guesses. vLLM verifies
them against the committed tokens. Rejected attention or recurrent state
is never reused.

This trial requires a compatible single-GPU vLLM runner, greedy decoding,
one or two draft slots and no shared history, prefix cache or adaptive
verification. The worker checks the loaded engine before offering it.
An unsupported engine keeps the ordinary suffix trial.

`architecture.trials[].draft.lookahead_proposals` counts filled slots
inside measured passes, excluding warmup. It does not count acceptances.
The worker must record proposals again on restart. Any changed output
disqualifies the trial. Recheck the result on a separate workload before
using the configuration.

For lookahead trials, MCP reports target decisions in
`architecture.trials[].draft.acceptance` and `restart_acceptance`.
`accepted_first` counts requests accepting the first proposal in each step.
`accepted_pairs` counts those accepting both. Their sum is `accepted`.
`verified_slots` includes proposals discarded after a mismatch.

`accepted_per_step` divides the accepted tokens across all active requests
by the number of GPU steps, including partial prompt processing. It counts
all draft sources before client stop rules and output limits. Use output
tokens per second and client latency to check the actual benefit. Reports
without verification counters omit these fields.

### Group attention and prefetch weights

The search can add two more changes to the fastest confirmed packed decoder.
Each is a separate trial and depends on what the loaded worker reports, not on
the model name.

- **Grouped attention** (`hotkernel_group_attention`) applies when several
  query heads share one key/value head. It reads each KV page once for all of
  them. Heads can hold 64 or 128 values, with two to four query heads per
  KV head. HotKernel compiles it at startup from bundled FlashAttention 2 headers,
  so the image needs the NVIDIA compiler. It also needs draft verification.
  Prompts and unsupported batches keep vLLM's kernel. The worker counts
  compatible layers in `groupable_attention_layers`.
- **Weight prefetch** (`hotkernel_prefetch`) runs a small reader on a second
  CUDA stream. It loads the packed weights of the next layers into the L2 cache
  while other kernels leave memory idle. The worker offers it when the packed
  weights exceed the L2 cache. The reader writes nothing.

Check `architecture.trials[].packing` for `grouped_attention_layers` and
`weight_prefetch`. A trial fails if a requested kernel never ran. Both must
pass the same exact-output, latency and restart checks as other candidates.
Prefetch competes for memory with small kernels, so it can lower throughput
when a model spends little time on its projections.

## Measure two-token drafts and fused SwiGLU

```python
optimize_serving(model="/models/assistant", workload="/data/requests.json",
                 engines=["vllm"], experiment="draft", replay="invariant",
                 draft_head="/models/assistant-draft.safetensors",
                 queue_policy="tiered", require_faster_ttft=True,
                 concurrency=16, repeats=4)
```

Omit `draft_head` to use built-in lookahead. The [optional predictor](draft-head.md)
uses FP8 for proposals. The target verifies both slots. Each worker checks
the file digest, including on restart. The Docker launcher mounts only the
specified predictor file, read-only. With the CLI use `--draft-head`.

The search requires a stable vLLM reference, CUDA capability 8.9 or higher,
at least 96 KiB of shared memory and room for three rows per active sequence
within 64 rows. It uses NVFP4 ranking on SM 120 and 121 and FP8 elsewhere.
If the worker explicitly reports incompatible NVFP4 alignment or missing FP4
operators, the search records the failure and retries the pair once with FP8
ranking. The queue, predictor digest and token budget stay fixed. Other failures
and token mismatches do not trigger this retry.

Both paths rescore 32 candidates in BF16. This approximation can change tokens
on other workloads. Run a separate `full_vocab` comparison to test full scoring.

Both trials use the same queue, predictor and token budget. The second
combines the packed gate and up projections with the SwiGLU activation.
The worker traces the operations, checks dimensions and ownership, and
compares BF16 outputs on aligned and partial batches before enabling each
block. It keeps separate operations on incompatible layers. If no block
qualifies, the fused trial fails and the first trial remains eligible.
The search then tests [grouped attention and weight prefetch](#group-attention-and-prefetch-weights)
on the faster of the two.

Check `architecture.trials[].packing` for `fused_swiglu_layers`,
`fused_swiglu_shapes` and the optional `draft_sha256`. The search checks
these again after restart. Its reported speedup uses invariant vLLM.
Use a separate continuous control for comparisons with standard vLLM.

## Compare FP8 and NVFP4

```python
optimize_serving(model="/models/assistant", workload="/data/requests.json",
                 engines=["vllm"], experiment="nvfp4", replay="invariant",
                 require_faster_ttft=True, concurrency=16, repeats=4)
```

Use `--experiment nvfp4 --engines vllm --replay invariant --require-faster-ttft`
on the CLI. This focused search compares the full BF16 vLLM control with
two candidates. Both use native prefill, prioritize short prompts and halve
the initial [decode budget](#reduce-first-token-delay-and-test-drafts).
Only the ranking format changes between them. Each selects 32 tokens for
BF16 rescoring. HotKernel rechecks the control and restarts the leading
eligible candidate [before selection](#decide-whether-to-switch).

NVFP4 requires SM 120 or 121, BF16 output weights with both dimensions
divisible by 128, vLLM FP4 quantization and Triton `dot_scaled` support.
`trials[].runtime.projections.nvfp4_shapes = 1` confirms that the NVFP4
ranking kernel ran. Exact matches establish agreement only for the measured
greedy replies.

## Profile and test serving changes

Run on an idle GPU with `nsys` installed. Use the same checkpoint, tokenized
requests and replay policy for every trial. The MCP calls below require no network.

```python
optimize_serving(model="/models/assistant", workload="/data/requests.json",
                 engines=["vllm", "sglang"], experiment="nsight", replay="invariant",
                 concurrency=16, repeats=4, seed=42, max_model_len=4096,
                 save="results/search.json", evidence_dir="results/private-traces")
suggest_optimizations(result_file="results/search.json", variant="baseline", limit=5)
report_results(results=["results/search.json"], output="results/search.html")
```

The CLI equivalent is `optimize-serving --experiment nsight`. Each engine runs its
own control. A separate worker repeats the forward pass under Nsight Systems,
tracing CUDA Graph nodes inside the `hotkernel:serving` NVTX range after warmup.
The full response hash must match that configuration's first unprofiled pass.
Missing kernels, mixed devices or a replay mismatch stop the search.

| Evidence | Automatic trial |
| --- | --- |
| Repeated RMSNorm followed by rotary embedding on one stream | Enable the vLLM Q/K normalization and RoPE fusion pass |
| Matrix multiply leads without a dominant outlier | Test compatible BF16 projections in invariant vLLM |
| Gaps cover at least 10% of the trace or at least half the launches take ≤10 µs | Capture additional decode batch sizes when available |
| Prompt lengths and concurrency | Vary the prefill token budget separately |

Open **CUDA kernels** to see the five largest shares of summed kernel time.
Expand a symbol for its full name. **Fusion** ranks chains by measured kernel
time. For a matmul or convolution, only the following operations count toward
the rank. This time is not a speedup estimate. Confirm data dependencies
and intermediate consumers before changing code. A requested
compiler pass alone cannot establish that the engine fused a layer.

Only unprofiled passes count toward speedup. A provisional winner must match
every token and meet the throughput and latency checks against both baseline
runs. HotKernel profiles the selected configuration separately. Compare
`trials[].nsight` and `diagnosis.kernel_comparison` for the same engine.
An action's `tested` field gives the trial verdict against the first engine.
Other suggestions require a separate experiment. Task accuracy needs labeled data.

Omit `evidence_dir` to discard raw tokens, logs and traces. Otherwise the first
vLLM control writes `00-vllm-profile.nsight/trace.sqlite` and `trace.nsys-rep`
inside that directory. Pass the SQLite file to `inspect_nsight` for the full
timeline. The Docker launcher mounts the local Nsight Linux target and host
directories read-only and writes exports in the private trace directory.

## Isolate CUDA kernels and scheduling

Use `experiment="kernels"` with vLLM first and `replay="invariant"`. This runs
the reference, the kernel alone, scheduling alone and both together. The
default `tune` search includes these trials when using vLLM with invariant
replay. An optional SGLang control runs in a separate process.

```sh
HOTKERNEL_VLLM_PYTHON="$PWD/scripts/vllm_docker.py" \
  .venv/bin/hotkernel --offline optimize-serving /models/assistant /data/requests.json \
  --engines vllm --experiment kernels --replay invariant --concurrency 16 \
  --repeats 4 --summary --save results/kernels.json --html results/kernels.html
```

**Projections.** The worker examines the loaded tensors. It can replace
standard vLLM linear operations on contiguous BF16 CUDA weights with output
width divisible by 16 and input width divisible by 64. Triton chooses a tile
from the batch size, output width and GPU multiprocessor count. FP32 accumulation
uses the same reduction step of 64 across batches. Quantized layers, custom
methods, embedding lookups and biased operations keep their engine path.

Check `runtime.projections` for eligible layers and the number of distinct
weight shapes dispatched, including graph capture. A trial without any kernel
launch is ineligible. The worker uses vLLM internals. Use the pinned image above
or verify a compatible local build.

**Scheduling.** Multiply the median input length by concurrency, clamp the
result to 512–4,096 tokens and round down to a power of two. The scheduler
tests this per-step budget with more CUDA graph sizes. The context window
and generation limits stay fixed.

Validate on a separate workload. Check the first pass for compilation delays
and count outputs that hit their length limit. Exact agreement measures whether
answers changed. Score task accuracy separately.

## Choose an experiment and a replay policy

| `experiment` | What changes |
| --- | --- |
| `control` | Only the tuned reference of each requested engine runs. Start here to check repeatability. |
| `prefix` | Compare each reference with prefix caching enabled. Skip the cache variant if no prompts share a start. |
| `scheduler` | Compare prompt token budgets within one engine. Keep graph sizes, fusion, memory settings and weights fixed. |
| [`adaptive`](#choose-trials-for-the-gpu) | Choose vLLM trials from GPU capabilities and measured request timing. Requires vLLM alone and invariant replay. |
| [`decode`](#reduce-first-token-delay-and-test-drafts) | Compare short-prompt priority, selective projections and request-local drafts with invariant vLLM. |
| [`full_vocab`](#score-the-full-vocabulary) | Tune queues, BF16 projections and draft tokens with full vocabulary scoring. |
| [`draft`](#measure-two-token-drafts-and-fused-swiglu) | Compare two-token lookahead with and without fused SwiGLU. Optionally use a local calibrated predictor. |
| [`nvfp4`](#compare-fp8-and-nvfp4) | Compare FP8 and NVFP4 token ranking at the same budget and priority on SM 120 or 121 with invariant vLLM. |
| `nsight` | Profile each warmed control, test supported changes and trace the winner. |
| `kernels` | Isolate BF16 projections and prompt scheduling. Requires vLLM first and invariant replay. |
| `tune` (default) | Test scheduling, CUDA graphs, chunking and fusion. Includes projection trials for invariant vLLM. |

For an isolated scheduler comparison, pass `--experiment scheduler --engines vllm`
or `--engines sglang`. HotKernel requests a smaller prompt chunk of 512 tokens
for inputs up to 512 tokens and 1,024 otherwise. [vLLM](https://docs.vllm.ai/en/latest/configuration/optimization/)
uses chunked prefill throughout this experiment. Compare `max_num_batched_tokens`
of 4,096 with the smaller budget and, if the longest prompt times the concurrency
limit exceeds 4,096, with 8,192. [SGLang](https://docs.sglang.io/docs/advanced_features/hyperparameter_tuning)
uses its default and the smaller `chunked_prefill_size`, subject to alignment.
These are HotKernel trial sizes. Measure both time to first token and pauses during
generation. The two can move in opposite directions.

For an isolated cache comparison, run one engine at a time. The first trial is
always the reference for all ratios. Cache trials require a successful reset after
warmup before **each** timed pass, an enabled cache and positive measured hits
every pass. A high hit rate alone cannot qualify a candidate.

| `replay` | How requests enter the engine |
| --- | --- |
| `continuous` (default) | Start another request as soon as one completes, up to the concurrency limit. |
| `fixed` | Wait for a whole group to finish before starting the next. This fixes group membership, not internal scheduling. |
| `invariant` | Refill continuously with the engine's batch-independent inference option requested. |

Compare like policies. Workers record peak in-flight requests for each pass.
Live trials must report the expected peak concurrency. Offline analysis also
accepts earlier traces without that field. The first pass uses file order, the second reverses
it, then the order alternates. The seed defaults to 42. Greedy sampling, fixed
groups and a seed alone cannot guarantee identical results. The invariant mode
requests [vLLM batch invariance](https://docs.vllm.ai/en/stable/features/batch_invariance/)
or [SGLang deterministic inference](https://docs.sglang.io/docs/advanced_features/deterministic_inference).
Support depends on the engine release, hardware, model and attention backend.
Leave `sglang_backend="auto"` or specify a known compatible implementation such
as `flashinfer`. Unsupported options can fail or conflict with caching. Inspect
each trial's runtime settings and measured repeatability.

Some SGLang schedulers require a larger prefill chunk for a particular backend and
model. If the engine reports an alignment error matching the requested chunk,
HotKernel retains the failure and adapts the remaining SGLang trials once. It uses
the reported minimum only when it fits the configured context. The prefill chunk
limits work per scheduling step. The cache block determines reusable prompt
boundaries. They can differ by orders of magnitude.

## Read measurements from other systems

`analyze_serving` reads up to 32 local JSON captures on any host with HotKernel.
This path needs no accelerator, model, tokenizer, engine package or network access.
Use `NN-engine.json` from a private evidence directory or export the same format
from another text generation runtime. A minimal single-query capture looks like this
for a workload with `eos=7`, request ID `a`, a multi-token prompt and `limit=2`.

```json
{
  "name": "CPU reference", "engine": "my-runtime", "version": "1.2", "gpu": "Arm CPU",
  "protocol": {
    "workload_sha256": "<sha256 of the original workload file bytes>",
    "model": "model@revision", "precision": "FP32", "seed": 42,
    "concurrency": 1, "order": "alternating", "replay": "continuous"
  },
  "runtime": {"block_size": 16, "cache_enabled": false},
  "runs": [
    {"wall": 0.030, "samples": [
      {"id": "a", "ids": [14, 7], "first": 10, "elapsed": 29, "gaps_ms": [18], "cached_tokens": 0}
    ]},
    {"wall": 0.032, "samples": [
      {"id": "a", "ids": [14, 7], "first": 11, "elapsed": 31, "gaps_ms": [19], "cached_tokens": 0}
    ]}
  ]
}
```

```sh
hotkernel --offline analyze-serving /data/requests.json \
  --captures /data/reference.json /data/candidate.json \
  --summary --save results/comparison.json --html results/comparison.html
```

* To spot differences hidden by the overall score, add a public `category` label
  to each query **before capturing**. Pass `by_category=True` to `analyze_serving`
  with captures or to `optimize_serving` directly. The CLI flag is `--by-category`.
  This includes labels, input and output lengths, latency and limit hits in the report.
  Use up to 32 groups. The chart counts prompts matching every pass when the
  reference is stable. With a variable reference it counts individual matching
  responses instead. Neither measure scores correctness.
* Use a distinct `name` for each configuration. The `gpu` field is the device label
  including on CPU. Keep the device, protocol fields and number of passes (at least
  two) identical. Freeze the checkpoint revision, tokenizer, stopping rules and
  decoding settings. HotKernel checks declared metadata and cannot verify external
  instrumentation. Only the first capture serves as reference. Imports always
  return `status="observed"` and no deployment selection.
* Measure `wall` in **seconds** from the first submission to the final completion.
  Record `first` and `elapsed` in **milliseconds** from each submission. Include
  queue time. Record each query once per pass. Completion order can differ. Keep
  all output token IDs including EOS, or generate exactly `limit` tokens.
* `runtime`, `cached_tokens` and `gaps_ms` are optional. Use null for missing values.
  Record one gap per token after the first, including the terminal token. A stream
  that groups tokens hides their arrival times. Incomplete coverage leaves the
  pooled gap p99 unknown. Missing cache counters likewise give an unknown hit rate.
* Rates divide completed requests or non-EOS output tokens by total wall seconds.
  Percentiles use inclusive linear interpolation on pooled observations. The time
  share before the first token divides the sum of first-token times by the sum of
  request durations. Overlapping requests count separately. This share measures
  user wait time, not GPU utilization.
* Compare `quality.output_sha256` across independent runs with the same workload.
  Each pass hashes the map of request IDs to output token IDs using SHA-256 over
  ASCII JSON with sorted keys, escaped non-ASCII characters and compact separators.
  Completion order and elapsed time do not enter the hash. Hashes help compare
  results without moving raw tokens. They do not provide confidentiality.
  Keep reports and traces private.

## How many requests finish on time?

Set either or both latency limits in milliseconds on `analyze_serving` with raw
captures, or on `optimize_serving`. There are no defaults. For example, to test
50 ms to first token and 1 second to completion on saved captures, use these commands.

```sh
hotkernel --offline analyze-serving /data/requests.json \
  --captures /data/reference.json /data/candidate.json \
  --max-ttft-ms 50 --max-response-ms 1000 --summary \
  --save results/limits.json --html results/limits.html
hotkernel --offline suggest results/limits.json --configuration "CPU reference" --summary
```

Each response must satisfy **every** supplied limit, including equality. Divide the
number that qualify by total wall seconds across all passes to get on-time requests/s
(`goodput_rps`). Divide by all responses to get the on-time fraction. For example,
80 of 100 responses in 4 seconds gives 20 on-time requests/s and 80% on time.
A response may miss both limits. A response at its output cap still counts as a
completion. Check completeness separately. Recompute from individual timings
when changing limits. Percentiles alone cannot recover this count.

This follows the measurement approach in [NVIDIA AIPerf](https://docs.nvidia.com/aiperf/latest/tutorials/metrics-analysis/benchmark-goodput-with-ai-perf)
and [GuideLLM](https://vllm-project.github.io/guidellm/latest/reference/guidellm/schemas/benchmark/goodput/).
HotKernel requires complete captures and scores first-token and full-response
times only. With `--by-category`, task groups show counts and fractions because
their requests overlap in time.

## Read the report

The first chart shows the highest-priority check for the current configuration.
Click a percentage to see the exact counts. With more than five tasks, the chart
shows the four highest rates and pools the remaining tasks. **By task** shows all
groups. Open **Checks** to switch findings and see one suggested test at a time.

Choose a metric to compare configurations or **On time** to apply the supplied
latency limits. Expand a row for timings and engine settings. Select a configuration
to update the finding, pass chart and task breakdown together. Click a pass to pin
it, use the arrow keys to move and Escape to reset. The copy button preserves the
original run summary. The report works offline.

| Check | What it counts |
| --- | --- |
| Repeatable prompts | Prompts with identical token sequences on every pass |
| Exact outputs | Responses matching the baseline for the same prompt and pass |
| At output limit | Responses that used the entire allowance without an end token |

For example, 120 prompts run eight times produce 960 responses. All 120 prompts
can be repeatable while only some of the 960 outputs match the baseline.
For mismatched responses, HotKernel records the count that differ on the first
token and the median position of the first difference. Positions start at one
and include the end token. Old summaries without these fields still load.
Task accuracy requires labeled answers. The time split describes how long a
client waited. A GPU profile is needed to attribute that time to kernels.

### MCP decisions

```python
analyze_serving(workload="/data/requests.json",
                captures=["/data/reference.json", "/data/candidate.json"],
                max_ttft_ms=50, max_response_ms=1000, save="results/latency.json")
suggest_optimizations(result_file="results/latency.json", configuration="CPU reference", limit=5)
```

Use the exact capture name for `configuration`, or omit it to inspect
`diagnosis.reviewed_configuration`. Each entry in `actions` includes a measured
observation, a test, a verification step and source links. Tool hints describe
possible follow-ups. Reading a report never starts a benchmark. Follow
[NVIDIA Dynamo](https://docs.nvidia.com/dynamo/kubernetes/operations/performance-tuning)
by changing one parameter group at a time with fixed traffic and limits.
For NVIDIA GPUs, use [Nsight Systems before Nsight Compute](https://docs.nvidia.com/nsight-compute/ComputeTriage/)
to distinguish queueing, CPU gaps, transfers and GPU work before examining a kernel.

`explain_result(result_file=...)` rebuilds the serving summary from validated
measurements. Read the text for a quick review and `structuredContent` for the
full result. Use `diagnosis.action` and `diagnosis.next_step` to plan the next call.

| Action | Interpretation |
| --- | --- |
| `estimate_only` | Only input overlap was estimated |
| `observe_only` | Imported measurements cannot select a configuration |
| `baseline_only` | One repeatable baseline is available |
| `repeat_baseline` | Baseline outputs varied across passes |
| `inspect_failures` | All candidates failed to finish |
| `keep_baseline` | No candidate passed the checks |
| `validate_candidate` | Test the confirmed choice on fresh traffic with known answers |

`diagnosis.comparison` describes the selected candidate or the fastest candidate
that reached the final check. If none qualified, it describes the fastest
completed alternative. For live trials, inspect `failed_checks` and the one-based
pass numbers in `below_target_passes` and, when applicable, `below_recheck_passes`.
`diagnosis.rejected_fastest` explains a faster disqualified run. Check `selected`
and `status` before recommending a change. `diagnosis.task_accuracy` stays
`not_measured` for serving replays.

## Decide whether to switch

Recommend `selected` only when `status="confirmed"`. Every applicable condition must hold.

* Greedy BF16 generation repeats exactly on the baseline. Every candidate response
  matches the baseline token for token, including the end token when present.
* Each measured pass completes at least 3% more requests per second than the
  corresponding baseline pass (default `min_speedup=1.03`).
* With latency limits, HotKernel additionally requires at least one on-time response
  and the same minimum speedup in on-time requests/s on **every** pass. Inspect
  `below_goodput_passes` and `below_goodput_recheck_passes` for failures. Among
  qualifying trials the highest pooled on-time rate wins, then raw speedup.
* The time to complete 95% of requests, pooled across passes, stays the same or falls.
* With `require_faster_ttft=True` in MCP or `--require-faster-ttft` in the CLI,
  first-token p95 must also fall. HotKernel pools requests within each launch.
  A tie fails. This check works independently of the optional `max_ttft_ms`
  deadline for individual requests.

If a candidate passes, HotKernel repeats the baseline after the search to check
for performance drift. A recommendation must pass against both baseline runs.
The second run must reproduce the first run's outputs.
The codes `ttft` and `recheck_ttft` identify a missed first-token improvement
against the initial and repeated baseline, respectively.

In `adaptive`, `decode`, `full_vocab` and `nvfp4`, HotKernel also restarts the leading eligible configuration.
If verification fails, it records a `restart` failure and tries the next
eligible configuration. A trial marked `confirmed` may still lack a restart.
Always use the top-level `selected` to identify the verified configuration.

**Check the longest inputs.** A queue that favors short prompts can improve
overall latency while delaying long requests. HotKernel tracks prompts at or
above the 95th percentile of input length, including ties. It reports this
group when the cutoff exceeds the median and covers at least two prompts.
`diagnosis.comparison.paired.long_prompts` counts passes with a lower
first-token p95 for this group. The restart is paired with the second baseline.
A positive `worst_delta_ms` means at least one paired pass slowed down.
This diagnostic leaves the selection criteria unchanged.

A response that reaches its token limit without an end token counts as a limit hit.
Exact agreement covers only the generated tokens. Concurrent batches can change
even greedy outputs. The report also counts how many prompts with stable baseline
answers still match on every candidate pass. If the baseline varies or a
trial fails, its timing cannot establish a quality-preserving gain. Exact agreement
applies only to the measured workload. Verify on fresh traffic before deploying.
