# Tune context and passage count

`optimize_retrieval` searches a bounded grid for **short English answers present in a document collection**. For chat, summarization, or unchanged output tokens, use [serving replay](serving.md).

## Local setup

- Follow the [engine setup](serving.md) for the selected vLLM and SGLang workers. Use trusted local checkpoints with a chat template and a single EOS token. The model must support the configured maximum window.
- The MCP interpreter needs SQLite FTS5, Transformers and Jinja2. For the optional reader, add CUDA-enabled PyTorch and a local extractive QA checkpoint with `model.safetensors`, a fast tokenizer and a classification token at position zero. A reader trained to score no-answer against that token works best. Custom checkpoint code is disabled.
- Start the server with `--offline`. With cached packages, one option is `uv run --offline --with transformers --with jinja2 hotkernel --offline`. Keep engine packages in their own interpreters. Configure the client's tool timeout for two launches per engine. `timeout` applies to one worker launch.

## Inputs

Each case supplies a question, its candidate passages and one or more accepted answers. Use disjoint question sets and separate source topics where possible. Include plausible distractors and vary the answer position. This minimal schema example only illustrates the format.

```json
{
  "tune": [
    {
      "question": "Which station serves Old Town?",
      "documents": ["The market opens at nine.", "Harbor Station serves Old Town."],
      "answers": ["Harbor Station"]
    }
  ],
  "check": [
    {
      "question": "When did the museum open?",
      "documents": ["The museum opened in 1972.", "The museum cafe is closed."],
      "answers": ["1972"]
    }
  ]
}
```

Supply at least `concurrency` questions in each split. Use enough cases to measure tail latency and inspect errors. Duplicate questions, empty references after normalization and invalid budgets fail before GPU inference. Answers stay out of the index, prompts and engine logs.

## MCP call

```python
optimize_retrieval(
    model="/models/chat",
    workload="/data/questions.json",
    engines=["vllm", "sglang"],
    context_sizes=[256, 512, 1024],
    fragment_counts=[1, 3, 5],
    output_tokens=64,
    max_model_len=4096,
    concurrency=1,
    repeats=3,
    reader="/models/extractive-qa",
    save="/results/qa.json",
)
report_results(results=["/results/qa.json"], output="/results/qa.html")
```

Omit `reader` to keep the generator as the only model. For a load comparison, run again at `concurrency=16` with a fresh output path and pass both JSON files to `report_results`. The optional `evidence_dir` stores private token IDs, worker plans, captured responses and the policy frozen before confirmation. Use fresh paths. Do not publish these files.

## Command line

```sh
hotkernel --offline optimize-retrieval /models/chat /data/questions.json \
  --engines vllm sglang --reader /models/extractive-qa \
  --context-sizes 256 512 1024 --fragment-counts 1 3 5 \
  --summary --save results/qa.json --html results/qa.html
```

## What changes

| Route | Search and input | Output |
| --- | --- | --- |
| Baseline | Up to three BM25 passages, within `max_model_len` | Greedy BF16 generation |
| Tuned | Each passage count and total token limit, including the chat template and output allowance | Same generator |
| Reader | Top passages, each paired with the question and truncated to the reader limit | FP16 reader copies an exact span of up to 32 tokens |
| With hint | Best reader policy supplies a proposed answer and its evidence sentence | Generator checks the answer |

The local SQLite index uses English Porter stemming and document order for ties. The generator drops lower-ranked passages until the prompt fits. If needed, only the highest-ranked passage is shortened. The reader truncates only the passage side. Context limits above its native window are skipped. Its token count sums the question-passage pairs. Guided generation uses `max_model_len` for the final prompt. The grid accepts up to 24 combinations and 32 passages.

## Replay and memory

`replay="invariant"` requests batch-independent kernels. For models that need more
workspace than the GPU can provide, `replay="fixed"` waits for a complete group before
issuing the next one. `replay="continuous"` refills slots. Every mode verifies exact
response stability across passes. Compare policies within one replay mode.

Use `sglang_memory_fraction` to size the SGLang pool independently of vLLM, and
`sglang_backend` for a model-compatible attention implementation. Check available memory
for weights, cache, graphs and backend workspace before starting a search.

## Stop after a strong match

For a reader trained with a no-answer token, set `reader_margin` to a nonnegative value, for example `5.0`. The reader first checks the highest-ranked passage. It skips the others if the best span's start and end scores together exceed the no-answer score by at least this margin. Otherwise it scores the rest and keeps the best span. This score is model-specific. Calibrate on separate questions before using it.

Omitting the option evaluates all retrieved passages. The hint path uses the strongest stable extraction on the tuning set. Direct extraction also has to meet the speed targets, so it may use fewer passages. Compare `fragments_p50` with the configured cap to see how many passages were actually read.

## Decision rules

1. Measure homogeneous groups on `tune`. Warm each group, disable prefix caching and alternate the generator run order. A repeated prompt across policies is timed separately each time.
2. Rank candidates by exact answers, token F1 and throughput, in that order. Freeze one policy per engine and one overall finalist before building `check` prompts. A displayed trial can be exploratory even if no finalist qualifies.
3. Compare the same finalist against **every** engine baseline on `check`. Reject unstable responses, incomplete candidate answers, lower exact count, lower F1, lower throughput or higher median or P95 latency. Require a gain in exact count or throughput. A failed check returns `keep_baseline`. The check set never selects a replacement.

Read `check[selected].policy` only when `status` is `confirmed`. `context` and `fragments` are caps. `comparisons` includes the number of answers gained and lost against each engine. An aggregate gain can include individual regressions. No model or service is deployed.

Exact matching lowercases, strips ASCII punctuation and English articles, and collapses whitespace. Token F1 measures word overlap. A question counts once regardless of repeat count. `covered` counts inputs containing an accepted answer after normalization. It cannot prove that the answer came from that passage.

**Timing.** For generation, HotKernel measures lookup and prompt preparation separately from the engine. It adds preparation per request before computing latency percentiles. Rates divide total requests by engine wall time plus preparation, assuming no overlap. The guided path includes reader work. The reader-only timer covers batched lookup through extraction. These estimates exclude index construction, model startup, network and external queueing. Check `index_ms` for one-time cost, `pass_rates` for variation and `engine_rate` for engine throughput alone. Recheck on the target traffic mix and GPU before deployment.
