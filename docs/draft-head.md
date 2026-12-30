# Calibrated draft head

HotKernel can use a local predictor to propose two greedy tokens. vLLM verifies
each proposal with the target model. A match of two or more tokens in the
request's own history takes precedence over the predictor.

Set `experiment="draft"` and `draft_head` in `optimize_serving`, or pass
`--experiment draft --draft-head /absolute/path/to/head.safetensors` on the CLI.
HotKernel pins the file by SHA-256. Use a trusted predictor trained for the
target revision and tokenizer. Tensor shapes alone cannot verify that pairing.

## File layout

Set the string metadata fields `depth` to the decoder layer count and `tap` to
the one-based layer whose output feeds the predictor. Require
`1 ≤ tap < depth` and a single decoder stack with an unshared block at that
position. The block must return a BF16 matrix or two matching BF16 matrices
whose sum is the residual state.

| Tensor | Shape | Type | Purpose |
|---|---|---|---|
| `embedding` | V × D | BF16 | Input token embeddings from calibration |
| `merge` | W × 2D | BF16 | Combine hidden state and token embedding, in that order |
| `middle` | W × D | BF16 | Add the tapped residual on the first step |
| `update` | D × W | BF16 | Map the SiLU activation to the next hidden state |
| `out` | C × D | BF16 | Score candidate tokens |
| `vocab` | C | int32 or int64 | Map each score to a token ID in [0, V) |

Supply exactly these six tensors with finite weights and distinct token IDs.
The target hidden size D and intermediate width W must be multiples of 64.
C must be a power of two from 32 to 65,536. V cannot exceed the target
vocabulary size. The worker checks index bounds and available memory.

## Runtime and verification

The worker requires a single CUDA GPU with compute capability 8.9 or higher.
It precomputes the token contribution, stores the auxiliary projections in
FP8 and normalizes each hidden input with RMS epsilon `1e-6`. The second step
uses the first proposed token and the predicted hidden state.

Keep calibration and validation prompts separate from benchmark and warmup
requests. Compare every generated token against a full-vocabulary reference
across restarts. Approximate target ranking can still miss the true winner.
See [serving checks](serving.md).
