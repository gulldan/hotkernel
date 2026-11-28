---
name: kernel-speedrun
description: Overnight loop that makes one GPU kernel faster on the GPU in this machine using the hotkernel MCP tools. Use when the user asks to speed up a CUDA/Triton/PyTorch kernel or script, to find out why a GPU workload is slow, or to run the kernel-speedrun loop on a target. Measured, not claimed - every number comes from verify() with n>=5 and lands on the board through record().
---

# kernel-speedrun

You have the `hotkernel` MCP tools: `gpu_info`, `roofline`, `calibrate`, `bench`, `torch_trace`, `profile`,
`top_kernels`, `disasm`, `verify`, `compare_hub`, `record`, and `new_target` (scaffold a target from the
user's own function). This skill is the loop that turns them into a speedup that someone else
can reproduce. If the user's kernel has no target yet, start with
`new_target(target, from_="module:function", shape="4096x8192", dtype="bf16")` and bench the
baseline it writes; the generated candidate is the file you edit.

For a complete model with `prepare_profile()`, call `analyze_model(script)` first. Pick an
operation that affects the measured workload latency. Use the kernel loop below for that
target, then rerun the full workload with the candidate in place.

## The contract

- A target is a pair of scripts: `<target>_baseline.py` (fixed; never edited) and
  `<target>_candidate.py` (yours). Each prints one JSON line `{"ms": <float>, "ok": <bool>, ...}`:
  `ms` is the mean kernel time per call for a fixed shape, `ok` is a correctness check against
  the reference with the tolerances written in the baseline. A baseline with `"exact": true`
  in its line wants the output bit for bit; one with `cases` also checks the candidate on
  edge-case inputs before timing, and `cases_failed_at` names the first one it got wrong.
- The baseline owns everything that makes the number honest in its `run(fn, impl, extra)`:
  shape, dtype, seed, reference, tolerances, input rotation and the timer
  (`examples/_hotkernel_contract.py`, protocol 4: K input buffers, together more than twice the
  L2 and at least 512 MiB, cycled so every call reads a cold input and pays the previous call's
  output write-back, no cache flush). A candidate defines one
  function with the baseline's signature and calls `run(candidate, impl="...")`; it never owns
  a timing loop. It can live in any folder: `verify()` puts the baseline's folder first on
  `PYTHONPATH`, so `from <target>_baseline import run` needs no `sys.path` insert. `verify()` returns `invalid` if the two JSON lines disagree on shape, dtype,
  iters, seed, protocol or timing, so changing them is not a shortcut. Some targets derive
  the call's inputs from the random tensors (a quantized weight, for instance): the JSON
  line then lists them under `inputs`, the baseline's docstring says what each one holds,
  and `min_bytes` is the traffic one call must move, split into `read_bytes` and `write_bytes`.
- The line also carries `batch_ms`, the same calls timed back to back with one event pair.
  `launch_bound: true` means `ms` is more than 10% above it: the per-call number is mostly
  launch and event overhead, so fewer launches move it and a faster kernel body may not.
  Run every kernel on `torch.cuda.current_stream()`: work on another stream that the current
  stream does not wait for is invisible to the timer, the line says `stream_escape: true`, and
  `verify()` returns `invalid`.
- The reference to aim for is `roofline(...).attainable_ms_measured`: the time at the read,
  write and copy bandwidths and library (cuBLAS) GEMM peaks `calibrate()` measured on this
  device under the same timer. The traffic takes the shorter of `read_bytes / read_gbs +
  write_bytes / write_gbs` and `bytes / copy_gbs` (a pure read or write at its own rate). It is a
  measured reference ceiling, not a hard floor: a tuned kernel can beat the library. The spec-sheet
  `attainable_ms` is the hard bound, and no streaming kernel reaches it on GDDR cards. For a
  known memory-bound kernel with only a measured bandwidth, use `memory_floor_ms_measured`.
  Use `attainable_ms` only when roofline returns no `*_measured` fields (no calibration).
- Lower precision is a legitimate hypothesis when the user wants maximum speed: a candidate
  may compute in fp8, int8 or nvfp4 inside the call. The baseline's tolerances still decide
  `ok`, and `verify()` returns `invalid` for a candidate that changes rtol/atol. To explore it,
  scaffold a target whose tolerances are the user's acceptance criteria
  (`new_target(..., rtol=..., atol=...)`, `hotkernel new ... --rtol --atol`), or one whose
  inputs and reference are already quantized (`derive=`/`reference=`, `--derive`/`--reference`).
- `verify()` decides, you do not. `record()` writes the row, you do not. Never edit
  `LEADERBOARD.md`, the baseline, the reference or the timing code by hand.
- Speedup is only ever relative to the baseline in this repo, never to cuBLAS, FlashAttention
  or any library unless that library was benchmarked through the same `verify()` call.

## The loop

1. `gpu_info()` once. Note the CUDA architecture (`sm`), device, driver and available power limit.
   `calibrate()` once per device (cached per GPU, driver, torch and power limit). `roofline()`
   uses the active CUDA device; look for the ridge point when both peaks are known.
2. `bench(baseline, n=5)` to see the number to beat and its noise. Write it in your notes.
   Call `roofline(flops=..., bytes=...)` with the `roofline_inputs` bench returned (`min_bytes`
   is `bytes`; pass `read_bytes` and `write_bytes` too when they are there): if the
   baseline mean is already within 10% of the measured reference in step 8, stop here and say
   so in your notes. Neither stop rule in step 8 fires when nothing is ever kept.
   When `compare_hub` is available for a `silu_and_mul` or `rmsnorm` target, call `compare_hub(baseline)` before
   writing a candidate. Use the paired timings to choose a ready implementation and the warm
   traces to pick a follow-up check. If the Hub call reports an unavailable kernel or package,
   continue with the local baseline. A ready kernel still follows the same correctness gate.
3. Find the hot kernel: `torch_trace(baseline)` (always works), or `profile(cmd, tool="nsys")`
   for a kernel timeline and `profile(cmd, tool="ncu", ncu_kernel_regex=...)` for achieved
   occupancy and DRAM / SM throughput of one kernel. `top_kernels(csv, tool=...)` re-reads a
   saved report. `ncu` rows carry a `bound_hint` and ncu's own `hints`. The hint is `latency`
   when memory and SM throughput are both below 60% of peak; above that it names the busier
   resource (L2 or L1 when a cache, not DRAM, is the busiest memory unit), which is near its
   limit only above ~80%. ncu flushes the caches before every replay pass
   (`ncu_cache_control="none"` shows the warm-L2 view instead) and locks the clocks
   (`--clock-control`: base before Nsight Compute 2026.1, boost from 2026.1), so compare times
   with `verify()`, never with ncu durations.
4. For the dominant kernel estimate flops and bytes for the shape and call
   `roofline(flops=..., bytes=...)`. Memory-bound kernels want fusion and fewer passes over
   memory; compute-bound kernels want tensor cores and larger tiles. Raise occupancy only when
   the warps are starved of issue (low issue-active in ncu): higher occupancy does not always
   mean higher performance, and tensor-core kernels are exempt from NVIDIA's occupancy rule.
   `roofline(...)["precisions"]["types"]` repeats the floors for every type this GPU's tensor
   cores take (`gpu_info()` lists them as `tensor_types`): `bits` with block scales counted,
   `peak_tflops` and its `source`, and `attainable_ms` for the same work in that type. Compare
   the fp8, int8 or nvfp4 row with the baseline dtype's row to see what lowering it could win.
5. After the candidate's first compile, `disasm("cache", kernel=<kernel name>)`. It searches
   the Triton (also Gluon and Helion), CuTe DSL (needs `CUTE_DSL_KEEP=cubin` and
   `CUTE_DSL_DUMP_DIR`), TileLang, cuTile and torch-extension caches and says which cache the
   match came from. All configs of one Triton kernel share its name: `other_matches` lists them
   with `num_warps`, `num_stages` and block sizes; pass the one you mean as the target. Its
   `sass_summary` lists the tensor-core opcodes and the types they take, its `facts` say whether
   TMA and cp.async run and how much local memory it uses, and `resources` gives registers,
   stack and shared memory per kernel. In the
   text, the load width shows vectorization (`LDG.E.128` against `LDG.E`), and long dependency
   chains are visible. Coalescing is not: it depends on the warp's addresses at run time, and
   ncu measures it as sectors per request in its memory tables (above 4 for 32-bit loads means
   uncoalesced; the `basic` set `profile` runs does not collect them).
6. State one hypothesis in one sentence. Make one change in the candidate. Then
   `verify(candidate, baseline, n=7, warmup=2)`. It runs the two scripts interleaved, back to
   back, and returns a verdict:
   - `faster`: candidate mean is lower and the gap beats 2 * sqrt(std_b^2/n + std_c^2/n);
   - `slower` / `inconclusive`: keep looking (inconclusive means the gap is inside the noise);
   - `incorrect`: a run printed `ok=false`; no speedup is reported, whatever the timing said;
   - `invalid`: the candidate changed the contract or the baseline fails itself.
7. `record(target, verify_result, note="<what changed, one line>", who="agent:<model> + <handle>")`
   after every `verify()`, win or lose. It writes `results/<target>/<timestamp>.json`,
   regenerates the board, and answers `keep: true/false`: true only when the verdict was
   `faster` AND the candidate mean beat the same author's earlier `faster` rows for this target,
   GPU model and power limit
   (`improved_on_best`). The verdict alone is relative to the baseline, so a slower variant of
   a good kernel is still `faster`; `keep` is the signal. A `keep: true` counts only after
   it reproduces: run `verify()` on the kept candidate twice more (and `record()` each) and
   keep the change only if all three verdicts are `faster`. These re-runs are not new
   hypotheses. Otherwise restore the previous best in the candidate file before the next
   hypothesis.
8. Go back to 6. Stop when three consecutive hypotheses come back `keep: false` (rows before
   your first reproduced `keep: true`, such as the unchanged-candidate control, do not count), when the
   best candidate mean is within 10% of the measured reference
   `roofline(...).attainable_ms_measured` (measured bandwidths / library GEMM; `attainable_ms`
   if there is no calibration), or when the time budget
   is up. If your candidate autotunes, print the chosen config in its JSON line (for example
   `"config": "BLOCK_M=2,BLOCK_N=1024,warps=4"`): the tools cannot see it otherwise, and a
   row whose config is unknown cannot be reproduced. Leave a short `results/<target>/log.md` (or the notes file you were given) with what
   you tried and why; if you cannot write files, your final message is that log.

## Adapting a published kernel

- A published kernel is tuned for its authors' chip. Before writing new code, adapt it to this
  device: the tile traversal order for L2 reuse (`GROUP_M` or a swizzle), and tile sizes that
  fit `gpu_info()`'s `shared_per_block_optin_bytes`, `registers_per_block` and
  `registers_per_sm` (`threads_per_sm` and `shared_per_sm_bytes` bound how many blocks share
  an SM).
- Then check that `disasm()`'s `sass_summary.tensor_core_types` shows the type you intended.
  On sm_100/103/110 the `UTC*MMA` opcodes keep their types in the instruction descriptor, so
  the summary names the family's kind (`fp16/bf16/tf32`, `fp8/fp6/fp4`, `int8`, `nvfp4`,
  `mxfp4`); your type inside that kind counts as a match. Another type means the compiler
  runs yours through it (int4 shows as int8 on sm_90 and later). No tensor-core instruction at
  all means the math runs on CUDA cores or is emulated; `unknown` is an MMA the summary could
  not type, not emulation. `sass_summary.local_memory_ops` counts local-memory stores and loads
  (`STL`/`LDL`); with `resources` near the register limit it usually means the tile does not fit
  the registers (stack arrays also produce them).
- With Triton `dot_scaled`, the scale tensor's dtype selects the format: uint8 scales are read
  as e8m0, so nvfp4 needs `float8_e4m3fn` (e4m3) scales.

## Things that look like speedups and are not

- Timing without `torch.cuda.synchronize()` or without warmup.
- A smaller shape, a different dtype, fewer iterations. (`verify()` flags these as `invalid`.)
- Output that passes `ok` only because the tolerance was loosened. Tolerances live in the
  baseline and are not yours to change.
- Baseline and candidate measured at different times, power limits or temperatures. `verify()`
  interleaves them for this reason; do not benchmark them in separate calls and compare.
  `gpu_state.throttled: true` means a thermal or power-brake limit cut the clocks during the
  runs, and `other_processes` lists who else used the GPU: say so in the note, and verify again
  on a cool, idle card before you trust the row.
- A mean that beats the baseline by less than the noise. That is `inconclusive`, not a win.

If a number cannot be reproduced by running `verify()` again, it does not go on the board.
