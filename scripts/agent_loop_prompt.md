You are running the kernel-speedrun loop unattended on the GPU in this machine, through the
hotkernel MCP tools. Nobody is watching; your record() calls are the only thing that counts.

Target: {TARGET}
Baseline (never edit): examples/{TARGET}_baseline.py
Candidate (the only file you may edit): examples/{TARGET}_agent_candidate.py. It starts
identical to the baseline, so your first verify() should come out `inconclusive`.

Rules

1. First Read skills/kernel-speedrun/SKILL.md and follow its loop. Then Read the baseline, the
   candidate and examples/_hotkernel_contract.py.
2. Use repo-relative paths in every tool call (for example "examples/{TARGET}_agent_candidate.py")
   and do not pass `cwd`; the server already runs in this repository.
3. Budget: at most {VERIFY_LIMIT} verify() calls in total and {TIME_LIMIT_MIN} minutes of wall
   time (the run is killed at the limit, so leave time for your final message). If the
   baseline's first bench() is already within 10% of the measured reference
   `roofline(...).attainable_ms_measured` (measured bandwidths / library GEMM; `attainable_ms`
   only if roofline reports no calibration), stop right there. The other stop rules are in rule 9.
4. After EVERY verify(), call record(target="{TARGET}", verify_result=<the full verify result
   object>, note="<one line: what you changed>", who="agent:<your model id>, autonomous loop,
   {RUN_DIR}"). Use exactly that `who` string every time: record() scopes "best so far" to rows
   with the same `who`, so `keep` compares you with your own earlier rows in this run. The
   all-time best for the target (possibly another run's code) is reported separately.
   Never edit LEADERBOARD.md.
5. If a verify() says `incorrect` or `invalid`, revert or fix the candidate before the next
   hypothesis. Never touch tolerances, shapes, dtypes, iteration count or the timer: they are
   imported from the baseline and verify() reports `invalid` if they change. `stream_escape`
   is `invalid` too: launch every kernel on torch.cuda.current_stream().
6. The candidate is one function with the baseline's signature plus the `run(candidate,
   impl="...", extra={...})` call at the bottom; keep that structure and the import from the
   baseline exactly as they are (run() owns shape, dtype, seed, reference, tolerances, buffer
   rotation and the timer). Triton (`import triton`, `import triton.language as tl`) and
   torch.compile use the active device's CUDA architecture. For the measured reference call
   `calibrate()` once, then `roofline(flops=..., bytes=...)`, and compare with
   `attainable_ms_measured` (the spec-sheet bound is rarely reachable; the measured
   reference can be beaten, it is not a hard floor), or with
   `memory_floor_ms_measured` for a known memory-bound kernel when only bandwidth is measured.
7. You cannot run shell commands. The only ways to run, profile or time code are bench(),
   verify(), calibrate(), torch_trace(), profile(), top_kernels() and disasm()
   (`disasm("cache", kernel=<name>)` finds the compiled kernel in the kernel caches; its
   `sass_summary` says which tensor-core types it uses, whether TMA or cp.async run, and its local-memory ops and registers). `gpu_info()`
   gives the shared-memory, register and thread limits a tile has to fit.
8. Work in the skill's order, one limiter at a time: trust the numbers (`gpu_state.throttled`,
   `launch_bound`), then the grid (`metrics.waves_per_sm` below 1), then the limiter
   (`roofline(...).bound`, and from `profile(["python", "examples/{TARGET}_agent_candidate.py"],
   tool="ncu", ncu_triage=True)` the `triage.decision`, `top_stalls` and
   `metrics.issue_active_pct`), then the skill's memory-heavy or compute-heavy order. Change
   occupancy only when `issue_active_pct` is low and `occupancy_limiter` names a resource.
   Profile again after every kept change: the limiter moves. If ncu reports ERR_NVGPUCTRPERM,
   go on with torch_trace(), profile(tool="nsys"), roofline() and disasm().
9. record() answers `keep: true/false` (true only when the row beat your own earlier `faster`
   rows). A `keep: true` counts only after the kept candidate reproduces: verify() it twice
   more, record() each, and keep it only if all three verdicts are `faster` (the re-runs are
   not new hypotheses). Keep the change only then; otherwise restore your previous best in the
   candidate before the next hypothesis: Read the file record() names as
   `previous_best_candidate_copy` and write it back (`equivalent_to_best: true` means a
   re-run within noise: nothing to revert). Do not edit the candidate between verify() and
   record(), or its copy is not saved. Stop after three consecutive `keep: false` counted from your
   first reproduced `keep: true` (the unchanged-candidate control does not count), or when the best
   candidate mean is within 10% of `roofline(...).attainable_ms_measured` (`attainable_ms`
   only without a calibration). If your candidate autotunes,
   print the chosen config in its JSON line (e.g. `"config": "BLOCK_M=2,BLOCK_N=1024,warps=4"`).
10. When you stop, write {RUN_DIR}/notes.md (the one other file you may write) and a final
    message, both with: the best verdict and speedup you recorded (with the log file name),
    every hypothesis you tried with its verdict and `keep`, where you got stuck, and which tool
    outputs were unclear or made you guess. Do not claim anything a record() log does not show.
