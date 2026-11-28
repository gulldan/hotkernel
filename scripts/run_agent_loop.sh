#!/usr/bin/env bash
# Run the kernel-speedrun loop unattended with headless Claude Code against one target.
#
#   scripts/run_agent_loop.sh --target rmsnorm [--time-limit-sec 3600] [--verify-limit 20]
#       [--max-turns 200] [--keep-candidate] [--model claude-fable-5-1]
#
# What it does: builds the prompt from scripts/agent_loop_prompt.md, starts `claude -p` from the
# repo root with only the hotkernel MCP tools, Read, and Edit/Write on the target's agent
# candidate file allowed, enforces a wall-clock limit, saves the raw stream-json and a readable
# transcript under results/<target>/agent-run-<timestamp>/. The agent's own verify()/record()
# calls write the leaderboard rows; this script never touches them.
#
# Prerequisite: the server is registered for this repo under the name hotkernel, for example
#   claude mcp add hotkernel -e HOTKERNEL_PYTHON=$HOME/venvs/mytorch/bin/python -- uv run --directory "$PWD" hotkernel
# and `claude mcp get hotkernel` reports Connected.
set -euo pipefail

target=rmsnorm
time_limit_sec=3600
verify_limit=20
max_turns=200
from_blank=true # restore the committed (blank) candidate before starting
model=""        # empty = Claude Code's current default
while (($#)); do
    case $1 in
        --target) target=$2; shift 2 ;;
        --time-limit-sec) time_limit_sec=$2; shift 2 ;;
        --verify-limit) verify_limit=$2; shift 2 ;;
        --max-turns) max_turns=$2; shift 2 ;;
        --keep-candidate) from_blank=false; shift ;;
        --model) model=$2; shift 2 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done

scripts=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(dirname "$scripts")
cd "$repo"

candidate=examples/${target}_agent_candidate.py
[[ -f $candidate ]] || { echo "no candidate file $candidate" >&2; exit 1; }
if $from_blank; then git checkout -q -- "$candidate"; fi

run_rel=results/$target/agent-run-$(date +%Y%m%d-%H%M%S)
run_dir=$repo/$run_rel
mkdir -p "$run_dir"

notes=$run_rel/notes.md
sed -e "s|{TARGET}|$target|g" -e "s|{RUN_DIR}|$run_rel|g" \
    -e "s|{VERIFY_LIMIT}|$verify_limit|g" -e "s|{TIME_LIMIT_MIN}|$((time_limit_sec / 60))|g" \
    "$scripts/agent_loop_prompt.md" >"$run_dir/prompt.md"
cp "$candidate" "$run_dir/candidate_before.py"

# A nested Claude Code refuses to start while these are set.
unset CLAUDECODE CLAUDE_CODE_ENTRYPOINT

args=(-p --verbose --output-format stream-json --max-turns "$max_turns")
if [[ -n $model ]]; then args+=(--model "$model"); fi
args+=(--allowedTools)
for t in gpu_info roofline calibrate bench torch_trace profile top_kernels disasm verify record; do
    args+=("mcp__hotkernel__$t")
done
args+=(Read "Edit($candidate)" "Write($candidate)" "Write($notes)" "Edit($notes)")

run_log=$run_dir/run.log
echo "started $(date -Iseconds) target=$target time_limit_s=$time_limit_sec" \
    "verify_limit=$verify_limit max_turns=$max_turns from_blank=$from_blank" \
    "model=${model:-default} commit=$(git rev-parse --short HEAD)" >"$run_log"

rc=0
timeout "$time_limit_sec" claude "${args[@]}" <"$run_dir/prompt.md" \
    >"$run_dir/stream.jsonl" 2>"$run_dir/stderr.txt" || rc=$?
if ((rc == 124)); then
    echo "TIME LIMIT: killed after $time_limit_sec s at $(date -Iseconds)" >>"$run_log"
else
    echo "exited code $rc at $(date -Iseconds)" >>"$run_log"
fi
cp "$candidate" "$run_dir/candidate_after.py"
# Scrub before rendering: hook output, other MCP servers, plugins and host details never
# reach the repository (see scripts/scrub_agent_run.py). The transcript is rendered from the
# scrubbed stream and names only the hotkernel server.
python3 "$scripts/scrub_agent_run.py" "$run_dir"
echo "scrubbed stream.jsonl at $(date -Iseconds)" >>"$run_log"
python3 "$scripts/render_transcript.py" "$run_dir/stream.jsonl" "$run_dir/transcript.md"
cat "$run_log"
python3 "$scripts/scrub_agent_run.py" "$run_dir" --check
