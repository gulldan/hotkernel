#!/usr/bin/env bash
set -euo pipefail

paths=(src tests examples scripts)
uv lock --check
uv run --locked --extra dev ruff check "${paths[@]}"
uv run --locked --extra dev ruff format --check "${paths[@]}"
uv run --locked --extra dev ty check "${paths[@]}"
for script in scripts/*.sh; do
  bash -n "$script"
done
bun run biome format src
bun run biome lint --diagnostic-level=error src

# All report views share one classic script. Check names and unused code in that scope.
mkdir -p build/quality
uv run --locked --extra dev python - <<'PY' > build/quality/report.js
from hotkernel.report import _page

kinds = ["benchmark", "nsight", "search", "model", "optimization", "serving", "retrieval", "profile", "verify"]
runs = [{"profile": {"kernels": []}} for _ in kinds]
html = _page(runs, kinds)
print(html.rsplit("<script>", 1)[1].split("</script>", 1)[0])
PY
bun run biome lint --diagnostic-level=warn --error-on-warnings \
  --skip=suspicious/noRedundantUseStrict build/quality/report.js
