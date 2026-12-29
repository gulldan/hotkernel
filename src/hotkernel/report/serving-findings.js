// Use the same priority and scope as the saved MCP recommendation.
function servingFinding(run, trial, action) {
  const { kind } = action;
  const baseline = run.trials[0];
  const subject = kind === "repeat_baseline" ? baseline : trial;
  const m = subject.metrics;
  const q = subject.quality;
  const percent = (v) => {
    if (v > 0 && v < 0.001) return "<0.1%";
    if (v > 0.999 && v < 1) return ">99.9%";
    return (v * 100).toLocaleString("en-US", { maximumFractionDigits: 1 }) + "%";
  };
  const meter = (label, n, total) => ({
    label,
    value: percent(n / total),
    fraction: n / total,
    detail: count(n) + "/" + count(total),
  });
  function incidence(title, field, { invert = false, prompts = false, label } = {}) {
    const denominator = prompts ? "prompts" : "total";
    const overall = prompts || field === "matches" ? q : m;
    const hits = (row) => (invert ? row[denominator] - row[field] : row[field]);
    const n = hits(overall);
    const total = overall[denominator];
    const groups = subject.categories ?? [];
    const byTask = groups.length > 1 && groups.every((g) => Number.isFinite(g[field]));
    const bars = [];
    if (byTask) {
      const sorted = [...groups].sort(
        (a, b) => hits(b) / b[denominator] - hits(a) / a[denominator],
      );
      const visible = sorted.length > 5 ? 4 : sorted.length;
      for (const g of sorted.slice(0, visible)) bars.push(meter(g.label, hits(g), g[denominator]));
      if (sorted.length > visible) {
        const rest = sorted.slice(visible);
        bars.push(
          meter(
            rest.length + " other tasks",
            rest.reduce((sum, g) => sum + hits(g), 0),
            rest.reduce((sum, g) => sum + g[denominator], 0),
          ),
        );
      }
    } else {
      bars.push(meter(label, n, total));
    }
    return {
      title,
      highlight: count(n) + "\u00a0of\u00a0" + count(total),
      warn: n > 0,
      bars,
    };
  }
  function times(title, labels, values) {
    const maximum = Math.max(...values);
    return {
      title,
      bars: values.map((v, i) => ({
        label: labels[i],
        value: time(v),
        fraction: maximum ? v / maximum : 0,
      })),
    };
  }
  switch (kind) {
    case "fusion":
    case "cuda_kernels": {
      const source = run.trials.find((row) => row.name === action.profiled_configuration);
      const profile = source.nsight;
      const names = new Map();
      if (kind === "fusion") {
        const chain = action.chain;
        const fraction = (chain.total_us * 1000) / profile.total_gpu_time_ns;
        return {
          title: "Possible fusion",
          source: source.name,
          symbols: true,
          bars: [
            {
              label: action.operations.join(" → "),
              value: percent(fraction),
              fraction,
              calls:
                (profile.sequence_limit_reached ? "≥" : "") + count(chain.repeats) + " repeats",
              duration: time(chain.total_us / 1000),
              symbol: chain.kernels.join("\n→ "),
            },
          ],
        };
      }
      return {
        title: "Share of kernel time",
        source: source.name,
        symbols: true,
        bars: profile.kernels.map((k) => {
          const index = (names.get(k.symbol) ?? 0) + 1;
          const label = index > 1 ? k.symbol + " #" + index : k.symbol;
          names.set(k.symbol, index);
          const fraction = k.total_ns / profile.total_gpu_time_ns;
          return {
            label,
            value: percent(fraction),
            fraction,
            calls: count(k.calls) + (k.calls === 1 ? " call" : " calls"),
            duration: time(k.total_ns / 1e6),
            symbol: k.name,
          };
        }),
      };
    }
    case "output_limits":
      return incidence("replies hit the token limit", "limit_hits", { label: "At limit" });
    case "empty_outputs":
      return incidence("replies were empty", "empty_outputs", { label: "Empty replies" });
    case "goodput":
      return incidence("replies missed a deadline", "on_time", {
        invert: true,
        label: "Late replies",
      });
    case "agreement":
      return incidence("replies differed from baseline", "matches", {
        invert: true,
        label: "Differences",
      });
    case "repeat_baseline":
      return incidence(
        subject === trial
          ? "prompts had inconsistent replies"
          : "baseline prompts had inconsistent replies",
        "repeatable",
        {
          invert: true,
          prompts: true,
          label: "Unstable",
        },
      );
    case "validate_candidate": {
      if (trial.verification?.metrics && trial.name === run.selected) {
        const repeat = trial.verification;
        const first = m.requests_per_second;
        const second = repeat.metrics.requests_per_second;
        const original = baseline.metrics.requests_per_second;
        const maximum = Math.max(original, first, second);
        const matched = q.matches + repeat.quality.matches;
        const total = q.total + repeat.quality.total;
        return {
          highlight: count(matched) + "/" + count(total),
          title: "exact replies across two launches",
          bars: [
            ["Baseline", original],
            ["Selected", first],
            ["After restart", second],
          ].map(([label, v]) => ({
            label,
            value: fmt(v, 2) + "\u00a0req/s",
            fraction: v / maximum,
          })),
        };
      }
      return {
        title: "Validate accuracy on fresh prompts",
        bars: [
          meter("Exact matches", q.matches, q.total),
          meter("Repeatable prompts", q.repeatable, q.prompts),
        ],
      };
    }
    case "decode":
    case "first_token": {
      const before = kind === "first_token";
      const first = m.first_share;
      return {
        title: "of wait time " + (before ? "before" : "after") + " the first token",
        highlight: percent(before ? first : 1 - first),
        bars: [first, 1 - first].map((fraction, i) => ({
          label: i ? "Rest of reply" : "First token",
          value: time(m.mean_ms * fraction),
          fraction,
        })),
      };
    }
    case "scheduler":
      return times(
        "Latency at the 95th percentile",
        ["First token", "Full response"],
        [m.ttft_p95_ms, m.p95_ms],
      );
    case "prefix":
    case "skip_cache": {
      const blocks = run.prefix.blocks;
      const size = subject.runtime?.block_size;
      const block = blocks.find((b) => b.size === size) ?? blocks[0];
      const label = block.size === size ? count(size) + "-token blocks" : "Before block alignment";
      return {
        title: block.tokens ? "Potential prefix reuse" : "No reusable prefix blocks",
        bars: [meter(label, block.tokens, run.prefix.input_tokens)],
      };
    }
    case "inspect_failures":
      return {
        title: "No candidate finished",
        warn: true,
        bars: [meter("Failed trials", run.trials.length - 1, run.trials.length)],
      };
    case "review_checks":
    case "control": {
      const rates = subject.rounds.map((r) => r.requests_per_second);
      const max = Math.max(...rates);
      return {
        title: kind === "review_checks" ? "Candidate failed validation" : "Throughput by pass",
        bars: rates.map((v, i) => ({
          label: "Pass " + (i + 1),
          value: fmt(v, 2) + "\u00a0req/s",
          fraction: v / max,
        })),
      };
    }
    default:
      return { title: run.diagnosis.headline, bars: [] };
  }
}
