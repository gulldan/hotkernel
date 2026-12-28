function showServing(run) {
  const root = byId("dashboard");
  root.replaceChildren();
  function add(parent, tag, text, style = "") {
    const node = document.createElement(tag);
    node.className = style;
    node.textContent = text ?? "";
    parent.append(node);
    return node;
  }

  const engines = { vllm: "vLLM", sglang: "SGLang" };
  const baseline = run.trials[0];
  const winner = run.trials.find((t) => t.name === run.selected);
  const number = (v, places = 1) =>
    v >= 10000
      ? v.toLocaleString("en-US", { notation: "compact", maximumSignificantDigits: 4 })
      : fmt(v, places);
  const rate = (v) => number(v, 2) + "\u00a0req/s";
  const ratio = (n, total) => count(n) + "/" + count(total);
  const intro = add(root, "div", "", "lead");
  const title = add(intro, "h1");
  const imported = run.experiment === "analysis";
  const share = (fraction) =>
    !Number.isFinite(fraction)
      ? "—"
      : fraction > 0 && fraction < 0.0001
        ? "<0.01%"
        : fmt(fraction * 100, fraction === 0 ? 0 : 2) + "%";
  const budget = run.prefix;
  function prefixChart() {
    const section = add(root, "section", "", "srv-prefix");
    const head = add(section, "div", "", "section-head");
    add(head, "h2", "How many input tokens could be reused?");
    const label = add(head, "label", "Block size ");
    const select = add(label, "select");
    for (const b of budget.blocks)
      add(select, "option", count(b.size) + (b.size === 1 ? " token" : " tokens")).value = b.size;
    const size = baseline?.runtime?.block_size;
    if (budget.blocks.some((b) => b.size === size)) select.value = String(size);
    const scope = add(
      section,
      "p",
      `${count(run.requests)}\u00a0prompts · ${count(budget.input_tokens)}\u00a0input\u00a0tokens · Longest\u00a0match\u00a0${count(budget.max_shared_tokens)}\u00a0tokens`,
    );
    if (budget.scopes > 1) scope.append(` · ${count(budget.scopes)}\u00a0isolated\u00a0groups`);
    const line = add(section, "div", "", "srv-budget");
    line.setAttribute("aria-live", "polite");
    const possible = add(line, "strong");
    const distinct = add(line, "span");
    const bar = add(add(section, "div", "", "track"), "i");
    const note = add(section, "p", "", "note");
    function update() {
      const b = budget.blocks[select.selectedIndex];
      const value = b.tokens / budget.input_tokens;
      possible.textContent = b.tokens
        ? `Up to ${count(b.tokens)} reusable · ${share(value)}`
        : "No reusable blocks";
      distinct.textContent = `${count(budget.input_tokens - b.tokens)} to process`;
      bar.style.width = 100 * value + "%";
      const context = size === b.size ? "Baseline block size. " : "Hypothetical block size. ";
      note.textContent =
        context +
        (b.tokens === 0
          ? "No two prompts share a full block in the same group."
          : "This estimate assumes an empty cache at the start of a pass, complete blocks and no eviction. Concurrent requests can miss the same prefix.");
    }
    select.addEventListener("change", update);
    update();
  }

  function categories() {
    const section = add(root, "section", "", "srv-groups");
    const head = add(section, "div", "", "section-head");
    add(head, "h2", "By task");
    const choices = run.trials.filter((t) => t.categories);
    const measured = run.context && "p95_ms" in baseline.categories[0];
    const form = add(head, "div", "", "srv-pickers");
    function picker(label, items) {
      if (items.length < 2) return null;
      const control = add(form, "select");
      control.setAttribute("aria-label", label);
      for (const item of items) add(control, "option", item);
      control.addEventListener("change", update);
      return control;
    }
    const config = picker(
      "Task configuration",
      choices.map((t) => t.name),
    );
    if (!measured && config) config.selectedIndex = 1;
    const options = [
      ["Response p95", "p95_ms", time, "Time to finish 95% of responses, including queueing."],
      [
        "First token p95",
        "ttft_p95_ms",
        time,
        "Time to start 95% of responses, including queueing.",
      ],
      ["Median input", "input_p50", tokens, "Prompt length in tokens, excluding warmup."],
      [
        "Median output",
        "output_p50",
        tokens,
        "Generated tokens per response, excluding the end token.",
      ],
      [
        "Output limits",
        "limit_hits",
        null,
        "Responses that reached the output limit without an end token.",
      ],
      ["Repeatability", "repeatable", null, "Prompts with the same answer in every pass."],
    ];
    if (choices.some((t) => t.metrics.empty_outputs))
      options.push([
        "Empty replies",
        "empty_outputs",
        null,
        "Responses that started with the end token.",
      ]);
    if (choices.length > 1) options.push(["Agreement", "matches", null, ""]);
    const select =
      measured &&
      picker(
        "Task metric",
        options.map(([label]) => label),
      );
    const context = add(section, "p");
    context.setAttribute("aria-live", "polite");
    const chart = add(section, "dl", "", "srv-groups-chart");
    function tokens(n) {
      return fmt(n, Number.isInteger(n) ? 0 : 1) + "\u00a0tokens";
    }
    function update() {
      const trial = choices[config?.selectedIndex ?? (measured ? 0 : choices.length - 1)];
      const stable = baseline.quality.repeatable === run.requests;
      const fallback = trial === baseline ? "repeatable" : "matches";
      let [, key, format, note] = select
        ? options[select.selectedIndex]
        : options.find((o) => o[1] === fallback);
      let denominator = key === "repeatable" ? "prompts" : "total";
      if (key === "matches") {
        if (stable) {
          key = "stable_matches";
          denominator = "prompts";
        }
        note =
          (stable ? "Prompts matching in every pass" : "Exact outputs across all passes") +
          " vs. " +
          baseline.name +
          ".";
      }
      const value = (g) => (format ? g[key] : g[key] / g[denominator]);
      const descending = format || key === "limit_hits" || key === "empty_outputs";
      const groups = [...trial.categories].sort(
        (a, b) => (value(b) - value(a)) * (descending ? 1 : -1),
      );
      const maximum = format ? value(groups[0]) || 1 : 1;
      const equal = groups.every((g) => g.prompts === groups[0].prompts);
      const size = (g) => count(g.prompts) + (g.prompts === 1 ? " prompt" : " prompts");
      context.textContent = format && equal ? note + " " + size(groups[0]) + " per task." : note;
      chart.replaceChildren();
      for (const g of groups) {
        const term = add(chart, "dt", g.label);
        if (format && !equal) add(term, "small", size(g));
        const row = add(chart, "dd");
        const track = add(row, "div", "", "track");
        track.setAttribute("aria-hidden", "true");
        add(track, "i").style.width = (100 * value(g)) / maximum + "%";
        add(row, "span", format ? format(g[key]) : ratio(g[key], g[denominator]));
      }
    }
    update();
  }

  function lengths(parent) {
    const c = run.context;
    if (!c) return;
    const line = add(parent, "p", "", "srv-lengths");
    add(
      line,
      "span",
      `Input · median\u00a0${fmt(c.input_p50, Number.isInteger(c.input_p50) ? 0 : 1)} · p95\u00a0${count(c.input_p95)} · max\u00a0${count(c.input_max)}\u00a0tokens`,
    );
    const used = baseline?.metrics.max_used;
    add(line, "span", `Input + output budget\u00a0${count(c.max_requested)}`);
    if (used) add(line, "span", `Longest sequence\u00a0${count(used)}`);
    if (c.configured) add(line, "span", `Window\u00a0${count(c.configured)}`);
  }
  function method() {
    const panel = add(root, "details", "", "srv-method");
    add(panel, "summary", baseline ? "How this was measured" : "How reuse was estimated");
    if (baseline) {
      const modes = new Map([
        ["continuous", "Each completed request released a slot for the next one."],
        ["fixed", "Each group finished before the next group started."],
        [
          "invariant",
          "The engine was asked to keep outputs independent of batch composition. Slots were refilled continuously.",
        ],
      ]);
      const order =
        run.order === "alternating"
          ? "Forward and reverse order alternated."
          : "Order: " + run.order + ".";
      add(panel, "p", `${modes.get(run.replay) ?? run.replay} ${order} Seed ${run.seed}.`);
      add(
        panel,
        "p",
        "First token includes queueing and prompt processing. Response is the full request. The p95 value covers 95% of observations. Gap p99 measures pauses between single streamed tokens. A dash means the measurement was unavailable.",
      );
      add(
        panel,
        "p",
        "Repeatable counts prompts with identical tokens across passes. Exact outputs compare each response with the baseline in the same pass, up to the token limit. Check task accuracy separately.",
      );
      add(
        panel,
        "p",
        "The time split adds up request durations, including overlapping requests. It shows where users waited.",
      );
      if (run.experiment === "prefix")
        add(
          panel,
          "p",
          "Each cache trial clears stored prefixes after warmup and before timing every pass.",
        );
    }
    if (baseline && !imported && run.trials.length > 1)
      add(
        panel,
        "p",
        `To pass, a candidate must match every output, handle at least ${fmt((run.min_speedup - 1) * 100)}% more requests per second on every pass and keep p95 at or below ${time(baseline.metrics.p95_ms).replace(" ", "\u00a0")}. A second baseline run checks for drift.`,
      );
    if (budget)
      add(
        panel,
        "p",
        "Only identical starting tokens count. A change invalidates later blocks. The estimate excludes warmup, generated tokens and reuse across passes.",
      );
    add(panel, "p", "Workload SHA-256");
    add(panel, "code", run.workload_sha256);
    if (baseline?.quality.output_sha256) {
      add(panel, "p", "Output SHA-256 by pass. Identical passes share one line.");
      for (const t of run.trials) {
        if (!t.quality?.output_sha256) continue;
        const hashes = t.quality.output_sha256;
        for (const hash of new Set(hashes)) {
          const passes = hashes.flatMap((h, i) => (h === hash ? [i + 1] : []));
          add(
            panel,
            "p",
            t.name + " · " + (passes.length > 1 ? "Passes " : "Pass ") + passes.join(", "),
          );
          add(panel, "code", hash);
        }
      }
    }
  }

  if (!baseline) {
    title.textContent = budget.max_shared_tokens
      ? `At most ${share(budget.blocks[0].tokens / budget.input_tokens)} of input repeats`
      : "No shared prompt prefixes";
    add(
      intro,
      "p",
      budget.max_shared_tokens
        ? "Select the block size reported by your engine to estimate how much of that overlap it can use."
        : "Skip a prefix cache trial for this workload.",
    );
    lengths(intro);
    prefixChart();
    method();
    return;
  }
  if (imported || run.trials.length === 1) {
    const q = baseline.quality;
    const other = run.trials[1];
    const name = Object.hasOwn(engines, baseline.engine) ? engines[baseline.engine] : baseline.name;
    if (
      run.trials.length === 2 &&
      q.repeatable === q.prompts &&
      other.quality.repeatable === q.prompts
    ) {
      const subject = baseline.engine === other.engine ? "The settings" : "The engines";
      title.textContent = `${subject} agreed on ${count(other.quality.stable_matches)} of ${count(q.prompts)} answers`;
      add(
        intro,
        "p",
        `Each repeated its own answers exactly across all ${count(run.repeats)} passes.`,
      );
    } else {
      title.textContent = `${name} repeated ${count(q.repeatable)} of ${count(q.prompts)} answers`;
      const rateText = `${baseline.name} averaged ${rate(baseline.metrics.requests_per_second)} over ${run.repeats} passes.`;
      add(
        intro,
        "p",
        q.repeatable === q.prompts
          ? rateText
          : `${count(q.prompts - q.repeatable)} answers changed over ${run.repeats} passes. Verify task accuracy before switching settings.`,
      );
    }
  } else if (winner) {
    title.append(winner.name + " handled ");
    add(title, "em", fmt((winner.speedup - 1) * 100) + "% more");
    title.append(" requests per second");
    add(
      intro,
      "p",
      `${rate(baseline.metrics.requests_per_second)} → ${rate(winner.metrics.requests_per_second)} with ${count(winner.quality.matches)} exact output matches.`,
    );
  } else {
    title.textContent = "Keep the " + engines[baseline.engine] + " baseline";
    const q = baseline.quality;
    const fastest = run.trials
      .slice(1)
      .filter((t) => t.status !== "failed")
      .sort((a, b) => b.speedup - a.speedup)[0];
    let reason;
    if (q.repeatable < q.prompts) {
      const gain =
        fastest?.speedup > 1
          ? `${fastest.name} handled ${fmt((fastest.speedup - 1) * 100)}% more requests per second. `
          : "";
      reason =
        gain +
        `The baseline changed its answer on ${count(q.prompts - q.repeatable)} of ${count(q.prompts)} prompts.`;
    } else if (!fastest) reason = "No candidate completed the test.";
    else if (fastest.speedup <= 1)
      reason = `No candidate exceeded ${rate(baseline.metrics.requests_per_second)}.`;
    else if (fastest.quality.matches < fastest.quality.total)
      reason = `${fastest.name} reached ${rate(fastest.metrics.requests_per_second)}, but ${ratio(fastest.quality.total - fastest.quality.matches, fastest.quality.total)} outputs changed.`;
    else if (fastest.speedup < run.min_speedup)
      reason = `${fastest.name} matched every output. The ${fmt((fastest.speedup - 1) * 100)}% gain fell short of the ${fmt((run.min_speedup - 1) * 100)}% target.`;
    else
      reason = `${fastest.name} reached ${rate(fastest.metrics.requests_per_second)}. ${fastest.reason.replace(/\.?$/, ".")}`;
    add(intro, "p", reason);
  }

  if (baseline.metrics.empty_outputs) {
    const m = baseline.metrics;
    add(
      intro,
      "p",
      ratio(m.empty_outputs, m.total) +
        " baseline replies ended before producing text. These replies count toward throughput.",
      "srv-empty",
    );
  }
  const panel = add(root, "section", "", "serving");
  const head = add(panel, "div", "", "section-head");
  const heading = add(head, "h2");
  heading.setAttribute("aria-live", "polite");
  const controls = add(head, "div", "", "switch");
  controls.setAttribute("role", "group");
  controls.setAttribute("aria-label", "Serving metric");
  const metrics = [
    ["Requests/s", "requests_per_second", "Throughput", rate],
    ["Tokens/s", "tokens_per_second", "Output tokens", (v) => number(v) + "\u00a0tok/s"],
    ["First token", "ttft_p95_ms", "Time to first token · p95", time],
    ["Response", "p95_ms", "Full response · p95", time],
  ];
  const cached = (m) => (m.cached_tokens == null ? null : m.cached_tokens / m.input_tokens);
  if (budget) {
    metrics.push(["Gap p99", "gap_p99_ms", "Time between tokens · p99", time]);
    metrics.push(["Cache hits", "cached_tokens", "Observed share of cached input", share]);
  }
  for (const [label] of metrics) add(controls, "button", label);
  const path = run.model.split("/").filter(Boolean);
  const model =
    path.at(-2) === "snapshots" && path.at(-3)?.startsWith("models--")
      ? path.at(-3).slice(8).replaceAll("--", "/")
      : path.at(-1) || run.model;
  const meta = add(panel, "p", "", "srv-meta");
  add(meta, "span", `${model} · ${run.precision || "BF16"}`);
  add(
    meta,
    "span",
    `${count(run.requests)}\u00a0requests ×\u00a0${count(run.repeats)}\u00a0passes · Up\u00a0to\u00a0${count(run.concurrency)}\u00a0active`,
  );
  const modes = new Map([
    ["fixed", "Fixed groups"],
    ["invariant", "Batch invariance"],
    ["continuous", "Continuous"],
  ]);
  if (run.replay) add(meta, "span", modes.get(run.replay) ?? run.replay);
  const header = add(panel, "div", "", "srv-grid srv-header");
  for (const label of [
    "Configuration",
    "",
    "Value",
    "vs. baseline",
    "Exact outputs",
    imported ? "Repeatable" : "Decision",
  ])
    add(header, "span", label);

  function breakdown(trial, row) {
    const { quality: q, settings, rounds } = trial;
    const body = add(row, "div", "", "srv-breakdown");
    const info = add(body, "div");
    if (trial.status !== "failed") {
      const passes = add(body, "div", "", "srv-passes");
      body.prepend(passes);
      const columns = 3;
      const display = add(passes, "div");
      function showPasses(start) {
        const page = rounds.slice(start, start + columns);
        display.innerHTML = table(
          ["Metric", ...page.map((_, i) => "Pass " + count(start + i + 1))],
          [
            ["Requests/s", ...page.map((m) => number(m.requests_per_second, 2))],
            ["Tokens/s", ...page.map((m) => number(m.tokens_per_second))],
            ["First token p50", ...page.map((m) => time(m.ttft_p50_ms))],
            ["First token p95", ...page.map((m) => time(m.ttft_p95_ms))],
            ["Response p50", ...page.map((m) => time(m.p50_ms))],
            ["Response p95", ...page.map((m) => time(m.p95_ms))],
            ["At token limit", ...page.map((m) => ratio(m.limit_hits, m.total))],
            ...(trial.metrics.empty_outputs
              ? [["Empty replies", ...page.map((m) => ratio(m.empty_outputs, m.total))]]
              : []),
            ...(budget
              ? [
                  ["Gap p99", ...page.map((m) => time(m.gap_p99_ms))],
                  ["Cached input", ...page.map((m) => share(cached(m)))],
                ]
              : []),
          ],
        );
      }
      if (rounds.length > columns) {
        const label = add(passes, "label", "Passes ");
        passes.prepend(label);
        const select = add(label, "select");
        for (let i = 0; i < rounds.length; i += columns) {
          const end = Math.min(i + columns, rounds.length);
          add(
            select,
            "option",
            i + 1 === end ? count(end) : count(i + 1) + "–" + count(end),
          ).value = i;
        }
        select.onchange = () => showPasses(Number(select.value));
      }
      showPasses(0);
      add(
        info,
        "p",
        `${ratio(q.repeatable, q.prompts)} prompts produced the same output across passes.`,
      );
      if (trial !== baseline && q.stable_prompts > 0 && q.stable_prompts < q.prompts)
        add(
          info,
          "p",
          `Of the prompts with a consistent baseline, ${ratio(q.stable_matches, q.stable_prompts)} matched in every pass.`,
        );
      if (trial.status === "rejected") add(info, "p", trial.reason, "note");
    }
    const flags = add(info, "details", "", "srv-flags");
    if (trial.status === "failed") flags.open = true;
    add(flags, "summary", "Engine settings");
    const list = add(flags, "dl", "", "srv-settings");
    function setting(key, value) {
      if (value && typeof value === "object" && !Array.isArray(value)) {
        for (const [k, v] of Object.entries(value)) setting(key + "." + k, v);
        return;
      }
      const pair = add(list, "div");
      const label = add(pair, "dt");
      for (const part of key.split(/(?<=[._])/)) label.append(part, document.createElement("wbr"));
      add(pair, "dd", Array.isArray(value) ? value.join(", ") : String(value));
    }
    if (trial.version)
      setting(
        Object.hasOwn(engines, trial.engine) ? engines[trial.engine] : trial.engine,
        trial.version,
      );
    if (trial.runtime)
      for (const [key, value] of Object.entries(trial.runtime))
        if (value !== null) setting(key, value);
    if (trial.torch) setting("PyTorch", trial.torch);
    for (const [key, value] of Object.entries(settings)) setting(key, value);
  }

  function explain(trial) {
    const issues = [];
    const slow = trial.rounds.flatMap((round, i) =>
      round.requests_per_second < baseline.rounds[i].requests_per_second * run.min_speedup
        ? [i + 1]
        : [],
    );
    if (slow.length)
      issues.push(
        slow.length === trial.rounds.length
          ? "Below target in every pass"
          : "Below target in " + (slow.length === 1 ? "pass " : "passes ") + slow.join(", "),
      );
    const p95 = trial.metrics.p95_ms / baseline.metrics.p95_ms;
    if (p95 > 1) issues.push("Response p95 +" + fmt((p95 - 1) * 100) + "%");
    if (trial.quality.matches < trial.quality.total) issues.push("Output changed");
    if (!issues.length) return trial.reason;
    return issues.join(" · ");
  }

  const bars = run.trials.map((trial) => {
    const { name, status, quality } = trial;
    const chosen = trial === winner;
    const labels = {
      baseline: "Baseline",
      confirmed: chosen ? "Selected" : "Passed",
      rejected: "Rejected",
      failed: "Failed",
    };
    const row = add(panel, "details", "", "srv-row");
    const line = add(row, "summary", "", "srv-grid");
    add(line, "span", name, "srv-name");
    const track = add(line, "span", "", "track");
    const bar = add(track, "i", "", chosen ? "srv-win" : trial === baseline ? "base" : "");
    const value = add(line, "span", "", "srv-value");
    const change = add(line, "span", "", "srv-delta");
    const exact = add(line, "span", "", "srv-matches");
    if (trial !== baseline && status !== "failed") {
      exact.textContent = ratio(quality.matches, quality.total);
      if (quality.matches !== quality.total) exact.classList.add("caution");
    } else {
      exact.textContent = "—";
      exact.classList.add("srv-blank");
    }
    add(
      line,
      "span",
      imported ? ratio(quality.repeatable, quality.prompts) : labels[status],
      "srv-status " +
        (imported ? "srv-stable" : chosen ? "positive" : status === "failed" ? "caution" : ""),
    );
    breakdown(trial, row);
    if (status === "failed") {
      line.classList.add("srv-failed");
      add(line, "span", trial.reason, "srv-reason");
      return null;
    }
    if (status === "rejected") {
      const reason = explain(trial);
      if (reason) add(line, "span", reason, "srv-reason");
    }
    return { bar, value, change, trial };
  });
  const unavailable = add(panel, "p", "", "note");
  bindRows(controls, (index) => {
    const [, key, label, format] = metrics[index];
    const measure = (trial) =>
      key === "cached_tokens" ? cached(trial.metrics) : trial.metrics[key];
    const base = measure(baseline);
    const maximum =
      key === "cached_tokens" ? 1 : Math.max(...bars.map((r) => (r ? (measure(r.trial) ?? 0) : 0)));
    heading.textContent = label;
    unavailable.hidden = bars.some((entry) => entry && Number.isFinite(measure(entry.trial)));
    if (!unavailable.hidden)
      unavailable.textContent =
        key === "gap_p99_ms"
          ? "No complete sequence of single-token arrivals was recorded. Chunked streams hide the gaps within each chunk."
          : "The runtime did not report cached input for every request.";
    for (const entry of bars) {
      if (!entry) continue;
      const { bar, value, change, trial } = entry;
      const actual = measure(trial);
      value.textContent = format(actual);
      value.title =
        index < 2 && actual >= 10000 ? fmt(actual, 2) + (index ? " tok/s" : " req/s") : "";
      bar.style.width = maximum ? `${(actual / maximum) * 100}%` : "0";
      const percent = base && Number.isFinite(actual) ? (actual / base - 1) * 100 : null;
      change.textContent =
        trial === baseline || percent === null
          ? "—"
          : (percent > 0 ? "+" : "") + fmt(percent) + "%";
    }
  });
  if (baseline.recheck) {
    const replay = baseline.recheck;
    add(
      panel,
      "p",
      replay.error
        ? "The baseline recheck failed. Keep the original settings."
        : `Baseline recheck · ${rate(replay.metrics.requests_per_second)} · p95 ${time(replay.metrics.p95_ms)} · ${ratio(replay.quality.matches, replay.quality.total)} exact matches`,
      "note",
    );
  }
  if (budget) {
    const m = baseline.metrics;
    const after = 1 - m.first_share;
    const rates = baseline.rounds.map((r) => r.requests_per_second);
    const range = `${number(Math.min(...rates), 2)}–${rate(Math.max(...rates))}`;
    const split = add(panel, "div", "", "srv-split");
    const line = add(split, "div", "", "srv-budget");
    add(line, "strong", "Baseline request time");
    add(line, "span", `Throughput range ${range}`);
    const track = add(split, "div", "", "track");
    add(track, "i", "", "base").style.width = 100 * m.first_share + "%";
    const keys = add(split, "div", "", "srv-budget");
    add(keys, "span", `First token\u00a0${share(m.first_share)}`);
    add(keys, "span", `After first token\u00a0${share(after)}`);
  }
  lengths(panel);
  if (baseline.categories) categories();
  if (!budget && !imported && run.trials.length > 1) {
    const gain = Number(((run.min_speedup - 1) * 100).toFixed(6));
    add(
      panel,
      "p",
      `A candidate needs at least ${gain}% more requests per second in every pass, identical output tokens and a p95 response time of ${time(baseline.metrics.p95_ms).replace(" ", "\u00a0")} or less.`,
      "note",
    );
  }
  if (budget) {
    prefixChart();
    method();
  }
}
