const servingTests = __HOTKERNEL_SERVING__;
function showServing(run, runIndex) {
  const root = byId("dashboard");
  root.replaceChildren();
  function add(parent, tag, text, style = "") {
    const node = document.createElement(tag);
    node.className = style;
    node.textContent = text ?? "";
    parent.append(node);
    return node;
  }

  const facts = run.diagnosis;
  const engines = { vllm: "vLLM", sglang: "SGLang" };
  const baseline = run.trials[0];
  const complete = run.trials.filter((t) => t.status !== "failed");
  let focus = complete.find((t) => t.name === facts.reviewed_configuration) ?? baseline;
  const comparing = complete.length > 1;
  const winner = run.trials.find((t) => t.name === run.selected);
  const paths = new Map(run.architecture?.trials.map((item) => [item.name, item]));
  function shortlistPrecision(trial, path) {
    const projections = trial.runtime?.projections;
    if (path?.head === "nvfp4_shortlist_bf16_rescore" || projections?.nvfp4_shapes === 1)
      return "NVFP4";
    if (path?.head === "fp8_shortlist_bf16_rescore" || projections?.shortlist) return "FP8";
    return null;
  }
  function trialLabel(trial) {
    const path = paths.get(trial.name);
    if (trial === baseline && path && run.replay === "invariant") return "Invariant vLLM";
    if (run.experiment === "draft") return trial.name;
    if (trial.settings.additional_config?.hotkernel_queue_policy === "tiered")
      return "Tiered queue";
    const precision = shortlistPrecision(trial, path);
    if (trial.settings.additional_config?.hotkernel_pack_bf16) {
      if (trial.settings.additional_config.hotkernel_lookahead)
        return (
          "Suffix " +
          count(trial.settings.speculative_config.num_speculative_tokens) +
          " + lookahead"
        );
      if (path?.draft) return "Packed · suffix " + count(path.draft.max_tokens);
      const requested = trial.settings.speculative_config;
      if (trial.status === "failed" && requested?.method === "suffix")
        return "Packed · suffix " + count(requested.num_speculative_tokens);
      return precision ? "Packed BF16 · " + precision : "Packed BF16";
    }
    if (["decode", "full_vocab", "nvfp4"].includes(run.experiment)) {
      const spec = trial.settings.speculative_config;
      if (spec) {
        const name = spec.method === "suffix" ? "Suffix draft" : "GPU n-gram draft";
        return name + " · " + count(trial.settings.max_num_batched_tokens);
      }
      if (precision && path) {
        const label = path.projection === "decode_only" ? precision : "Dense " + precision;
        const policy = trial.settings.scheduling_policy === "priority" ? "priority" : "FIFO";
        return label + " · " + policy + " · " + count(path.prefill_budget);
      }
      return trial.name;
    }
    if (precision && path)
      return precision + " → BF16 · " + count(path.prefill_budget) + "\u00a0tokens";
    return trial.name;
  }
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
  const limits = run.latency_limits;
  const thresholds = [
    [limits?.ttft_ms, "First token"],
    [limits?.response_ms, "Full response"],
  ]
    .filter(([value]) => value != null)
    .map(([value, name]) => name + "\u00a0≤\u00a0" + value + "\u00a0ms");
  function keepUnits(text) {
    return text
      .replace(/(\d) (ms|req\/s|tokens)\b/g, "$1\u00a0$2")
      .replace(/(\d)-token\b/g, "$1\u2011token")
      .replace(/(\d) (late|missed)\b/g, "$1\u00a0$2");
  }
  function showChart(finding) {
    title.replaceChildren();
    if (finding.highlight) add(title, "strong", finding.highlight + " ");
    title.append(finding.title);
    if (finding.source) add(title, "span", finding.source, "srv-kernel-source");
    graphic.classList.toggle("srv-warning", !!finding.warn);
    graphic.classList.toggle("srv-kernels", !!finding.symbols);
    graphic.replaceChildren();
    for (const { label, value, fraction, detail, symbol, calls, duration } of finding.bars) {
      const item = add(graphic, "li");
      if (symbol) {
        const details = add(item, "details");
        const row = add(details, "summary");
        add(row, "code", label);
        add(row, "span", calls);
        const track = add(row, "span", "", "track");
        track.setAttribute("aria-hidden", "true");
        add(track, "i").style.width = fraction * 100 + "%";
        add(row, "strong", value);
        add(row, "span", duration);
        add(details, "pre", symbol);
        continue;
      }
      const bar = add(item, detail ? "button" : "div", "", "srv-bar");
      add(bar, "span", label);
      const readout = add(bar, "strong", value);
      if (detail) {
        bar.title = label + " · " + detail + " · " + value;
        bar.setAttribute("aria-label", bar.title);
        bar.setAttribute("aria-pressed", "false");
        bar.onclick = () => {
          const showCount = bar.getAttribute("aria-pressed") === "false";
          bar.setAttribute("aria-pressed", String(showCount));
          readout.textContent = showCount ? detail : value;
        };
      }
      const track = add(bar, "span", "", "track");
      track.setAttribute("aria-hidden", "true");
      add(track, "i").style.width = fraction * 100 + "%";
    }
  }

  function explainCheck(parent, action) {
    parent.replaceChildren();
    const notes = add(parent, "dl");
    if (action.kind === "goodput") {
      add(notes, "dt", "Limits");
      add(notes, "dd", thresholds.join(" · "));
    }
    if (action.tested) {
      const trial = action.tested;
      const rate = trial.speedup ? " · " + fmt(trial.speedup, 3) + "× vs " + trial.baseline : "";
      const reason =
        trial.status === "confirmed"
          ? count(trial.matches) + "/" + count(trial.total) + "\u00a0exact"
          : trial.reason;
      add(notes, "dt", trial.status[0].toUpperCase() + trial.status.slice(1));
      add(notes, "dd", trial.configuration + rate + " · " + reason);
    }
    for (const [label, text] of [
      ["Test", action.change],
      ["Verify", action.verify],
    ]) {
      add(notes, "dt", label);
      add(notes, "dd", keepUnits(text));
    }
    const more = add(parent, "details", "", "srv-sources");
    add(more, "summary", "Evidence and sources");
    add(more, "p", keepUnits(action.evidence));
    const links = add(more, "div", "", "srv-links");
    for (const source of action.sources) {
      const link = add(links, "a", source.label);
      link.href = source.url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
    }
  }

  function experiments(toggle, panel) {
    const labels = {
      output_limits: "Token limit",
      empty_outputs: "Empty replies",
      goodput: "Deadlines",
      agreement: "Agreement",
      repeat_baseline: "Repeatability",
      validate_candidate: "Accuracy",
      decode: "Generation",
      first_token: "First token",
      scheduler: "Scheduler",
      prefix: "Prefix cache",
      skip_cache: "Prefix cache",
      inspect_failures: "Failures",
      review_checks: "Validation",
      control: "Drift",
      cuda_kernels: "CUDA kernels",
      fusion: "Fusion",
    };
    const menu = add(intro, "div", "", "srv-topics");
    menu.id = "serving-topics";
    menu.hidden = true;
    intro.insertBefore(menu, graphic);
    menu.setAttribute("role", "group");
    menu.setAttribute("aria-label", "Recommended checks");
    panel.id = "serving-tests";
    panel.hidden = true;
    toggle.setAttribute("aria-controls", menu.id + " " + panel.id);
    toggle.setAttribute("aria-expanded", "false");
    toggle.onclick = () => {
      panel.hidden = !panel.hidden;
      menu.hidden = panel.hidden;
      toggle.setAttribute("aria-expanded", String(!panel.hidden));
    };
    return () => {
      const index = complete.indexOf(focus);
      const actions = servingTests[runIndex][index] ?? facts.actions;
      toggle.textContent = actions.length === 1 ? "1 check" : actions.length + " checks";
      toggle.setAttribute("aria-label", "Recommended checks (" + actions.length + ")");
      menu.replaceChildren();
      for (const action of actions) {
        const button = add(menu, "button", labels[action.kind] ?? action.title);
        button.title = action.title;
      }
      bindRows(menu, (i) => {
        const action = actions[i];
        showChart(servingFinding(run, focus, action));
        explainCheck(panel, action);
      });
    };
  }
  function prefixChart(parent = root) {
    const section = add(parent, "section", "", "srv-prefix");
    const head = add(section, "div", "", "section-head");
    add(head, "h2", "Reusable input tokens");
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
    const choices = complete;
    const measured = !!run.context;
    const form = add(head, "div", "", "srv-pickers");
    function picker(label, items) {
      if (items.length < 2) return null;
      const control = add(form, "select");
      control.setAttribute("aria-label", label);
      for (const item of items) add(control, "option", item);
      return control;
    }
    const config = picker("Task configuration", choices.map(trialLabel));
    if (config) {
      config.selectedIndex = complete.indexOf(focus);
      config.onchange = () => inspect(config.selectedIndex);
    }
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
    if (limits)
      options.push([
        "On time",
        "on_time",
        null,
        thresholds.join(" · ") + ". Each response must meet every limit.",
      ]);
    if (config) options.push(["Exact matches", "matches", null, ""]);
    const select =
      measured &&
      picker(
        "Task metric",
        options.map(([label]) => label),
      );
    if (select) {
      if (!facts.baseline_repeatable)
        select.selectedIndex = options.findIndex(([, key]) => key === "repeatable");
      select.onchange = update;
    }
    const context = add(section, "p");
    context.setAttribute("aria-live", "polite");
    const keyLabel = add(section, "div", "", "srv-task-key");
    const chart = add(section, "dl", "", "srv-groups-chart");
    function tokens(n) {
      return fmt(n, Number.isInteger(n) ? 0 : 1) + "\u00a0tokens";
    }
    function update() {
      const trial = choices[config?.selectedIndex ?? 0];
      if (select && config) {
        const matches = select.lastElementChild;
        matches.disabled = trial === baseline;
        if (matches.disabled && matches.selected) select.selectedIndex = 0;
      }
      const fallback = trial === baseline ? "repeatable" : "matches";
      const [, key, format, explanation] = select
        ? options[select.selectedIndex]
        : options.find((o) => o[1] === fallback);
      let note = explanation;
      const denominator = key === "repeatable" ? "prompts" : "total";
      if (key === "matches") {
        note = "Responses identical to " + trialLabel(baseline) + " for the same prompt and pass.";
      }
      const value = (g) => (format ? g[key] : g[key] / g[denominator]);
      const descending = format || key === "limit_hits" || key === "empty_outputs";
      const groups = [...trial.categories].sort(
        (a, b) => (value(b) - value(a)) * (descending ? 1 : -1),
      );
      const paired = trial !== baseline && key !== "matches";
      const maximum = format
        ? Math.max(...groups.map(value), ...(paired ? baseline.categories.map(value) : [])) || 1
        : 1;
      const text = (g) => (format ? format(g[key]) : ratio(g[key], g[denominator]));
      keyLabel.replaceChildren();
      if (paired) {
        add(keyLabel, "span", trialLabel(baseline), "srv-ref-label");
        add(keyLabel, "span", trialLabel(trial), "srv-focus-label");
      }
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
        if (paired) {
          const original = baseline.categories.find((item) => item.label === g.label);
          const tick = add(track, "b");
          tick.style.left = (100 * value(original)) / maximum + "%";
          const pair = add(row, "div", "", "srv-task-pair");
          add(pair, "span", text(original));
          add(pair, "span", text(g));
          pair.setAttribute(
            "aria-label",
            baseline.name + " " + text(original) + ", " + trial.name + " " + text(g),
          );
        } else add(row, "span", text(g));
      }
    }
    update();
    return (i) => {
      if (config) config.selectedIndex = i;
      update();
    };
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
      add(
        panel,
        "p",
        [
          facts.model_label,
          run.architecture ? run.precision + " reference" : run.precision,
          run.gpu,
          count(run.requests) + "\u00a0prompts × " + count(run.repeats) + "\u00a0passes",
          "Up to " + count(run.concurrency) + "\u00a0active",
        ]
          .filter(Boolean)
          .join(" · "),
      );
      if (run.architecture) {
        const { sm, sms, l2_bytes } = run.architecture.device;
        const phase = run.architecture.priority === "decode" ? "generation" : "prompt processing";
        const strategy =
          run.experiment === "nvfp4"
            ? "FP8 and NVFP4 use the same priority and token budget."
            : `Client latency guided the search toward ${phase}.`;
        add(
          panel,
          "p",
          `SM ${sm} · ${sms} multiprocessors · ${number(l2_bytes / 1048576)}\u00a0MiB L2. ${strategy}`,
        );
      }
      if (imported)
        add(panel, "p", "Saved traces. Compare rates only within the same replay mode.");
      add(panel, "p", keepUnits(facts.headline + ". " + facts.next_step));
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
          : "Request order was " + (run.order ?? "unspecified") + ".";
      if (run.replay) {
        const seed = run.seed == null ? "" : " Seed " + run.seed + ".";
        add(panel, "p", `${modes.get(run.replay) ?? run.replay} ${order}${seed}`);
      }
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
        "The time split measures average user wait, including overlapping requests. Use a GPU profile to identify the underlying kernel.",
      );
      if (baseline.metrics.gap_p99_ms === null && baseline.metrics.intervals > 0)
        add(
          panel,
          "p",
          "Some tokens arrived in groups. A complete p99 gap between individual tokens is unavailable.",
        );
      if (run.experiment === "prefix")
        add(
          panel,
          "p",
          "Each cache trial clears stored prefixes after warmup and before timing every pass.",
        );
    }
    if (limits) {
      const rule =
        !imported && run.trials.length > 1
          ? " Both the total and on-time rates must meet the speed target on every pass, with at least one on-time response. Eligible configurations are ranked by on-time rate."
          : "";
      add(
        panel,
        "p",
        thresholds.join(" · ") +
          ". On-time requests/s counts responses meeting every listed limit, divided by measured wall time. Reaching an output cap still counts as a completion." +
          rule,
      );
    }
    if (baseline && !imported && run.trials.length > 1)
      add(
        panel,
        "p",
        `To pass, a candidate must match every output, handle at least ${fmt((run.min_speedup - 1) * 100)}% more requests per second on every pass and keep response p95 at or below ${time(baseline.metrics.p95_ms).replace(" ", "\u00a0")}. A second baseline run checks for drift.`,
      );
    if (run.require_faster_ttft)
      add(
        panel,
        "p",
        "First-token p95 must be lower than both baseline runs. The same rule applies after a restart. Each run pools requests across passes.",
      );
    if (budget)
      add(
        panel,
        "p",
        "Only identical starting tokens count. A change invalidates later blocks. The estimate excludes warmup, generated tokens and reuse across passes.",
      );
    lengths(panel);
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
    lengths(intro);
    prefixChart();
    const plan = add(root, "details", "", "srv-plan");
    add(plan, "summary", facts.actions[0].title);
    explainCheck(add(plan, "div"), facts.actions[0]);
    method();
    return;
  }
  const multiple = run.trials.length > 1;
  intro.classList.add("srv-overview");
  const top = add(intro, "div", "", "srv-overview-head");
  top.append(title);
  title.setAttribute("aria-live", "polite");
  const toggle = add(top, "button", "", "srv-tests");
  const graphic = add(intro, "ul", "", "srv-finding");
  title.id = "serving-finding";
  graphic.setAttribute("aria-labelledby", title.id);
  const footer = add(intro, "div", "", "srv-context");
  const config = comparing ? options("Inspect findings for", footer) : null;
  if (config) config.onchange = () => inspect(config.selectedIndex);
  else add(footer, "strong", focus.name);
  const comparison = add(footer, "span", "", "srv-reference-rate");
  const scope = add(footer, "div", "", "srv-scope");
  add(scope, "span", facts.model_label.split("/").pop()).title = facts.model_label;
  const load = add(scope, "span", count(run.requests) + "\u00a0prompts");
  add(load, "small", " ×\u00a0" + count(run.repeats) + "\u00a0passes");
  add(scope, "span", count(run.concurrency) + "\u00a0active");
  const copy = add(scope, "button", "", "srv-copy");
  copy.title = "Copy run summary";
  copy.setAttribute("aria-label", copy.title);
  copy.innerHTML =
    '<svg viewBox="0 0 20 20" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><rect x="7" y="7" width="10.5" height="10.5" rx="2"/><path d="M13 5V4a1.5 1.5 0 0 0-1.5-1.5H4A1.5 1.5 0 0 0 2.5 4v7.5A1.5 1.5 0 0 0 4 13h1"/></svg>';
  const feedback = add(copy, "span");
  feedback.setAttribute("role", "status");
  let copied;
  copy.onclick = async () => {
    try {
      await navigator.clipboard.writeText(run.summary);
      feedback.textContent = "Copied";
      clearTimeout(copied);
      copied = setTimeout(() => {
        feedback.textContent = "";
      }, 1800);
    } catch {
      const output =
        intro.querySelector("textarea") ?? add(intro, "textarea", run.summary, "srv-copy-text");
      output.readOnly = true;
      output.setAttribute("aria-label", "Report summary");
      output.select();
    }
  };
  const updateTests = experiments(toggle, add(intro, "div", "", "srv-plan"));
  function overview() {
    if (config) config.selectedIndex = complete.indexOf(focus);
    comparison.replaceChildren();
    if (facts.action === "keep_baseline" || (winner && focus !== winner)) {
      comparison.textContent = facts.headline;
    } else if (focus !== baseline && facts.baseline_repeatable) {
      add(comparison, "strong", fmt(focus.speedup, 2) + "×");
      comparison.append(" throughput ");
      add(comparison, "span", "vs " + trialLabel(baseline));
    } else {
      comparison.textContent = rate(focus.metrics.requests_per_second);
    }
    updateTests();
  }
  overview();

  function options(label, parent) {
    const select = add(parent, "select");
    select.setAttribute("aria-label", label);
    for (const item of complete) add(select, "option", trialLabel(item)).title = item.name;
    select.selectedIndex = complete.indexOf(focus);
    return select;
  }
  const panel = add(root, "section", "", "serving");
  const head = add(panel, "div", "", "section-head");
  const heading = add(head, "h2");
  heading.setAttribute("aria-live", "polite");
  const controls = add(head, "div", "", "switch");
  controls.setAttribute("role", "group");
  controls.setAttribute("aria-label", "Serving metric");
  const cached = (m) => (m.cached_tokens == null ? null : m.cached_tokens / m.input_tokens);
  const metrics = [
    ["Requests/s", "Throughput", (m) => m.requests_per_second, rate, 0.02],
    ["On time", "On-time throughput", (m) => m.goodput_rps, rate, 0.02],
    [
      "Tokens/s",
      "Output tokens",
      (m) => m.tokens_per_second,
      (v) => number(v) + "\u00a0tok/s",
      0.2,
    ],
    ["First token", "First token · p95", (m) => m.ttft_p95_ms, time, 0.02],
    ["Response", "Full response · p95", (m) => m.p95_ms, time, 0.2],
    ["Gap p99", "Time between tokens · p99", (m) => m.gap_p99_ms, time, 0.02],
    ["Cache hits", "Cached input", cached, share, 0.05, 1],
  ]
    .filter(([, , read]) =>
      complete.some(
        (t) =>
          Number.isFinite(read(t.metrics)) &&
          (read !== cached ||
            t.runtime?.cache_enabled ||
            t.metrics.cached_tokens ||
            run.experiment === "prefix"),
      ),
    )
    .map(([label, title, read, format, floor, ceiling]) => ({
      label,
      title,
      read,
      format,
      floor,
      ceiling,
    }));
  if (run.require_faster_ttft) {
    const first = metrics.findIndex((m) => m.label === "First token");
    if (first > 0) metrics.unshift(...metrics.splice(first, 1));
  }
  for (const { label } of metrics) add(controls, "button", label);
  const deadline = limits ? add(panel, "div", "", "srv-deadline") : null;
  if (deadline) {
    for (const label of thresholds) add(deadline, "span", label);
    deadline.setAttribute("aria-live", "polite");
  }
  if (multiple) {
    const header = add(panel, "div", "", "srv-grid srv-header");
    for (const label of [
      "Configuration",
      "",
      "Value",
      "Change",
      "Exact outputs",
      imported ? "Repeatable" : "Decision",
    ])
      add(header, "span", label);
  }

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
            ...(limits
              ? [
                  ["On time", ...page.map((m) => ratio(m.on_time, m.total))],
                  ["On time/s", ...page.map((m) => number(m.goodput_rps, 2))],
                ]
              : []),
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
      const path = paths.get(trial.name);
      if (path) {
        const choices = add(info, "dl", "", "srv-choices");
        function choice(label, value) {
          const pair = add(choices, "div");
          add(pair, "dt", label);
          add(pair, "dd", value);
        }
        choice("Step budget", count(path.prefill_budget) + "\u00a0tokens");
        if (run.experiment === "full_vocab") choice("Output head", "Full BF16 vocabulary");
        if (path.queue_policy === "tiered") choice("Queue", "Tiered by prompt cost and arrival");
        else if (trial.settings.scheduling_policy === "priority")
          choice("Queue", "Short prompts first");
        if (path.projection === "decode_only")
          choice("Decode projections", path.draft ? "Up to 64 rows" : "Up to 16 rows");
        if (path.packing?.fused_swiglu_layers)
          choice("Fused SwiGLU", count(path.packing.fused_swiglu_layers) + "\u00a0layers");
        if (path.packing?.grouped_attention_layers)
          choice(
            "Grouped attention",
            count(path.packing.grouped_attention_layers) + "\u00a0layers",
          );
        if (path.packing?.weight_prefetch) choice("Weight prefetch", "Next layers into L2");
        if (path.packing) {
          choice(
            "Packed BF16",
            `${count(path.packing.layers)}\u00a0layers · ${fmt(path.packing.extra_bytes / 2 ** 20, 1)}\u00a0MiB extra`,
          );
        }
        const spec = trial.settings.speculative_config;
        if (spec) {
          const tokens = spec.num_speculative_tokens;
          const limit = tokens === 1 ? "1 token" : `Up to ${count(tokens)} tokens`;
          if (path.packing?.draft_sha256) choice("Calibrated draft", limit + " · target verified");
          else
            choice(
              spec.method === "suffix" ? "Suffix draft" : "N-gram draft",
              limit + " from this request",
            );
          if (path.draft?.lookahead_proposals)
            choice("Lookahead", count(path.draft.lookahead_proposals) + " proposals");
          const acceptance = path.draft?.acceptance;
          if (acceptance) {
            const restart = path.draft.restart_acceptance;
            const avg = (sample) => fmt(sample.accepted_per_step, 3);
            choice(
              "Accepted per step",
              restart ? avg(acceptance) + " · " + avg(restart) + " after restart" : avg(acceptance),
            );
            choice(
              "Accepted by target",
              count(acceptance.accepted) +
                " of " +
                count(acceptance.verified_slots) +
                " draft slots in " +
                count(acceptance.steps) +
                " batch steps · all sources, before output limits",
            );
          }
        }
        if (path.qk_rope_fusion !== null)
          choice("QK + RoPE switch", path.qk_rope_fusion ? "On" : "Off");
        const size = trial.runtime?.projections?.shortlist;
        if (size)
          add(
            info,
            "p",
            `Greedy only. ${shortlistPrecision(trial, path)} selects ${size} tokens for BF16 rescoring. The shortlist can miss the best token on new prompts.`,
          );
      }
      if (trial !== baseline && q.stable_prompts > 0 && q.stable_prompts < q.prompts)
        add(
          info,
          "p",
          `Of the prompts with a consistent baseline, ${ratio(q.stable_matches, q.stable_prompts)} matched in every pass.`,
        );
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

  const bars = [];
  function configRow(trial) {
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
    add(line, "span", trialLabel(trial), "srv-name").title = name;
    breakdown(trial, row);
    if (status === "failed") {
      line.classList.add("srv-failed");
      add(line, "span", "Failed", "srv-status caution");
      add(line, "span", trial.reason, "srv-reason");
      return;
    }
    const track = add(line, "span", "", "track");
    track.setAttribute("aria-hidden", "true");
    const bar = add(track, "i", "", chosen ? "srv-win" : trial === baseline ? "base" : "");
    const value = add(line, "span", "", "srv-value");
    const change = add(line, "span", "", "srv-delta");
    const exact = add(line, "span", "", "srv-matches");
    if (trial !== baseline) {
      exact.textContent = ratio(quality.matches, quality.total);
      if (quality.matches !== quality.total) exact.classList.add("caution");
    } else {
      exact.textContent = "—";
      exact.classList.add("srv-blank");
    }
    const decision = add(
      line,
      "span",
      imported ? ratio(quality.repeatable, quality.prompts) : labels[status],
      "srv-status " + (imported ? "srv-stable" : chosen ? "positive" : ""),
    );
    if (imported && quality.repeatable !== quality.prompts) decision.classList.add("caution");
    if (status === "rejected") add(line, "span", trial.reason, "srv-reason");
    bars.push({ bar, value, change, trial });
  }
  if (multiple) {
    configRow(baseline);
    for (const t of complete.slice(1).sort((a, b) => b.speedup - a.speedup)) configRow(t);
    for (const t of run.trials.filter((entry) => entry.status === "failed")) configRow(t);
  }
  for (const [label, replay] of [
    ["Baseline recheck", baseline.recheck],
    ["Selected after restart", winner?.verification],
  ]) {
    if (!replay) continue;
    if ("error" in replay) {
      add(panel, "p", "The baseline recheck failed. Keep the original settings.", "note");
      continue;
    }
    const { metrics, quality } = replay;
    const line = add(panel, "p", "", "note srv-repeat");
    add(line, "span", `${label} · ${rate(metrics.requests_per_second)}`);
    if (run.require_faster_ttft) add(line, "span", "First-token p95 " + time(metrics.ttft_p95_ms));
    add(line, "span", "Response p95 " + time(metrics.p95_ms));
    add(line, "span", ratio(quality.matches, quality.total) + " exact");
  }

  const evidence = add(panel, "div", "", "srv-evidence" + (multiple ? " srv-separated" : ""));
  const left = add(evidence, "div", "", "srv-trend");
  const tools = add(left, "div", "", "section-head");
  const chartTitle = add(tools, "h3");
  const compare = comparing ? options("Inspect configuration", tools) : null;
  const graph = add(left, "div", "", "srv-graph");
  const right = add(evidence, "div", "", "srv-review");
  right.setAttribute("role", "group");
  function detailLine(parent, name, value, width, warn) {
    const item = add(parent, "div", "", "srv-line");
    add(item, "span", name);
    const track = add(item, "div", "", "track");
    add(track, "i", "", warn ? "loss" : "").style.width = 100 * width + "%";
    add(item, "strong", value, warn ? "caution" : "");
  }
  function review() {
    right.replaceChildren();
    right.setAttribute("aria-label", focus.name + " timing and output checks");
    const m = focus.metrics;
    const q = focus.quality;
    if (deadline) {
      const message = deadline.querySelector("strong") ?? add(deadline, "strong");
      message.textContent =
        focus.name + " · " + ratio(m.on_time, m.total) + " on time · " + rate(m.goodput_rps);
    }
    if (Number.isFinite(m.first_share)) {
      const row = add(right, "div", "", "srv-budget");
      add(row, "h3", "Mean request time");
      add(row, "strong", time(m.mean_ms));
      const split = add(right, "div", "", "srv-wait track");
      add(split, "i").style.width = 100 * m.first_share + "%";
      const key = add(right, "div", "", "srv-stage");
      for (const [name, portion] of [
        ["To first token", m.first_share],
        ["After first token", 1 - m.first_share],
      ]) {
        const part = add(key, "div");
        add(part, "span", name);
        add(part, "strong", time(m.mean_ms * portion));
        add(part, "small", fmt(portion * 100, 1) + "%");
      }
    }
    const stats = add(right, "div", "", "srv-quality");
    add(stats, "h3", "Output checks");
    detailLine(
      stats,
      "Repeatable prompts",
      ratio(q.repeatable, q.prompts),
      q.repeatable / q.prompts,
      q.repeatable < q.prompts,
    );
    if (focus !== baseline)
      detailLine(
        stats,
        "Exact outputs",
        ratio(q.matches, q.total),
        q.matches / q.total,
        q.matches < q.total,
      );
    const check = focus.verification;
    if (check?.quality) {
      const { matches, total } = check.quality;
      detailLine(
        stats,
        "Exact after restart",
        ratio(matches, total),
        matches / total,
        matches < total,
      );
    }
    detailLine(
      stats,
      "At output limit",
      ratio(m.limit_hits, m.total),
      m.limit_hits / m.total,
      m.limit_hits > 0,
    );
    if (m.empty_outputs)
      detailLine(
        stats,
        "Empty replies",
        ratio(m.empty_outputs, m.total),
        m.empty_outputs / m.total,
        true,
      );
    if (limits)
      detailLine(stats, "Within limits", ratio(m.on_time, m.total), m.on_time / m.total, false);
    add(stats, "p", "Task accuracy was not measured.", "note");
    const paired = facts.comparison?.paired;
    if (paired && focus === winner && run.require_faster_ttft) {
      const { faster_ttft_passes: wins, passes, long_prompts: tail } = paired;
      add(stats, "h3", "Passes with lower first-token p95");
      detailLine(stats, "All prompts", ratio(wins, passes), wins / passes, false);
      if (tail) {
        const faster = tail.faster_ttft_passes;
        detailLine(
          stats,
          "≥" + count(tail.input_min) + "\u00a0tokens",
          ratio(faster, passes),
          faster / passes,
          tail.worst_delta_ms > 0,
        );
      }
    }
  }
  let metric;
  function plot() {
    chartTitle.textContent = multiple ? metric.title + " by pass" : "Individual passes";
    graph.replaceChildren();
    servingPasses(graph, add, baseline, focus, metric, trialLabel);
    if (!Number.isFinite(metric.read(focus.metrics)))
      add(
        graph,
        "p",
        "This configuration lacks complete measurements for the selected metric.",
        "note",
      );
  }
  const taskConfig = baseline.categories ? categories() : null;
  function inspect(i) {
    focus = complete[i];
    if (compare) compare.selectedIndex = i;
    taskConfig?.(i);
    overview();
    plot();
    review();
  }
  if (compare) compare.onchange = () => inspect(compare.selectedIndex);
  review();
  bindRows(controls, (index) => {
    metric = metrics[index];
    const { read, format } = metric;
    const base = read(baseline.metrics);
    const maximum = metric.ceiling ?? Math.max(...complete.map((t) => read(t.metrics) ?? 0));
    heading.textContent = metric.title;
    if (deadline) deadline.hidden = metric.label !== "On time";
    for (const { bar, value, change, trial } of bars) {
      const actual = read(trial.metrics);
      value.textContent = Number.isFinite(actual) ? format(actual) : "—";
      value.title =
        format === rate && actual >= 10000
          ? fmt(actual, 2) + " req/s"
          : metric.label === "Tokens/s" && actual >= 10000
            ? fmt(actual, 2) + " tok/s"
            : "";
      bar.style.width = maximum && Number.isFinite(actual) ? (100 * actual) / maximum + "%" : "0";
      const percent = base && Number.isFinite(actual) ? (actual / base - 1) * 100 : null;
      change.textContent =
        trial === baseline || percent === null
          ? "—"
          : (percent > 0 ? "+" : "") + fmt(percent) + "%";
    }
    plot();
  });
  if (!multiple) {
    const extra = add(panel, "details", "", "srv-details");
    add(extra, "summary", "Pass data and engine settings");
    breakdown(baseline, extra);
  }
  if (budget) {
    const details = add(root, "details", "", "srv-cache");
    add(details, "summary", "Prefix cache estimate");
    if (run.experiment === "prefix") details.open = true;
    prefixChart(details);
  }
  method();
}
