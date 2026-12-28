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
  const rate = (v) => fmt(v, 2) + "\u00a0req/s";
  const ratio = (n, total) => count(n) + "/" + count(total);
  const intro = add(root, "div", "", "lead");
  const title = add(intro, "h1");
  if (winner) {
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
    else
      reason = `${fastest.name} reached ${rate(fastest.metrics.requests_per_second)}. ${fastest.reason.replace(/\.?$/, ".")}`;
    add(intro, "p", reason);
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
    ["Tokens/s", "tokens_per_second", "Output tokens", (v) => fmt(v) + " tok/s"],
    ["First token", "ttft_p95_ms", "Time to first token · p95", time],
    ["Response", "p95_ms", "Full response · p95", time],
  ];
  for (const [label] of metrics) add(controls, "button", label);
  const path = run.model.split("/").filter(Boolean);
  const model =
    path.at(-2) === "snapshots" && path.at(-3)?.startsWith("models--")
      ? path.at(-3).slice(8).replaceAll("--", "/")
      : path.at(-1) || run.model;
  const meta = add(panel, "p", "", "srv-meta");
  add(meta, "span", `${model} · BF16`);
  add(
    meta,
    "span",
    `${count(run.requests)}\u00a0requests ×\u00a0${count(run.repeats)}\u00a0passes · Up\u00a0to\u00a0${count(run.concurrency)}\u00a0active`,
  );
  const header = add(panel, "div", "", "srv-grid srv-header");
  for (const label of ["Configuration", "", "Value", "vs. baseline", "Exact outputs", "Decision"])
    add(header, "span", label);

  function breakdown(trial, row) {
    const { quality: q, settings, rounds } = trial;
    const body = add(row, "div", "", "srv-breakdown");
    const info = add(body, "div");
    if (trial.status !== "failed") {
      const passes = add(body, "div", "", "srv-passes");
      body.prepend(passes);
      passes.innerHTML = table(
        ["Metric", ...rounds.map((_, i) => "Pass " + count(i + 1))],
        [
          ["Requests/s", ...rounds.map((m) => fmt(m.requests_per_second, 2))],
          ["Tokens/s", ...rounds.map((m) => fmt(m.tokens_per_second))],
          ["First token p50", ...rounds.map((m) => time(m.ttft_p50_ms))],
          ["First token p95", ...rounds.map((m) => time(m.ttft_p95_ms))],
          ["Response p50", ...rounds.map((m) => time(m.p50_ms))],
          ["Response p95", ...rounds.map((m) => time(m.p95_ms))],
          ["At token limit", ...rounds.map((m) => ratio(m.limit_hits, m.total))],
        ],
      );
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
    if (trial.version) setting(engines[trial.engine], trial.version);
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
    if (!issues.length && trial.quality.matches < trial.quality.total)
      issues.push("Output changed");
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
      labels[status],
      "srv-status " + (chosen ? "positive" : status === "failed" ? "caution" : ""),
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
  bindRows(controls, (index) => {
    const [, key, label, format] = metrics[index];
    const base = baseline.metrics[key];
    const maximum = Math.max(...bars.map((r) => r?.trial.metrics[key] ?? 0));
    heading.textContent = label;
    for (const entry of bars) {
      if (!entry) continue;
      const { bar, value, change, trial } = entry;
      const actual = trial.metrics[key];
      value.textContent = format(actual);
      bar.style.width = maximum ? `${(actual / maximum) * 100}%` : "0";
      const percent = base ? (actual / base - 1) * 100 : null;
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
  const gain = Number(((run.min_speedup - 1) * 100).toFixed(6));
  add(
    panel,
    "p",
    `A candidate needs at least ${gain}% more requests per second in every pass, identical output tokens and a p95 response time of ${time(baseline.metrics.p95_ms).replace(" ", "\u00a0")} or less.`,
    "note",
  );
}
