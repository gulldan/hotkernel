function showRetrieval(run) {
  const dashboard = byId("dashboard");
  const engines = ["vllm", "sglang"].filter((key) => key in run.versions);
  const labels = { vllm: "vLLM", sglang: "SGLang", reader: "Extractive reader" };
  const label = (key) => {
    const [engine, variant] = key.split("_");
    if (variant === "tuned") return labels[engine] + " · Tuned";
    if (variant === "guided") return labels[engine] + " · With hint";
    return labels[engine];
  };
  const rate = (n) => fmt(n, 1) + " req/s";
  const ms = (n) => fmt(n, 1) + " ms";
  const answer = (r) => count(r.exact) + "/" + count(r.questions);
  const rows = run.check;
  const selected = run.selected;
  const reference = rows[engines[0]];
  const location = (s) => {
    const parts = s.split("/");
    const hub = parts.find((part) => part.startsWith("models--"));
    return esc(hub?.split("--").at(-1) || parts.at(-1));
  };
  const titles = [...engines, ...engines.map((key) => key + "_tuned")];
  if (run.reader) titles.push(...engines.map((key) => key + "_guided"), "reader");
  const focus = selected || run.finalist || (run.reader ? "reader" : engines[0] + "_tuned");
  const header = selected
    ? esc(label(selected)) +
      '<span class="qa-separator"> · </span><span class="qa-answer"><em>' +
      answer(rows[selected]) +
      "</em> exact answers</span>"
    : "Keep the baseline";
  const varied = engines.filter((key) => !run.tune[key].stable || !rows[key].stable);
  const intro = varied.length
    ? `Baseline answers varied between passes on ${varied.map(label).join(" and ")}. Scores reflect the first pass.`
    : selected
      ? selected === "reader"
        ? `${location(run.reader)} copies the answer directly from the text. Median latency was ${ms(rows.reader.p50_ms)}.`
        : "This setting passed the quality, throughput and latency checks against every baseline."
      : run.finalist
        ? "The selected policy failed confirmation. Inspect its latency and answer changes."
        : "No candidate passed all checks during tuning.";
  const caption =
    location(run.model) +
    " · " +
    engines.map((e) => labels[e] + " " + esc(run.versions[e])).join("  ·  ");
  const mode =
    run.replay === "fixed"
      ? "Fixed groups"
      : run.replay === "continuous"
        ? "Continuous arrivals"
        : "Batch-invariant replay";
  const maxRate = Math.max(...titles.map((name) => rows[name].requests_per_second));
  const bar = (value, width) =>
    `<span class="qa-value"><i aria-hidden="true" style="--portion:${100 * width}%"></i>${value}</span>`;
  const resultRow = (name) => {
    const r = rows[name];
    const group =
      name === titles[engines.length] ||
      (name.endsWith("_guided") && name.startsWith(engines[0])) ||
      name === "reader";
    return `<button aria-label="${esc(label(name))}, ${answer(r)} exact, F1 ${fmt(r.f1 * 100)}%, median ${ms(r.p50_ms)}, P95 ${ms(r.p95_ms)}, ${rate(r.requests_per_second)}" class="qa-row${group ? " qa-start" : ""}${name === selected ? " qa-winner" : ""}" aria-controls="qa-reading">
      <strong>${esc(label(name))}</strong>
      ${bar(answer(r), r.exact / r.questions)}
      <span><small>F1 </small>${fmt(100 * r.f1)}%</span>
      <span><small>Median </small>${ms(r.p50_ms)}</span>
      <span><small>P95 </small>${ms(r.p95_ms)}</span>
      ${bar(rate(r.requests_per_second), r.requests_per_second / maxRate)}
    </button>`;
  };
  const selectors = Object.keys(run.trials)
    .map((k) => `<option value="${esc(k)}">${esc(labels[k])}</option>`)
    .join("");
  dashboard.innerHTML = `<div class="qa">
    ${lead(header, intro)}
    <section>
      <div class="section-head"><h2>Held-out questions</h2><span class="qa-meta">${caption}</span></div>
      <div class="qa-row qa-head" aria-hidden="true"><span>Answer method</span><span>Exact</span><span>Token F1</span><span>Median</span><span>P95</span><span>Throughput</span></div>
      <div class="qa-rows" style="--qa-rate-width:${rate(maxRate).length}ch">${titles.map(resultRow).join("")}</div>
      <div id="qa-reading" aria-live="polite"></div>
      <p class="qa-note">${mode} · LLM estimates combine preparation and generation. ${run.reader ? "Reader timing includes retrieval and extraction." : ""}</p>
    </section>
    <section>
      <div class="section-head"><h2>Context search</h2><select aria-label="Tuning results for">${selectors}</select></div>
      <p class="qa-note" id="qa-budget"></p>
      <div id="qa-grid" aria-live="polite"></div>
    </section>
    <details><summary>Measurement details</summary>
      <p>${location(run.model)} · BF16 · Greedy decoding · ${count(run.output_tokens)} output tokens reserved. Each baseline takes up to three BM25 passages. Tuned runs change the token limit and passage count.</p>
      ${run.reader ? `<p>${location(run.reader)} · FP16 · The reader scores answer spans across retrieved passages. With a hint, the LLM sees the proposed phrase and its sentence.</p>` : ""}
      ${run.reader_margin != null ? `<p>The reader stops after one passage if the best answer beats the no-answer score by at least ${fmt(run.reader_margin)}. Otherwise, it checks the remaining passages.</p>` : ""}
      ${run.replay === "fixed" ? "<p>All requests in a group finish before the next group starts. Compare rates within this run.</p>" : ""}
      <p>${count(run.repeats)} passes at concurrency ${count(run.concurrency)}. Each question counts once. Exact match ignores case, English articles, punctuation and repeated spaces. Token F1 measures word overlap.</p>
      <p>The median and P95 include per-request preparation. Throughput divides requests by total engine and preparation time, assuming no overlap. Network and model startup are excluded.</p>
      <p>Building the held-out indexes took ${ms(run.index_ms.check)} across ${count(reference.questions)} collections. All comparisons use warm indexes.</p>
    </details>
  </div>`;
  const buttons = dashboard.querySelectorAll(".qa-rows button");
  function inspect(i) {
    const name = titles[i];
    const r = rows[name];
    const base = name === "reader" ? engines[0] : name.split("_")[0];
    markSelection(buttons, i);
    const picked = r.policy;
    const comparison = run.comparisons[name]?.[base];
    let note = "Original three-passage policy.";
    if (comparison) {
      note = `${count(comparison.gained)} gained, ${count(comparison.lost)} lost against ${labels[base]}.`;
      const issues = comparison.issues.filter((reason) => reason !== "Responses varied");
      if (issues.length) note += " " + esc(issues.join(". ")) + ".";
    }
    if (!r.stable) note += " This method returned different answers across passes.";
    else if (!rows[base].stable) note += " Only the baseline varied in this pair.";
    const scope =
      name.endsWith("_guided") || name === "reader" ? "tokens per pair" : "tokens including output";
    const details =
      name === "reader"
        ? `<p>Median input ${count(r.tokens_p50)} tokens · ${fmt(r.fragments_p50, Number.isInteger(r.fragments_p50) ? 0 : 1)} ${r.fragments_p50 === 1 ? "passage" : "passages"} per question.</p>`
        : `<p>Median preparation ${ms(r.prepare_ms)} · Engine ${ms(r.gpu_ms)} · First token ${ms(r.ttft_ms)} · Engine alone ${rate(r.engine_rate)}</p>`;
    byId("qa-reading").innerHTML =
      `<p><b>${esc(label(name))}</b> · ${count(picked.context)} ${scope} · Up to ${count(picked.fragments)} ${picked.fragments === 1 ? "passage" : "passages"}</p>
      <p>${count(r.covered)}/${count(r.questions)} inputs contained a reference answer. ${note}</p>${details}`;
  }
  buttons.forEach((button, i) => {
    button.onclick = () => inspect(i);
  });
  inspect(titles.indexOf(focus));
  const select = dashboard.querySelector(".qa select");
  select.value = focus.split("_")[0];
  function draw() {
    const key = select.value;
    const data = run.trials[key];
    const decision = run.tune[key === "reader" ? key : key + "_tuned"];
    byId("qa-budget").textContent =
      count(decision.questions) +
      " separate tuning questions. " +
      (key === "reader"
        ? "Each limit covers one question and one passage."
        : "Each limit includes the prompt and output allowance.");
    const byPolicy = [...data].sort(
      (a, b) => a.policy.context - b.policy.context || a.policy.fragments - b.policy.fragments,
    );
    byId("qa-grid").innerHTML =
      `<div class="qa-caps"><span>Token cap</span><span>Passages</span><span>Exact</span><span>Median</span><span>Rate</span></div>` +
      byPolicy
        .map((r) => {
          const locked =
            r.policy.context === decision.policy.context &&
            r.policy.fragments === decision.policy.fragments;
          return `<div class="qa-caps${locked ? " qa-locked" : ""}">
          <span>${count(r.policy.context)}${locked ? " ✓" : ""}</span><span>${count(r.policy.fragments)}</span>
          ${bar(answer(r), r.exact / r.questions)}<span>${ms(r.p50_ms)}</span><span>${rate(r.requests_per_second)}</span>
        </div>`;
        })
        .join("") +
      '<p class="qa-note">✓  Tested on held-out questions</p>';
  }
  select.onchange = draw;
  draw();
}
