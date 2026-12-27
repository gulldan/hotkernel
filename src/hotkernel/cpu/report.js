const stageNames = {
  read_ms: "Read input",
  open_ms: "Open files",
  parse_ms: "Parse input",
  generate_ms: "Generate input",
  compute_ms: "Compute",
  infer_ms: "Inference",
  write_ms: "Write output",
  release_ms: "Free memory",
  decode_ms: "Decode",
  model_ms: "Run model",
  utf8_ms: "Convert text",
  transfer_ms: "Transfer data",
};
const modeName = {
  asm: "Assembly",
  avx2: "AVX2",
  "reuse-avx2": "AVX2 with reuse",
  unrolled: "Unrolled AVX2",
  portable: "Portable C",
  reuse: "Block reuse",
};
const english = (v) => (typeof v === "string" && !/[а-яё]/i.test(v) ? v : "");
const variant = (plan, params = {}) =>
  Object.entries(params)
    .map(([k, v]) => english(plan.labels?.[v]) || (k === "mode" && modeName[v]) || k + "=" + v)
    .join(" · ");
function searchTitle(r) {
  const title = r.analysis?.tab || r.plan.name;
  if (/^PCM16/.test(title))
    return r.plan.parameters?.mode?.includes("asm") ? "Assembly vs AVX2" : "Frame energy";
  return title;
}
const searchSteps = {
  control: "Checking baseline stability",
  screen: "Screening alternatives",
  repeat: "Repeating the best trials",
  confirm: "Checking held-out data",
  audit: "Comparing full output",
  diagnose: "Profiling stages",
};
function searchLead(r, base, test) {
  if (r.status === "running") {
    return (
      lead(
        searchSteps[r.phase] || "Search in progress",
        `${r.trials.length} of ${count(r.plan.budget)} variants tested. Reload for updates.`,
      ) + `<progress value="${r.trials.length}" max="${Number(r.plan.budget)}"></progress>`
    );
  }
  if (r.status !== "confirmed" || !(r.speedup > 0)) {
    const last = r.audit || r.checks.at(-1) || {};
    const reason =
      r.error ||
      last.reason ||
      last.error ||
      (r.status === "unconfirmed" ? "Not all speed checks passed." : "Comparison incomplete.");
    return lead(r.status === "error" ? "Search stopped" : `Keep ${esc(base)}`, esc(reason));
  }
  const result = `${esc(test)} cut time by <span class="positive">${pct(100 - 100 / r.speedup)}</span>`;
  const n = r.checks.filter((c) => c.verdict === "faster").length;
  return lead(
    result,
    `${scale(r.speedup)} vs ${esc(base)} · ${n}/${r.checks.length} checks passed`,
  );
}

function confidence(r) {
  const rows = r.checks.filter(
    (c) =>
      Array.isArray(c.speedup_ci95) &&
      c.speedup_ci95.length === 2 &&
      [...c.speedup_ci95, c.speedup].every((v) => Number.isFinite(v) && v > 0),
  );
  if (!rows.length) return "";
  const low = Math.min(1, ...rows.map((c) => c.speedup_ci95[0]));
  const high = Math.max(1.01, ...rows.map((c) => c.speedup_ci95[1]));
  const position = (v) => 5 + (90 * (v - low)) / (high - low);
  return `<div><div class="chart-title"><h2>Speedup by series</h2><span>95% confidence interval</span></div>
    ${rows
      .map((c, i) => {
        const [l, h] = c.speedup_ci95;
        return `<div class="interval" title="${scale(l)} to ${scale(h)}"><span>Series ${i + 1}</span>
        <div><i style="left:${position(1.01)}%"></i>
        <b class="${l > 1.01 ? "positive" : "caution"}" style="left:${position(l)}%;width:${position(h) - position(l)}%"></b>
        <em style="left:${position(c.speedup)}%"></em></div>
        <strong>${scale(c.speedup)}</strong></div>`;
      })
      .join("")}
    <p class="note">Each lower bound must exceed 1.01×.</p></div>`;
}

function stages(r, side) {
  const items =
    side === "operations"
      ? (r.analysis?.operations || []).map((op) => ({ key: op.name, ms: op.ms }))
      : Object.entries(r.diagnostics?.[side]?.stages || {})
          .filter(([key]) => key.endsWith("_ms"))
          .map(([key, ms]) => ({ key, ms }));
  return items.filter((row) => Number.isFinite(row.ms) && row.ms > 0).sort((a, b) => b.ms - a.ms);
}

function stageView(r) {
  const available = ["baseline", "candidate", "operations"].filter(
    (side) => stages(r, side).length,
  );
  if (!available.length) return "";
  const title = { baseline: "Baseline", candidate: "Candidate", operations: "Operations" };
  return `<section><div class="section-head"><h2 id="stage-lead">Stage timing</h2>
    <div class="switch">${available.map((s) => `<button data-side="${s}">${title[s]}</button>`).join("")}</div></div>
    <p id="scope"></p><div class="split"><div><div id="flow" aria-hidden="true"></div>
    <div id="legend"></div></div>
    <aside><h3 id="title"></h3><p id="shift"></p><p id="hint"></p>
    <div class="forecast"><label for="factor">Simulated speedup <b id="multiple"></b></label>
    <input type="range" min="1" max="5" step="0.1" value="2" id="factor">
    <output id="saved" for="factor"></output></div></aside></div></section>`;
}

function renderGraph(r) {
  const controls = [...document.querySelectorAll("[data-side]")];
  if (!controls.length) return;
  const extra = r.analysis || {},
    slider = byId("factor");
  const name = (key) =>
    english(extra.labels?.[key]) ||
    english(r.plan.stage_labels?.[key]) ||
    (key === "compute_ms" && /^PCM16/.test(r.plan.name) && "Frame energy") ||
    stageNames[key] ||
    key.replace(/_ms$/, "");
  let selected;
  function draw(side) {
    const items = stages(r, side);
    const ops = side === "operations";
    if (items.length > 8)
      items.push({ key: "Other", ms: items.splice(7).reduce((a, b) => a + b.ms, 0) });
    const total = items.reduce((s, v) => s + v.ms, 0);
    const share = (row) => (100 * row.ms) / total;
    const scope = ops ? "operation" : "stage";
    for (const b of controls) b.setAttribute("aria-pressed", b.dataset.side === side);
    byId("stage-lead").innerHTML = `${esc(name(items[0].key))} · <em>${pct(share(items[0]))}</em>`;
    byId("scope").textContent =
      (english(ops ? extra.profile_label : extra.stage_label) || "Separate run") +
      " · " +
      time(total) +
      " across " +
      scope +
      "s";
    const colors = [
      "var(--blue)",
      "var(--green)",
      "var(--red)",
      "#81c6fb",
      "#e59dab",
      "#95cd74",
      "#e3cd77",
      "#848b9e",
    ];
    byId("flow").innerHTML = items
      .map(
        (row, i) =>
          `<div style="width:${share(row)}%;background:${colors[i]}">${share(row) >= 22 ? pct(share(row)) : ""}</div>`,
      )
      .join("");
    byId("legend").innerHTML = items
      .map(
        (row, i) => `<button>
      <i style="background:${colors[i]}"></i>${esc(name(row.key))}<span>${time(row.ms)}</span><b>${pct(share(row))}</b>
      </button>`,
      )
      .join("");
    const buttons = [...byId("legend").children];
    function select(i) {
      const row = items[i];
      selected = row.key;
      markSelection(buttons, i);
      byId("title").textContent = name(selected);
      const a = r.diagnostics?.baseline?.stages?.[selected],
        b = r.diagnostics?.candidate?.stages?.[selected];
      byId("shift").innerHTML =
        !ops && [a, b].every(Number.isFinite)
          ? `<span>Baseline ${time(a)}</span><span>Candidate ${time(b)}</span>`
          : "";
      byId("hint").textContent =
        english(extra.tips?.[selected]) || english(r.plan.tips?.[selected]);
      byId("hint").hidden = !byId("hint").textContent;
      slider.oninput = () => {
        const factor = Number(slider.value),
          saved = row.ms * (1 - 1 / factor);
        byId("multiple").textContent = fmt(factor) + "×";
        byId("saved").innerHTML =
          `${time(saved)} saved (${pct((100 * saved) / total)} of ${scope} time)`;
      };
      slider.oninput();
    }
    const segments = byId("flow").children;
    for (const [i, button] of buttons.entries()) {
      button.onclick = segments[i].onclick = () => select(i);
    }
    select(
      Math.max(
        0,
        items.findIndex((r) => r.key === selected),
      ),
    );
  }
  for (const b of controls) b.onclick = () => draw(b.dataset.side);
  const preferred = r.status === "confirmed" ? "candidate" : "baseline";
  draw((controls.find((b) => b.dataset.side === preferred) || controls[0]).dataset.side);
}

function confirmation(rows) {
  return table(
    ["Series", "Baseline", "Candidate", "Speedup", "95% interval", "Decision"],
    rows.map((c, i) => [
      i + 1,
      time(c.baseline?.median_ms),
      time(c.candidate?.median_ms),
      scale(c.speedup),
      Array.isArray(c.speedup_ci95) ? c.speedup_ci95.map(scale).join(" – ") : "—",
      verdict(c),
    ]),
  );
}

function audit(r) {
  const a = r.audit,
    extra = r.analysis || {};
  if (!a && !extra.advice && !extra.groups) return "";
  const groups = extra.groups;
  const data =
    a?.verdict === "matched"
      ? `<h3>Full output matched · ${esc(r.plan.audit_label || r.plan.audit)}</h3>
    ${facts([
      ["Baseline", time(a.baseline.median_ms)],
      ["Candidate", time(a.candidate.median_ms)],
      ["Observed ratio", scale(a.speedup)],
      ["Time change", delta(a.speedup)],
      ...(extra.metrics || []).map((m) => [m.label, esc(m.value)]),
    ])}
    <p class="note">Estimate from two pairs in reverse order. ${esc(extra.note)}</p>`
      : a
        ? `<p class="caution">${esc(a.reason || a.error || "Output check failed.")}</p>`
        : "";
  return detail(
    a?.verdict === "matched" ? "Output audit · Matched" : "Output audit",
    data +
      (groups?.rows?.length
        ? `<h3>${esc(groups.title)}</h3><p>${esc(groups.note)}</p>
      ${table(
        ["Group", "Count", "Baseline", "Candidate", "Change"],
        groups.rows.map((g) => [
          esc(g.label),
          count(g.count),
          time(g.before_ms),
          time(g.after_ms),
          delta(g.before_ms / g.after_ms),
        ]),
      )}`
        : "") +
      (extra.advice ? `<p>${esc(extra.advice)}</p>` : ""),
  );
}

function locations(r) {
  const notes = [],
    other = [];
  const body = ["baseline", "candidate"]
    .map((side) => {
      const diag = r.diagnostics?.[side],
        perf = diag?.perf;
      for (const section of [perf, diag?.stages])
        if (section?.error) notes.push(side + " · " + section.error);
      if (!perf?.hotspots?.length) return "";
      if (perf.hotspots[0].samples === 1 || perf.samples === 1)
        notes.push(`One sample at the top ${side} location. Confirm with a longer run.`);
      const title = side === "candidate" ? "Candidate" : "Baseline";
      const [first, ...rest] = perf.hotspots;
      for (const row of rest) {
        other.push([
          title,
          `<code>${esc(row.symbol)}</code>`,
          count(row.samples),
          pct(row.cycles_pct),
        ]);
      }
      return `<div><h3>${title} · ${count(perf.samples)} samples</h3>
      <div class="location"><code>${esc(first.symbol)}</code><b>${pct(first.cycles_pct)}</b>
        <div class="track"><i style="width:${Math.min(100, Number(first.cycles_pct))}%"></i></div></div></div>`;
    })
    .join("");
  if (
    !stages(r, "baseline").length &&
    !stages(r, "candidate").length &&
    ["confirmed", "unconfirmed"].includes(r.status)
  )
    notes.push(
      "No stage times recorded. Enable stages in the plan and emit non-overlapping durations with HK_STAGES=1.",
    );
  if (!body && !notes.length) return "";
  return (
    `<section>${
      body
        ? `<h2>Top CPU locations</h2>
    <p>Sampled user-space cycles only</p><div class="twins">${body}</div>`
        : ""
    }
    ${notes.map((s) => `<p class="note">${esc(s)}</p>`).join("")}</section>` +
    (other.length
      ? detail("Other CPU locations", table(["Run", "Location", "Samples", "Cycles"], other))
      : "")
  );
}

function searchDetails(r) {
  const p = r.plan,
    extra = r.analysis?.confirmation;
  const trials = [...r.trials].sort((a, b) => (b.screen?.speedup || 0) - (a.screen?.speedup || 0));
  const rows = trials.map((t) => [
    esc(variant(p, t.params)) +
      (r.selected && JSON.stringify(r.selected) === JSON.stringify(t.params) ? " · Finalist" : ""),
    delta(t.screen?.speedup),
    scale(t.screen?.speedup),
    scale(t.repeat?.speedup),
    verdict(t.repeat || t.screen),
  ]);
  const method = `<p>Timing covers startup, computation and output. Run order alternates.
    The median of series speedups can differ from the ratio of median times.</p>
    <p>Output size and SHA-256 must match the baseline on every run.
    All three lower bounds must exceed 1.01×.${p.audit ? " The two-pair audit ratio must also exceed 1.01×." : ""}</p>
    ${r.control ? `<p>Baseline against itself · ${scale(r.control.speedup)} · ${verdict(r.control)}</p>` : ""}
    <pre>${esc(
      JSON.stringify(
        {
          started: r.started,
          elapsed_s: r.elapsed_s,
          command: p.command,
          parameters: p.parameters,
          inputs: [p.screen, p.holdout, p.audit].filter(Boolean),
          selected: r.selected,
          commands: r.checks[0]?.cmds,
          output: r.checks[0]?.output,
          audit: r.audit?.output,
        },
        null,
        2,
      ),
    )}</pre>`;
  return (
    (r.checks.length
      ? detail(
          "Series results",
          `<p>Held-out input · ${esc(p.holdout_label || p.holdout)} · ${count(p.pairs)} pairs per series</p>` +
            confirmation(r.checks) +
            (extra?.checks?.length
              ? `<h3>${esc(extra.title)}</h3><p>${esc(extra.comment)}</p>${confirmation(extra.checks)}`
              : ""),
        )
      : "") +
    audit(r) +
    (rows.length
      ? detail(
          `Screening (${rows.length} variants)`,
          `<p>Input · ${esc(p.screen_label || p.screen)}. Only held-out checks can confirm a speedup.</p>` +
            table(["Variant", "Time change", "Screen", "Repeat", "Decision"], rows),
        )
      : "") +
    detail("Method and commands", method)
  );
}
function showSearch(r) {
  const base = variant(r.plan, r.baseline) || "Baseline",
    test = variant(r.plan, r.selected) || "Candidate";
  const mid = (side) => median(r.checks.map((c) => c[side]?.median_ms));
  const a = mid("baseline"),
    b = mid("candidate");
  const comparison =
    a && b && ["confirmed", "unconfirmed"].includes(r.status)
      ? `<section class="twins"><div><div class="chart-title"><h2>Whole command</h2><span>Median elapsed time</span></div>
      ${bars(a, b, Math.max(a, b), [base, test])}</div>${confidence(r)}</section>`
      : "";
  byId("dashboard").innerHTML =
    searchLead(r, base, test) + comparison + stageView(r) + locations(r) + searchDetails(r);
  renderGraph(r);
}
