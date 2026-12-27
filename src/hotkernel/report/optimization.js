const optimizationNotes = (entries) => entries.map((line) => `<p>${esc(line)}</p>`).join("");

function optimizationAdvice(architecture) {
  if (!architecture) return "";
  const advice = architecture.advice;
  const text = (value) => (typeof value === "string" ? value.trim() : "");
  const title = text(advice?.title);
  const change = text(advice?.change);

  const list = (values) => (Array.isArray(values) ? values : []);
  const hardware = [text(architecture.family), text(architecture.sm)].filter(Boolean).join(" · ");
  const skipped = list(architecture.skipped)
    .map((item) => {
      const precision = text(item?.precision).toUpperCase();
      const reason = text(item?.reason);
      return precision && reason ? `${precision} · ${reason}` : precision;
    })
    .filter(Boolean);
  if (!title || !change) {
    return skipped.length ? detail("Skipped formats", optimizationNotes(skipped)) : "";
  }
  const fields = [
    ["Evidence", text(advice.evidence)],
    ["Skipped", skipped.join("\n")],
    ["How to verify", text(advice.verify)],
  ];
  const rows = fields
    .filter(([, v]) => v && v !== title && v !== change)
    .map(([key, value]) => `<div><dt>${key}</dt><dd>${esc(value)}</dd></div>`)
    .join("");
  return `<section class="opt-advice">
    <div class="section-head"><h3>${esc(title)}</h3>${hardware ? `<span>${esc(hardware)}</span>` : ""}</div>
    ${change !== title ? `<p>${esc(change)}</p>` : ""}
    ${rows ? detail("Evidence and checks", `<dl>${rows}</dl>`) : ""}
  </section>`;
}

function showOptimization(run) {
  const { diagnosis, holdout, trials } = run;
  const confirmed = run.status === "confirmed";
  const stages = holdout ? [holdout, ...trials] : trials;
  const minAgreement = run.min_agreement ?? 0;
  const hasAgreement = minAgreement > 0 || stages.some((t) => t.quality?.agreement);
  const points = (v) => (v > 0 && v < 0.0001 ? "&lt;0.01" : fmt(v * 100, 2));
  const fraction = (v) => {
    if (v === 1 || v === 0) return count(v * 100) + "%";
    return v >= 0.99995 ? "&gt;99.99%" : points(v) + "%";
  };
  const precision = (trial) => esc(trial.precision.toUpperCase());
  const limits = run.max_loss
    ? `Loss limit <b>${points(run.max_loss)}</b> percentage points per metric`
    : "No score loss allowed";
  const labels = {
    faster: "Faster",
    inconclusive: "Inconclusive",
    slower: "Slower",
    rejected: "Rejected",
    unsupported: "Unsupported",
    error: "Failed",
  };

  function agreement(quality) {
    const items = Object.entries(quality?.agreement ?? {}).map(([name, value]) => {
      const label =
        name === "same_top1"
          ? "Top&#8209;1"
          : name === "ranked_top5"
            ? "Ordered Top&#8209;5"
            : esc(name.replaceAll("_", " "));
      return `<span>${label} <b class="${value < minAgreement ? "caution" : ""}">${fraction(value)}</b></span>`;
    });
    return items.length
      ? `<p class="opt-agreement"><span>Agreement with baseline</span>${items.join("")}</p>`
      : "";
  }

  function qualityView(quality) {
    if (!quality) return '<p class="small">Quality was not measured.</p>';
    const rows = Object.entries(quality.metrics).map(([name, scores]) => {
      const change = scores.loss > 0 ? "−" : scores.loss < 0 ? "+" : "";
      const color = !quality.passed && scores.loss > run.max_loss ? "caution" : "";
      return [
        esc(
          name
            .replaceAll("_", " ")
            .replace(/^top(\d+)$/i, "Top $1")
            .replace(/^hit(\d+)$/i, "Hit@$1")
            .replace(/^mrr(\d+)$/i, "MRR@$1"),
        ),
        fraction(scores.baseline),
        fraction(scores.candidate),
        `<span class="${color}">${change}${points(Math.abs(scores.loss))} pp</span>`,
      ];
    });
    const result = quality.passed
      ? "Quality check passed"
      : '<span class="caution">Quality check failed</span>';
    return `<div><h3>${result}</h3>${table(["Metric", "Baseline", "Candidate", "Change"], rows)}
      <p class="small">${count(quality.samples)} samples · Changes in percentage points (pp)</p>
      ${agreement(quality)}</div>`;
  }

  function timingView(timing) {
    if (!timing) return '<p class="small">No paired timings available.</p>';
    const { baseline, candidate, speedup_ci95: ci } = timing;
    const order =
      timing.speedup_ab && timing.speedup_ba
        ? `<p class="small">Baseline first <b>${scale(timing.speedup_ab)}</b> · Candidate first <b>${scale(timing.speedup_ba)}</b></p>`
        : "";
    const rows = [
      ["Mean", time(baseline.mean_ms), time(candidate.mean_ms), scale(timing.speedup)],
      [
        "P95",
        time(baseline.p95_ms),
        time(candidate.p95_ms),
        scale(baseline.p95_ms / candidate.p95_ms),
      ],
    ];
    return `<div><h3>${count(timing.pairs)} paired batches</h3>
      ${table(["Time", "Baseline", "Candidate", "Ratio"], rows)}
      <p class="small">95% interval for mean speedup <b>${scale(ci[0])} to ${scale(ci[1])}</b></p>
      ${order}</div>`;
  }

  function row(trial, final) {
    const { status, quality } = trial;
    const accepted = final && confirmed;
    const failed = quality?.passed === false || ["error", "rejected", "slower"].includes(status);
    const color = accepted ? "positive" : failed ? "caution" : "";
    const decision = accepted ? "Confirmed" : labels[status];
    const description = [trial.backend, trial.reason].filter(Boolean).map(esc).join(" · ");
    const loss = quality
      ? Object.values(quality.metrics).reduce((worst, m) => Math.max(worst, m.loss), 0)
      : null;
    const match = Object.values(quality?.agreement ?? {}).reduce(
      (minimum, v) => Math.min(minimum, v),
      Infinity,
    );
    const agreementCell = hasAgreement
      ? `<span class="opt-match ${match < minAgreement ? "caution" : ""}"><span>Min match </span>${Number.isFinite(match) ? fraction(match) : "—"}</span>`
      : "";
    return `<details class="opt-trial${!trial.timing && !quality ? " opt-empty" : ""}">
      <summary class="opt-grid">
        <span class="opt-name">${precision(trial)}</span>
        <span class="opt-time opt-base"></span>
        <span class="opt-time"></span>
        <span class="opt-ratio"></span>
        <span class="opt-quality">
        <span class="opt-loss ${quality?.passed === false && loss > run.max_loss ? "caution" : ""}">
          <span>Max loss </span>${loss === null ? "—" : loss === 0 ? "None" : points(loss) + " pp"}</span>
        ${agreementCell}
        </span>
        <span class="opt-status ${color}">${decision}</span>
      </summary>
      <div class="opt-body">
        ${description ? `<p>${description}</p>` : ""}
        ${trial.timing || quality || !description ? `<div class="opt-evidence">${timingView(trial.timing)}${qualityView(quality)}</div>` : ""}
      </div>
    </details>`;
  }

  function group(label, measurements, final) {
    return `<div class="opt-group"><div class="opt-grid opt-head">
      <h3>${label}</h3><span>Baseline</span><span>Candidate</span>
      <span>Ratio</span><span>Max loss</span>${hasAgreement ? "<span>Min match</span>" : ""}<span>Outcome</span></div>
      ${measurements.map((trial) => row(trial, final)).join("")}</div>`;
  }

  function bar(label, ms, max) {
    if (!ms) return `<span>${label}</span>—`;
    const width = (ms / max) * 100;
    return `<span>${label}</span><i aria-hidden="true" style="--size:${width}%"></i>${time(ms)}`;
  }

  const root = byId("dashboard");
  const explanation = diagnosis.evidence.length
    ? detail("FP32 baseline profile", optimizationNotes(diagnosis.evidence))
    : "";
  const comparison = stages.length
    ? `<section>
       <div class="section-head"><h2>Latency per batch</h2>
         <div class="switch" id="opt-stat" role="group" aria-label="Latency statistic">
           <button>Mean</button><button>P95</button>
         </div>
       </div>
       ${holdout ? group("Held-out check", [holdout], true) : ""}
       ${trials.length ? group("Development", trials, false) : ""}
       <p class="note" id="opt-caption" aria-live="polite"></p>
     </section>`
    : "";
  const title = confirmed
    ? `${precision(holdout)} was <em>${fmt(holdout.timing.speedup, 2)}×</em> faster on average`
    : "Keep the FP32 baseline";
  const requirement = minAgreement
    ? `<span>Required agreement <b>${fraction(minAgreement)}</b> per check</span>`
    : hasAgreement
      ? "<span>No minimum agreement required</span>"
      : "";
  root.innerHTML = `<div class="optimization${hasAgreement ? " opt-matches" : ""}">
    ${lead(title, `<span>${esc(diagnosis.scope)}</span><span>${limits}</span>${requirement}`)}
    ${agreement(holdout?.quality)}
    ${comparison}
    ${optimizationAdvice(run.architecture)}
    ${explanation}
    ${diagnosis.finalist ? detail("Finalist profile", optimizationNotes([diagnosis.finalist.headline, ...diagnosis.finalist.evidence])) : ""}
    <div class="opt-limits">${optimizationNotes(diagnosis.limitations)}</div>
  </div>`;
  if (!stages.length) return;
  const rows = root.querySelectorAll(".opt-trial");
  bindRows(byId("opt-stat"), (index) => {
    const metric = index === 0 ? "mean_ms" : "p95_ms";
    const max = stages.reduce(
      (n, { timing }) => Math.max(n, timing?.baseline[metric] || 0, timing?.candidate[metric] || 0),
      0,
    );
    rows.forEach((element, i) => {
      const timing = stages[i].timing;
      const baseline = timing?.baseline[metric];
      const candidate = timing?.candidate[metric];
      const [left, right] = element.querySelectorAll(".opt-time");
      left.innerHTML = bar("Baseline", baseline, max);
      right.innerHTML = bar("Candidate", candidate, max);
      const ratio = index === 0 ? timing?.speedup : baseline / candidate;
      element.querySelector(".opt-ratio").textContent = scale(ratio);
    });
    byId("opt-caption").textContent =
      index === 0
        ? "Each row compares the same batches in alternating order. Open a row to inspect scores and timing."
        : "95% of batches finished within the P95 time. Decisions use mean latency.";
  });
}
