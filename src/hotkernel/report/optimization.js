const optimizationNotes = (entries) => entries.map((line) => `<p>${esc(line)}</p>`).join("");

function precisionLabel(name) {
  if (name === "cuda-graph") return "CUDA Graph";
  if (name === "cuda-graph-fused") return "Fused CUDA Graph";
  return name
    .toUpperCase()
    .replace("FP16X3", "FP16×3")
    .replace(/^ONNX-/, "ONNX\u00a0")
    .replace(/^TRT-/, "TensorRT\u00a0");
}

function optimizationAdvice(architecture) {
  if (!architecture) return "";
  const advice = architecture.advice;
  const text = (value) => (typeof value === "string" ? value.trim() : "");
  const title = text(advice?.title).replace("FP16X3", "FP16×3");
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

function showMovement(run) {
  const profiles = [run.profile?.movement, run.holdout?.profile?.movement];
  if (
    !profiles.every((p) => p?.transfers) ||
    !run.profile.cuda_events ||
    !run.holdout.profile.cuda_events
  )
    return;
  const section = byId("opt-flow");
  section.hidden = false;
  section.innerHTML = `<div class="section-head"><h2>Data movement</h2>
    <div class="switch" role="group" aria-label="Profile metric">
      <button>Count</button><button>GPU time</button><button>CPU time</button>
    </div></div>
    <p class="opt-hotspot" hidden></p>
    <p class="opt-missing caution" hidden></p>
    <div id="opt-flow-overview" aria-live="polite"></div>
    <details><summary>Operations by name</summary><div id="opt-flow-ops"></div></details>
    <p class="note"></p>`;

  const warnings = [...new Set(profiles.map((p) => p.warning).filter(Boolean))];
  if (warnings.length) {
    const message = section.querySelector(".opt-missing");
    message.hidden = false;
    message.textContent = `Incomplete GPU trace. ${warnings.join(" ")}`;
  }
  const hot = run.diagnosis.finalist?.hotspot;
  if (Number.isFinite(hot?.pct) && hot.short_name) {
    const note = section.querySelector(".opt-hotspot");
    const name =
      hot.short_name === "_compensated_gemm" ? "Compensated matrix multiplication" : hot.short_name;
    note.hidden = false;
    note.innerHTML = `${esc(name)} accounts for <b>${pct(hot.pct)}</b> of the finalist’s recorded CUDA time.`;
  }

  const groups = [
    ["copy_kernels", "Copy kernels"],
    ["synchronizations", "Sync API calls"],
    ["materializations", "Copies and casts"],
    ["views", "Tensor views"],
  ];
  bindRows(section.querySelector(".switch"), (index) => {
    const metric = ["calls_per_call", "device_us_per_call", "cpu_us_per_call"][index];
    function comparison(label, key, names) {
      const values = profiles.map((profile) => {
        if (!profile[key]) return null;
        if (profile.warning && ["device", "transfers", "copy_kernels"].includes(key)) return null;
        let sum = 0;
        for (const name of names) {
          if (!Object.hasOwn(profile[key], name)) continue;
          const value = profile[key][name]?.[metric];
          if (!Number.isFinite(value) || value < 0) return null;
          sum += value;
        }
        return sum;
      });
      const max = Math.max(...values);
      const cells = values.map((value, side) => {
        if (value === null || (index && !value)) return "—";
        const width = max ? (100 * value) / max : 0;
        const number = index ? time(value / 1000) : fmt(value, Number.isInteger(value) ? 0 : 2);
        return `<span class="opt-time ${side ? "" : "opt-base"}"><i aria-hidden="true" style="--size:${width}%"></i>${number}</span>`;
      });
      return [esc(label), ...cells];
    }
    const overview = [];
    const operations = [];
    if (index !== 2) {
      if (profiles.every((profile) => profile.device)) {
        overview.push(
          comparison("GPU kernels", "device", ["kernels"]),
          comparison("Memory fills", "device", ["memsets"]),
        );
      }
      overview.push(
        comparison("CPU → GPU", "transfers", ["HtoD"]),
        comparison("GPU → CPU", "transfers", ["DtoH"]),
        comparison("GPU → GPU", "transfers", ["DtoD"]),
      );
      if (profiles.some((profile) => profile.transfers.other))
        overview.push(comparison("Other copies", "transfers", ["other"]));
    }
    for (const [key, label] of groups) {
      if (index === 1 && (key === "views" || key === "synchronizations")) continue;
      if (index === 2 && key === "copy_kernels") continue;
      const names = new Set(profiles.flatMap((p) => Object.keys(p[key] ?? {})));
      if (!names.size) continue;
      overview.push(comparison(label, key, names));
      for (const name of names) operations.push(comparison(name, key, [name]));
    }
    const headers = run.serial_baseline
      ? ["Per group", "Serial", "Batched"]
      : [run.generated_tokens_per_sample ? "Per prompt" : "Per model call", "Baseline", "Finalist"];
    byId("opt-flow-overview").innerHTML = overview.length
      ? table(headers, overview)
      : "<p>No matching events recorded.</p>";
    section.querySelector("details").hidden = !operations.length;
    byId("opt-flow-ops").innerHTML = table(headers, operations);
    section.querySelector(".note").textContent =
      (run.generated_tokens_per_sample
        ? "One development prompt after warmup. "
        : "Warmed development batch. ") +
      "Bars scale by row. " +
      [
        run.generated_tokens_per_sample
          ? "Kernel counts include copy kernels. Graph replay can hide views and casts."
          : "Kernel counts include copy kernels. Views share storage.",
        "Times can overlap. A dash means no GPU time was recorded.",
        "Sync times cover explicit calls only. Graph replay can hide CPU work. A dash means no time was recorded.",
      ][index];
  });
}

function showOptimization(run) {
  const { diagnosis, holdout, trials } = run;
  const confirmed = run.status === "confirmed";
  const queued = run.serial_baseline === true;
  const reference = run.reference_label ?? "FP32";
  const tokens = run.generated_tokens_per_sample;
  const first = tokens === 1;
  const before = queued ? (run.reference_label ? "Serial" : "Serial FP32") : "Baseline";
  const after = queued ? "Batched" : "Candidate";
  const stages = holdout ? [holdout, ...trials] : trials;
  const minAgreement = run.min_agreement ?? 0;
  const hasAgreement = minAgreement > 0 || stages.some((t) => t.quality?.agreement);
  const matchKey = ["ranked_top5", "exact_sequence"].find((key) =>
    stages.some((t) => t.quality?.agreement?.[key] != null),
  );
  const matchLabel =
    { ranked_top5: "Top 5 order", exact_sequence: "Exact match" }[matchKey] ?? "Min match";
  const points = (v) => (v > 0 && v < 0.0001 ? "&lt;0.01" : fmt(v * 100, 2));
  const fraction = (v) => {
    if (v === 1 || v === 0) return count(v * 100) + "%";
    return v >= 0.99995 ? "&gt;99.99%" : points(v) + "%";
  };
  const precision = (trial) =>
    esc(precisionLabel(trial.precision)).replace("CUDA Graph", "CUDA&nbsp;Graph");
  const limits = run.max_loss
    ? `Loss limit <b>${points(run.max_loss)}</b> percentage points per metric`
    : "No metric loss allowed";
  const labels = {
    faster: "Faster",
    inconclusive: "Inconclusive",
    slower: "Slower",
    rejected: "Rejected",
    unsupported: "Unsupported",
    error: "Failed",
  };

  function checkName(name) {
    if (name === "same_top1") return "Top&#8209;1";
    if (name === "ranked_top5") return "Ordered Top&#8209;5";
    if (name === "exact_sequence") return first ? "First token" : "Full sequences";
    return esc(name.replaceAll("_", " "));
  }

  function agreement(quality) {
    const items = Object.entries(quality?.agreement ?? {}).map(([name, value]) => {
      return `<span>${checkName(name)} <b class="${value < minAgreement ? "caution" : ""}">${fraction(value)}</b></span>`;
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
            .replace(/^next token accuracy$/, "Next-token accuracy")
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
    return `<div><h3>${result}</h3>${table(["Metric", before, after, "Change"], rows)}
      <p class="small">${count(quality.samples)} ${tokens ? "prompts" : "samples"} · Changes in percentage points (pp)</p>
      ${agreement(quality)}</div>`;
  }

  function timingView(timing) {
    if (!timing) return '<p class="small">No paired timings available.</p>';
    const { baseline, candidate, speedup_ci95: ci } = timing;
    const order =
      timing.speedup_ab && timing.speedup_ba
        ? `<p class="small">Baseline first <b>${scale(timing.speedup_ab)}</b> · Candidate first <b>${scale(timing.speedup_ba)}</b></p>`
        : "";
    const rows = statistics.map(([name, metric]) => [
      name,
      time(baseline[metric]),
      time(candidate[metric]),
      scale(baseline[metric] / candidate[metric]),
    ]);
    return `<div><h3>${count(timing.pairs)} paired ${tokens ? "prompts" : "batches"}</h3>
      ${table(["Time", before, after, "Ratio"], rows)}
      <p class="small">95% interval for mean speedup <b>${scale(ci[0])} to ${scale(ci[1])}</b></p>
      ${order}</div>`;
  }

  function row(trial, final) {
    const { status, quality } = trial;
    const accepted = final && confirmed;
    const failed = quality?.passed === false || ["error", "rejected", "slower"].includes(status);
    const color = accepted ? "positive" : failed ? "caution" : "";
    const decision = accepted ? "Confirmed" : labels[status];
    const missed = Object.entries(quality?.agreement ?? {})
      .filter(([, value]) => value < minAgreement)
      .map(([name, value]) => `${checkName(name)} (${fraction(value)})`);
    const reason =
      status === "rejected" && missed.length
        ? `Below ${fraction(minAgreement)} agreement · ${missed.join(", ")}`
        : trial.reason && esc(trial.reason);
    const description = [trial.backend && esc(trial.backend), reason].filter(Boolean).join(" · ");
    const loss = quality
      ? Object.values(quality.metrics).reduce((worst, m) => Math.max(worst, m.loss), 0)
      : null;
    const match = matchKey
      ? quality?.agreement?.[matchKey]
      : Object.values(quality?.agreement ?? {}).reduce(
          (minimum, v) => Math.min(minimum, v),
          Infinity,
        );
    const agreementCell = hasAgreement
      ? `<span class="opt-match ${match < minAgreement ? "caution" : ""}"><span>${matchLabel} </span>${Number.isFinite(match) ? fraction(match) : "—"}</span>`
      : "";
    return `<details class="opt-trial${!trial.timing && !quality ? " opt-empty" : ""}">
      <summary class="opt-grid">
        <span class="opt-name">${precision(trial)}</span>
        <span class="opt-time opt-base"></span>
        <span class="opt-time"></span>
        <span class="opt-ratio"></span>
        <span class="opt-quality">
        <span class="opt-loss ${quality?.passed === false && loss > run.max_loss ? "caution" : ""}">
          <span>Task loss </span>${loss === null ? "—" : loss === 0 ? "None" : points(loss) + " pp"}</span>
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
      <h3>${label}</h3><span>${before}</span><span>${after}</span>
      <span>Ratio</span><span>Task loss</span>${hasAgreement ? `<span>${matchLabel}</span>` : ""}<span>Outcome</span></div>
      ${measurements.map((trial) => row(trial, final)).join("")}</div>`;
  }

  function bar(label, value, max, format) {
    if (!value) return `<span>${label}</span>—`;
    const width = (value / max) * 100;
    return `<span>${label}</span><i aria-hidden="true" style="--size:${width}%"></i>${format(value)}`;
  }

  const root = byId("dashboard");
  const statistics = [
    ["Mean", "mean_ms"],
    ["P95", "p95_ms"],
  ];
  if (first) statistics.splice(1, 0, ["P50", "p50_ms"]);
  const heading = first
    ? "Time to first token"
    : tokens
      ? "Generation time"
      : queued
        ? "Time per group"
        : "Latency per batch";
  const explanation = diagnosis.evidence.length
    ? detail(`${reference} baseline profile`, optimizationNotes(diagnosis.evidence))
    : "";
  const comparison = stages.length
    ? `<section>
       <div class="section-head"><h2 id="opt-heading">${heading}</h2>
         <div class="switch" id="opt-stat" role="group" aria-label="Comparison metric">
           ${statistics.map(([name]) => `<button>${name}</button>`).join("")}
           ${tokens > 1 ? "<button>Tokens/s</button>" : ""}
         </div>
       </div>
       ${holdout ? group("Held-out check", [holdout], true) : ""}
       ${trials.length ? group("Development", trials, false) : ""}
       <p class="note" id="opt-caption" aria-live="polite"></p>
     </section>`
    : "";
  const gain = queued ? "higher throughput with" : "faster with";
  const title = confirmed
    ? `<em>${fmt(holdout.timing.speedup, 2)}×</em> ${gain} ${precision(holdout)}`
    : `Keep the ${esc(reference)} baseline`;
  const tokenRate = (side) => side.tokens_per_second ?? (1000 * tokens) / side.mean_ms;
  function rates() {
    if (!holdout?.timing || !holdout.quality) return "";
    const { baseline, candidate, pairs } = holdout.timing;
    const pair = (format) => `<b>${format(baseline)} → ${format(candidate)}</b>`;
    if (first) {
      return ["p50", "p95"]
        .map(
          (stat) =>
            `<span>${stat.toUpperCase()} ${pair((side) => time(side[`${stat}_ms`]))}</span>`,
        )
        .join("");
    }
    if (tokens) return `<span>${pair((side) => fmt(tokenRate(side)))}&nbsp;tokens/s</span>`;
    return `<span>${pair((side) => count((1000 * holdout.quality.samples) / (pairs * side.mean_ms)))}&nbsp;samples/s</span>`;
  }
  const exact = holdout?.quality?.agreement?.exact_sequence;
  const showExact = tokens && exact != null && Object.keys(holdout.quality.agreement).length === 1;
  const matches = showExact
    ? `<p class="opt-agreement"><span><b class="${exact < minAgreement ? "caution" : ""}">${fraction(exact)}</b> of ${first ? "first tokens" : "sequences"} matched ${esc(reference)}.</span></p>`
    : agreement(holdout?.quality);
  const baselineNote = queued
    ? `<span>Serial ${esc(reference)} vs one ready batch. Queue wait is excluded.</span>`
    : confirmed && run.reference_label && !showExact
      ? `<span>Baseline · ${esc(reference)}</span>`
      : "";
  const requirement = minAgreement
    ? `<span>Required agreement <b>${fraction(minAgreement)}</b> per check</span>`
    : hasAgreement
      ? "<span>No minimum agreement required</span>"
      : "";
  const thresholds = `<span>${limits}</span>${requirement}`;
  const summary = `${rates()}<span>${esc(diagnosis.scope)}</span>${baselineNote}`;
  root.innerHTML = `<div class="optimization${hasAgreement ? " opt-matches" : ""}">
    ${lead(title, tokens ? summary : summary + thresholds)}
    ${matches}
    ${comparison}
    <section id="opt-flow" hidden></section>
    ${optimizationAdvice(run.architecture)}
    ${tokens ? detail("Quality requirements", `<p class="opt-agreement">${thresholds}</p>`) : ""}
    ${explanation}
    ${diagnosis.finalist ? detail("Finalist profile", optimizationNotes([diagnosis.finalist.headline, ...diagnosis.finalist.evidence])) : ""}
    <div class="opt-limits">${optimizationNotes(diagnosis.limitations)}</div>
  </div>`;
  showMovement(run);
  if (!stages.length) return;
  const rows = root.querySelectorAll(".opt-trial");
  bindRows(byId("opt-stat"), (index) => {
    const metric = statistics[index]?.[1];
    const measure = (side) => side && (metric ? side[metric] : tokenRate(side));
    const max = stages.reduce(
      (n, { timing }) =>
        Math.max(n, measure(timing?.baseline) || 0, measure(timing?.candidate) || 0),
      0,
    );
    rows.forEach((element, i) => {
      const timing = stages[i].timing;
      const baseline = measure(timing?.baseline);
      const candidate = measure(timing?.candidate);
      const [left, right] = element.querySelectorAll(".opt-time");
      left.innerHTML = bar(before, baseline, max, metric ? time : fmt);
      right.innerHTML = bar(after, candidate, max, metric ? time : fmt);
      const ratio = metric ? baseline / candidate : candidate / baseline;
      element.querySelector(".opt-ratio").textContent =
        ratio >= 10 ? fmt(ratio, 2) + "×" : scale(ratio);
    });
    const caption = byId("opt-caption");
    if (tokens) {
      const length = first ? "the first token" : `${count(tokens)}\u00a0output\u00a0tokens`;
      caption.textContent = `Inputs start on the GPU. Each call processes one prompt and generates ${length}.`;
      byId("opt-heading").textContent = metric ? heading : "Output tokens/s";
    } else {
      caption.textContent =
        index === 0
          ? "Each row compares the same batches in alternating order. Open a row to inspect scores and timing."
          : "95% of batches finished within the P95 time. Decisions use mean latency.";
    }
  });
}
