function validComparison(pair) {
  return (
    ["faster", "slower", "inconclusive"].includes(pair?.verdict) &&
    [pair.speedup, pair.baseline?.mean_ms, pair.candidate?.mean_ms].every(
      (v) => Number.isFinite(v) && v > 0,
    ) &&
    !pair.contract_mismatch?.length &&
    !pair.stream_escape?.length &&
    [pair.baseline_all_ok, pair.candidate_all_ok].every((v) => v === true || v === undefined)
  );
}

function pairedTrial(r, view, key) {
  const trial = view.trials?.[key];
  if (!trial?.pairs || !r.latency.samples_ms?.length) return null;
  const pair = r[key].comparison;
  if (!validComparison(pair)) return null;
  return { ...trial, key, pair, label: key === "candidate" ? "Candidate" : "torch.compile" };
}

function trialLead(trial) {
  const { pair, label, pairs, faster_pairs: wins } = trial;
  const ratio = pair.candidate.mean_ms / pair.baseline.mean_ms;
  const change = fmt(Math.abs(1 - ratio) * 100, 1) + "%";
  const outcome =
    pair.verdict === "inconclusive"
      ? "No clear change in mean latency"
      : pair.verdict === "faster"
        ? `Mean latency fell by <em>${change}</em>`
        : `Mean latency rose by <em class="spike">${change}</em>`;
  return lead(
    outcome,
    `Output check passed · ${label} faster in <b>${count(wins)} of ${count(pairs)} pairs</b>`,
  );
}

function repeatResults(r, trial, peers) {
  if (!trial || !r.device.uuid || !Array.isArray(r.cmd)) return "";
  const args = (run) => JSON.stringify(run.cmd?.slice(run.cmd.indexOf("analyze")));
  const series = peers.filter(
    (p) =>
      p.device.uuid === r.device.uuid &&
      p.torch === r.torch &&
      p.cuda === r.cuda &&
      Array.isArray(p.cmd) &&
      p.cmd.includes("analyze") &&
      args(p) === args(r),
  );
  if (series.length < 2) return "";
  const reviewed = series.map((p) => pairedTrial(p, modelViews[runs.indexOf(p)], trial.key));
  if (reviewed.some((t) => !t)) return "";
  const n = reviewed.length;
  const same = reviewed.every((t) => t.verdict === reviewed[0].verdict);
  const scope = n === 2 ? "both runs" : `all ${count(n)} runs`;
  const phrase = same
    ? {
        faster: `Lower mean latency in ${scope}`,
        slower: `Higher mean latency in ${scope}`,
        inconclusive:
          n === 2 ? "Neither run showed a clear change" : `No clear change across ${count(n)} runs`,
      }[reviewed[0].verdict]
    : `Results varied across ${count(n)} runs`;
  const rows = reviewed.map(({ pair }, i) => [
    `Run ${peers.indexOf(series[i]) + 1}${same ? "" : " · " + verdicts[pair.verdict]}`,
    pair.baseline.mean_ms,
    pair.candidate.mean_ms,
    time,
  ]);
  return detail(
    phrase,
    changeTable("Mean", "Baseline", trial.label, rows) +
      "<p>Same script path, arguments, GPU and runtime. Each run has its own baseline. Inputs and source revisions may differ.</p>",
  );
}

function modelTrial(trial, label, review, repeats = "") {
  if (!trial) return "";
  const pair = trial.comparison;
  const valid =
    !trial.error &&
    (trial.correct === undefined || trial.correct === true) &&
    validComparison(pair);
  if (!valid)
    return `<section><h2>${label}</h2><p class="caution">${esc(trial.error || "The comparison failed its validity checks.")}</p></section>`;
  if (!review?.pairs)
    return `<section class="trial"><div><h2>${label} · ${verdict(pair)}</h2><p>Mean latency per call</p></div>
      ${bars(pair.baseline?.mean_ms, pair.candidate?.mean_ms)}</section>`;
  const rows = [["Mean latency", pair.baseline.mean_ms, pair.candidate.mean_ms, time]];
  for (const { direction, before, after } of review.copies) {
    if (before.copies_per_call !== after.copies_per_call)
      rows.push([
        direction === "GPU → CPU" ? "Downloads" : "Uploads",
        before.copies_per_call,
        after.copies_per_call,
        pipelineCount,
      ]);
    rows.push([direction, before.us_per_call, after.us_per_call, pipelineTime]);
  }
  const events = review.cuda_events_per_call;
  if (!review.copies.length && events)
    rows.push(["CUDA events", events.before, events.after, pipelineCount]);
  const next =
    review.remaining.length && review.verdict === "faster"
      ? pipelineIdeas(review.remaining, "Next experiments")
      : `<p class="follow-up"><strong>Next test</strong> ${esc(review.next_check)}</p>`;
  const uneven = review.copies.some(({ before, after }) =>
    [before, after].some((row) => !Number.isInteger(row.copies_per_call)),
  );
  const note = uneven
    ? '<p class="stage-note">Copy counts are averages across profiled calls. Check the timeline for variation or missing events.</p>'
    : "";
  return `<section class="trial-result">${changeTable("Per call", "Baseline", label, rows)}
    ${note}${next}${repeats}${pairInterval(review)}</section>`;
}

function pairInterval(review) {
  const interval = review.median_saved_ci95_ms;
  if (!interval) return "";
  const duration = (ms) => (ms < 0 ? "−" + time(-ms) : time(ms));
  const [lo, hi] = interval;
  return detail(
    "Paired differences",
    `<p>Median time saved per pair <b>${duration(review.median_saved_ms)}</b> · 95% interval <b>${duration(lo)} to ${duration(hi)}</b></p>
    <p>Each difference is the baseline time minus the variant time. Negative values mean the variant took longer.
    The interval assumes independent pairs. The headline compares mean call times.</p>`,
  );
}

function pairedChart(root, trial, saved, selected, choose) {
  const { pair, pairs, label } = trial;
  const a = pair.baseline.samples_ms,
    b = pair.candidate.samples_ms;
  const w = root.clientWidth,
    h = root.clientHeight;
  if (!w || !h) return;
  const low = 16,
    end = h - 27,
    left = 54,
    right = w - 16;
  const diff = a.map((v, i) => v - b[i]);
  const pitch = (right - left) / (pairs - (saved ? 0 : 1));
  const x = (i) => left + (i + (saved ? 0.5 : 0)) * pitch;
  const upper = (values) => values.reduce((v, t) => Math.max(v, t), 0);
  const max = saved ? upper(diff) : Math.max(upper(a), upper(b));
  const min = saved ? diff.reduce((v, t) => Math.min(v, t), 0) : 0;
  const range = max - min || 0.001;
  const unit = range < 1 ? 1000 : 1;
  const step = 10 ** Math.floor(Math.log10((range * unit) / 4));
  const spacing = [1, 2, 2.5, 5, 10].find((v) => 4 * v * step >= range * unit) * step;
  const first = Math.floor((min * unit) / spacing);
  const last = Math.ceil((max * unit) / spacing) || (min < 0 ? 0 : 1);
  const y = (v) => end - (((v * unit) / spacing - first) / (last - first)) * (end - low);
  const grid = Array.from({ length: last - first + 1 }, (_, i) => {
    const index = first + i;
    const py = y((index * spacing) / unit);
    const rule = index === 0 && saved ? 'stroke="var(--muted)"' : 'class="grid"';
    const label = Number((index * spacing).toPrecision(4));
    return `<path ${rule} d="M${left} ${py}H${right}"/><text x="${left - 8}" y="${py + 4}" text-anchor="end">${label}${index === last ? (unit === 1 ? " ms" : " µs") : ""}</text>`;
  }).join("");
  const skip = Math.ceil((40 * (pairs - 1)) / (right - left));
  const axis = a
    .map((_, i) =>
      i === 0 || i === pairs - 1 || ((i + 1) % skip === 0 && x(i) - left > 30 && right - x(i) > 33)
        ? `<text x="${x(i)}" y="${h - 6}" text-anchor="middle">${i + 1}</text>`
        : "",
    )
    .join("");
  const path = (times, color) =>
    `<polyline fill="none" stroke="${color}" stroke-width="1.8" stroke-linejoin="round" points="${times.map((v, i) => x(i) + "," + y(v)).join(" ")}"/>`;
  const color = (v) => (v < 0 ? "var(--red)" : "var(--blue)");
  const bar = Math.max(0.75, Math.min(24, pitch * 0.82));
  const plot = saved
    ? diff
        .map(
          (v, i) =>
            `<rect x="${x(i) - bar / 2}" y="${Math.min(y(0), y(v))}" width="${bar}" height="${Math.abs(y(0) - y(v))}" fill="${color(v)}"/>`,
        )
        .join("")
    : path(a, "var(--muted)") + path(b, "var(--blue)");
  root.innerHTML = `<svg width="100%" height="100%" aria-hidden="true">${grid}${axis}
    <text x="0" y="${h - 6}">Pair</text>
    ${plot}<g class="marker"></g></svg>
    <div id="sample-time"></div>`;
  const tip = byId("sample-time");
  root.setAttribute("aria-valuemax", pairs);
  root.setAttribute("aria-label", saved ? "Time saved by pair" : "Latency by pair");
  function inspect(value) {
    selected = Math.min(pairs - 1, Math.max(0, value));
    choose(selected);
    const px = x(selected);
    const values = [time(a[selected]), time(b[selected])];
    const point = (sample, color) =>
      `<circle cx="${px}" cy="${y(sample[selected])}" r="4" fill="${color}" stroke="var(--panel)" stroke-width="1.5"/>`;
    const delta = diff[selected];
    const change =
      delta === 0 ? "Equal latency" : time(Math.abs(delta)) + (delta > 0 ? " faster" : " slower");
    const dots = saved
      ? point(diff, color(delta))
      : point(a, "var(--muted)") + point(b, "var(--blue)");
    root.querySelector(".marker").innerHTML =
      `<path d="M${px} ${low}V${end}" stroke="currentColor" opacity=".6"/>${dots}`;
    tip.innerHTML = `Pair ${selected + 1} · ${change}<b>Baseline ${values[0]}</b><b>${label} ${values[1]}</b>`;
    tip.style.left =
      Math.max(0, px + tip.offsetWidth + 12 > w ? px - tip.offsetWidth - 12 : px + 12) + "px";
    tip.style.top = Math.max(0, (h - tip.offsetHeight) / 2) + "px";
    root.setAttribute("aria-valuenow", selected + 1);
    root.setAttribute(
      "aria-valuetext",
      `Pair ${selected + 1}. Baseline ${values[0]}, ${label} ${values[1]}. ${change}.`,
    );
  }
  root.onpointermove = root.onpointerdown = (e) =>
    inspect(
      Math.round(
        (e.clientX - root.getBoundingClientRect().left - left) / pitch - (saved ? 0.5 : 0),
      ),
    );
  root.onkeydown = (e) => {
    const target = { ArrowLeft: selected - 1, ArrowRight: selected + 1, Home: 0, End: pairs - 1 }[
      e.key
    ];
    if (target != null) {
      e.preventDefault();
      inspect(target);
    }
  };
  inspect(selected);
}
