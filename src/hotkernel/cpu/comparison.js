function cpuCommand(argv) {
  if (!Array.isArray(argv)) return "—";
  const skip = /(^|\/)taskset$/.test(argv[0]) && argv[1] === "-c" ? 3 : 0;
  return argv
    .slice(skip)
    .map((v) => (/\s/.test(v) ? JSON.stringify(v) : v))
    .join(" ");
}

const cpuSpots = (r) =>
  Array.isArray(r.hotspots)
    ? r.hotspots.filter(
        (h) => Number.isFinite(h?.cycles_pct) && h.cycles_pct >= 0 && h.cycles_pct <= 100,
      )
    : [];
const cycleShare = (v) => (v > 0 && v < 0.01 ? "&lt;0.01%" : fmt(v, 2) + "%");
const unresolved = (symbol) => !symbol || /^(?:0x|\[unknown\]$|\?\?$)/i.test(symbol);

function cpuSpotInfo(row, r) {
  let step = "";
  if (unresolved(row.symbol)) step = "Rebuild with symbols and profile again.";
  if (row.samples === 1 || r.samples === 1) {
    step = "Only one sample. Profile a longer run to confirm.";
  }
  return (
    `<h3><code>${esc(row.symbol || "Unknown")}</code></h3>` +
    facts([
      ["Binary", esc(row.dso || "Unknown")],
      ["Samples here", count(row.samples)],
    ]) +
    (step ? nextStep(step) : "")
  );
}

function cpuProfileView(r) {
  const rows = cpuSpots(r),
    top = rows[0];
  if (!top)
    return (
      lead("No CPU samples to inspect", esc(r.error || "The profile has no usable locations.")) +
      nextStep("Check perf access or measure individual stages of the program.")
    );
  const place = unresolved(top.symbol) ? "An unresolved address" : esc(top.symbol);
  const headline =
    r.samples === 1 || top.samples === 1
      ? "Collect more samples before tuning"
      : `${place} · ${cycleShare(top.cycles_pct)} of sampled cycles`;
  const text = `CPU ${esc(r.core)} · ${count(r.samples)} user-space samples`;
  const counters = Object.entries(r.counters || {}).map(([key, n]) => [esc(key), count(n)]);
  return (
    lead(headline, text) +
    `<section class="split"><figure>
      <div class="chart-title"><h2>CPU cycles by location</h2></div>
      <div id="cpu-spots" role="group" aria-label="Select a CPU location">
      ${rows
        .map(
          (h) => `<button type="button" aria-controls="cpu-selection">
        <code>${esc(h.symbol || "Unknown")}</code>
        <span class="track"><i style="width:${h.cycles_pct}%"></i></span>
        <b>${cycleShare(h.cycles_pct)}</b></button>`,
        )
        .join("")}</div>
      </figure><aside id="cpu-selection" aria-live="polite"></aside></section>` +
    (r.error ? `<p class="caution">${esc(r.error)}</p>` : "") +
    detail(
      "Command and sampling",
      `<pre>${esc(cpuCommand(r.cmd))}</pre>
      <p>Sampling includes startup and excludes kernel time and waits.
      Each sample can represent a different number of cycles.</p>`,
    ) +
    (counters.length ? detail("Counters · separate run", table(["Event", "Count"], counters)) : "")
  );
}

function cpuPairInfo(r, i) {
  const a = r.baseline.samples_ms[i],
    b = r.candidate.samples_ms[i];
  return (
    `<h3>Pair ${i + 1} of ${count(r.baseline.samples_ms.length)}</h3>` +
    facts([
      ["Baseline", fmt(a, 5) + " ms"],
      ["Candidate", fmt(b, 5) + " ms"],
      ["Time change", delta(a / b)],
      ["Speedup", scale(a / b)],
    ])
  );
}

function cpuPairChart(r) {
  const a = r.baseline.samples_ms,
    b = r.candidate.samples_ms;
  if (
    !Array.isArray(a) ||
    !Array.isArray(b) ||
    !a.length ||
    a.length !== b.length ||
    a.length > 1000 ||
    ![...a, ...b].every((v) => Number.isFinite(v) && v > 0)
  )
    return "";
  const max = Math.max(...a, ...b);
  const [unit, factor] = max < 1 ? ["µs", 1000] : max >= 1000 ? ["s", 0.001] : ["ms", 1];
  const digits = Math.floor(Math.log10((max * factor) / 5));
  const step = Math.ceil((max * factor) / 5 / 10 ** digits) * 10 ** digits;
  const ceiling = (5 * step) / factor;
  const axis = Array.from(
    { length: 6 },
    (_, i) => `<span>${fmt((5 - i) * step, Math.max(0, -digits))}</span>`,
  ).join("");
  return `<section class="split"><figure class="${r.candidate.median_ms > r.baseline.median_ms ? "cpu-loss" : ""}">
    <div class="chart-title"><h2>Elapsed time (${unit})</h2>
      <div class="cpu-key"><span>Baseline</span><span>Candidate</span></div></div>
    <div class="cpu-chart"><div class="cpu-axis" aria-hidden="true">${axis}</div>
      <div id="cpu-pairs" role="group" aria-label="Select a measured pair">
      ${a
        .map((ms, i) => {
          const label = `Pair ${i + 1}, baseline ${time(ms)}, candidate ${time(b[i])}`;
          return `<button type="button" aria-label="${label}" title="${label}" aria-controls="cpu-selection">
          <span><i style="height:${(100 * ms) / ceiling}%"></i><i style="height:${(100 * b[i]) / ceiling}%"></i></span>
          ${i + 1}</button>`;
        })
        .join("")}</div>
    </div>
    <figcaption class="note">Select a pair with a click or the arrow keys.</figcaption>
    </figure><aside id="cpu-selection" aria-live="polite"></aside></section>`;
}

function cpuVariants({ baseline, candidate } = {}) {
  if (!Array.isArray(baseline) || !Array.isArray(candidate) || baseline.length !== candidate.length)
    return null;
  const differences = baseline.flatMap((arg, i) => (arg !== candidate[i] ? [i] : []));
  if (differences.length !== 1) return null;
  const names = [baseline[differences[0]], candidate[differences[0]]];
  if (!names.every((v) => typeof v === "string" && /^[a-z][\w.-]{0,22}$/i.test(v))) return null;
  const labels = { asm: "Assembly", avx2: "AVX2", unrolled: "unrolled AVX2" };
  return names.map((v) => labels[v] || v);
}

function cpuVerifyView(r) {
  const commands = ["baseline", "candidate"].map((k) => cpuCommand(r.cmds?.[k]));
  const [lo, hi] = Array.isArray(r.speedup_ci95) ? r.speedup_ci95 : [];
  const a = r.baseline?.median_ms,
    b = r.candidate?.median_ms;
  const valid =
    !r.error &&
    ["faster", "slower", "inconclusive"].includes(r.verdict) &&
    Number.isSafeInteger(r.output?.bytes) &&
    r.output.bytes > 0 &&
    /^[0-9a-f]{64}$/i.test(r.output.sha256) &&
    [a, b, lo, hi, r.speedup].every((x) => Number.isFinite(x) && x > 0) &&
    lo <= r.speedup &&
    r.speedup <= hi;
  if (!valid) {
    const reason =
      r.error || r.reason || "A comparison needs matching nonempty output and complete timings.";
    return (
      lead("No reliable speed comparison", esc(reason)) +
      nextStep("Keep the baseline and compare the full output on the same input.") +
      detail("Commands", `<pre>${esc(commands.join("\n"))}</pre>`)
    );
  }
  const win = r.verdict === "faster",
    loss = r.verdict === "slower";
  const change = pct(Math.abs(100 / r.speedup - 100));
  const [base, test] = cpuVariants(r.cmds) || ["the baseline", "The candidate"];
  const headline = win
    ? `${esc(test)} cut time by <span class="positive">${change}</span>`
    : loss
      ? `${esc(test)} took <span class="caution">${change}</span> longer`
      : "No clear difference in speed";
  const text = `${scale(r.speedup)} vs ${esc(base)} · ${count(r.baseline.n)} pairs`;
  const method = `<p>Median speedup ${scale(r.speedup)} (95% confidence interval ${scale(lo)}–${scale(hi)}).
      Speedup is the median of paired baseline-to-candidate time ratios.
      Timing includes startup, computation and output. It excludes validation.</p>
    <pre>${esc(commands.join("\n"))}\n\nSHA-256  ${esc(r.output.sha256)}</pre>`;
  const names = cpuVariants(r.cmds)?.map((name, i) => (i ? "Candidate · " : "Baseline · ") + name);
  return (
    lead(headline, text) +
    cpuPairChart(r) +
    `<section class="split"><div>
      <div class="chart-title"><h2>Median command time</h2><span>CPU ${esc(r.cpu?.core)}</span></div>
      ${bars(a, b, Math.max(a, b), names)}
    </div><aside><h3>Output check</h3>${facts([
      ["Bytes per run", count(r.output.bytes)],
      ["All runs", "Matched"],
    ])}</aside></section>` +
    detail("Method, commands and output", method)
  );
}

function bindCpuComparison(r) {
  const pairs = byId("cpu-pairs"),
    chart = pairs || byId("cpu-spots");
  if (!chart) return;
  const buttons = [...chart.querySelectorAll("button")],
    rows = cpuSpots(r);
  bindRows(chart, (i) => {
    for (const [j, b] of buttons.entries()) b.tabIndex = j === i ? 0 : -1;
    byId("cpu-selection").innerHTML = pairs ? cpuPairInfo(r, i) : cpuSpotInfo(rows[i], r);
  });
  chart.onkeydown = (event) => {
    const i = buttons.indexOf(event.target);
    const next = {
      ArrowRight: i + 1,
      ArrowDown: i + 1,
      ArrowLeft: i - 1,
      ArrowUp: i - 1,
      Home: 0,
      End: buttons.length - 1,
    }[event.key];
    if (i < 0 || !Number.isInteger(next)) return;
    event.preventDefault();
    buttons[next]?.focus();
    buttons[next]?.click();
  };
}
