const nsText = (value) =>
  esc(value)
    .replace(/(\d) (µs|ms|×|GB|MB|MiB|KiB|GiB|B)\b/g, "$1&nbsp;$2")
    .replace(/Matmul (\d+×\d+)/g, "Matmul&nbsp;$1");

function nsExperiments(r) {
  const [first, ...others] = r.brief.opportunities;
  const pipeline = r.brief.diagnosis.pipeline || [];
  const rest = others.filter((item) => !pipeline.some((tip) => tip.evidence === item.evidence));
  if (!first) return "";
  const showChange =
    !first.measurements?.direction &&
    ["copy", "kernel", "outlier", "compute", "memory", "measure"].includes(first.kind);
  function plan(item) {
    const slider =
      item.target_us > 0 && r.timeline?.duration_us
        ? `
      <div class="ns-model" data-target-us="${item.target_us}">
        <label>What if <b>${esc(item.target)}</b> shrank by <output></output>?
          <input aria-label="Hypothetical reduction in ${esc(item.target)}" type="range" min="0" max="100" value="50">
        </label>
        <div><strong></strong> <span>with all other work fixed</span></div>
      </div>`
        : "";
    const action = item === first && showChange ? "" : nsText(item.change) + " ";
    return `<p>${action}${nsText(item.verify)}</p>${slider}`;
  }
  const ideas = pipeline.filter((item) => item.evidence !== first.evidence);
  return (
    `<details class="ns-plan">
    <summary><span><strong>${nsText(first.title)}</strong>${nsText(showChange ? first.change : first.evidence)}</span>
      <span>How to test ${nsArrow}</span></summary>
    ${plan(first)}${rest.map((item) => detail(item.title, `<p>${nsText(item.evidence)}</p>` + plan(item))).join("")}
    </details>` + pipelineIdeas(ideas)
  );
}

function bindScenarios(r) {
  const windowUs = r.timeline?.duration_us;
  byId("ns-charts")
    .querySelectorAll(".ns-model")
    .forEach((el) => {
      const slider = el.querySelector("input");
      slider.oninput = () => {
        const saved = (Number(el.dataset.targetUs) * Number(slider.value)) / 100;
        el.querySelector("output").value = slider.value + "%";
        el.querySelector("strong").textContent =
          `${nsTime(windowUs - saved)} window · ${fmt((saved * 100) / windowUs)}% shorter`;
      };
      slider.oninput();
    });
}

function activityBar(title, value, share) {
  return `<div class="ns-activity"><span>${esc(title)}</span>
    <span class="ns-cell"><i style="--width:${Math.min(100, share)}%"></i><span>${pct(share)}</span></span>
    <span>${nsTime(value)}</span></div>`;
}

function nsBreakdown(t) {
  const p = t.patterns,
    rows = [];
  if (t.copy_us) rows.push(["Copies outside kernels", nsTime(p.exposed_copy_us)]);
  if (p.communication_us)
    rows.push(
      ["NCCL during compute", nsTime(p.compute_communication_overlap_us)],
      ["NCCL outside compute", nsTime(p.exposed_communication_us)],
    );
  if (p.graph_nodes) rows.push(["CUDA Graph nodes", count(p.graph_nodes)]);
  return (
    (p.categories.length
      ? "<p>Share of summed kernel time · Categories inferred from names</p>" +
        p.categories.map((c) => activityBar(c.category, c.total_us, c.time_pct)).join("")
      : "") + (rows.length ? facts(rows) : "")
  );
}

function nsSequences(p, label) {
  const short = p.short_kernels;
  const rows = p.repeated_sequences.map(
    (seq) => `
    <div class="ns-seq"><b>${count(seq.repeats)}×</b>
    <div>${seq.kernels.map(label).join(" → ")}<p>Stream ${esc(seq.lane ?? seq.stream)} ·
    ${nsTime(seq.total_us)} in kernels · ${nsTime(seq.gap_us)} between launches</p></div></div>`,
  );
  return (
    `<p>${count(short.calls)} kernels ran in ${fmt(short.threshold_us, 0)}&nbsp;µs or less ·
    ${pct(short.time_pct)} of summed kernel time</p>` +
    (rows.join("") || "<p>No repeating sequence of short kernels in this window.</p>") +
    (p.sequence_limit_reached ? "<p>Candidate limit reached. Counts are lower bounds.</p>" : "")
  );
}

function nsGaps(t, label) {
  const apiName = (call) =>
    `<b title="${esc(call.name)}">${esc(call.name.replace(/_v\d+$/, ""))}</b>` +
    (call.nvtx ? " · " + esc(call.nvtx) : "");
  const rows = t.gaps.map((gap, i) => {
    const { api, sync, before, after } = gap;
    const visible = t.events.some((e) => e.start_us === gap.end_us || e.end_us === gap.start_us);
    const link = visible
      ? `<button class="ns-action" data-gap="${i}">Show on timeline</button>`
      : "";
    const call = api
      ? `<p>${apiName(api)} · ${nsTime(api.gpu_delay_us)} from API entry to GPU start</p>`
      : "";
    const wait = sync
      ? `<p>${apiName(sync)} · ${nsTime(sync.overlap_us)} overlap on the launch thread</p>`
      : "";
    return `<details><summary><b>${nsTime(gap.duration_us)}</b> at ${nsTime(gap.start_us)}
      <span>${before ? label(before.name) : "Start"} → ${after ? label(after.name) : "End"}</span></summary>
      ${call || "<p>No unique launch API match.</p>"}${wait}${link}</details>`;
  });
  const syncs = t.host?.top_sync || [];
  const calls = syncs.length
    ? detail(
        "Host waits across threads",
        table(
          ["API", "Calls", "Summed time"],
          syncs.map((s) => [apiName(s), count(s.calls), nsTime(s.total_us)]),
        ),
      )
    : "";
  return (
    "<p>Longest gaps across all streams. Overlapping calls alone cannot establish a cause.</p>" +
    rows.join("") +
    calls
  );
}

function nsViews(r) {
  const t = r.timeline,
    p = t?.patterns;
  if (!p) return;
  const labels = new Map(r.kernels.map((row) => [row.name, row.label]));
  const label = (name) => `<span title="${esc(name)}">${esc(labels.get(name) || name)}</span>`;
  const views = new Map();
  if (r.kernels.length) views.set("Kernels", null);
  if (t.gaps?.length) views.set("Gaps", () => nsGaps(t, label));
  if (p.short_kernels.calls) views.set("Patterns", () => nsSequences(p, label));
  if (p.categories.length || t.copy_us) views.set("Breakdown", () => nsBreakdown(t));
  views.set(
    "Streams",
    () =>
      "<p>Active time within the window · Streams can overlap</p>" +
      p.streams
        .map((s) =>
          activityBar(
            "Stream " + (s.lane ?? s.stream ?? "—"),
            s.busy_us,
            (100 * s.busy_us) / t.duration_us,
          ),
        )
        .join(""),
  );
  const buttons = byId("ns-views"),
    content = byId("ns-extra");
  buttons.innerHTML = [...views.keys()].map((name) => `<button>${name}</button>`).join("");
  bindRows(buttons, (i) => {
    const render = [...views.values()][i];
    byId("ns-kernels").hidden = Boolean(render);
    content.hidden = !render;
    content.innerHTML = render ? render() : "";
    for (const button of content.querySelectorAll("[data-gap]"))
      button.onclick = () => {
        const trace = byId("ns-trace");
        trace.dispatchEvent(
          new CustomEvent("focusgap", { detail: t.gaps[Number(button.dataset.gap)] }),
        );
        trace.scrollIntoView({ block: "nearest" });
      };
  });
}

function compareWindows(windows) {
  if (!windows) return "";
  const longest = Math.max(...windows.map((w) => w.duration_us));
  const rows = windows
    .map(
      (w, i) => `<div class="ns-window">
    <span>${i ? "After" : "Before"}</span>
    <div style="--window:${(100 * w.duration_us) / longest}%;--busy:${(100 * w.busy_us) / w.duration_us}%">
      <i title="Recorded work · ${nsTime(w.busy_us)}"></i><i title="Gaps · ${nsTime(w.idle_us)}"></i></div>
    <span>${nsTime(w.duration_us)}</span><b>${pct(w.idle_pct)} gaps</b></div>`,
    )
    .join("");
  return `<div class="ns-windows">${rows}</div>`;
}

function saveTrace(t, device) {
  const lanes = t.patterns?.streams || [];
  const last = lanes.reduce((max, s) => Math.max(max, s.stream ?? 0), 0);
  const ids = new Map(lanes.map((s, i) => [s.lane, last + i + 1]));
  const traceEvents = t.events.map((e) => ({
    ph: "X",
    pid: Number(device) + 1,
    tid: e.lane ? ids.get(e.lane) : (e.stream ?? 0),
    cat: e.kind,
    name: e.name || e.kind,
    ts: e.start_us,
    dur: e.end_us - e.start_us,
  }));
  saveJson(JSON.stringify({ traceEvents }), t.truncated ? "partial-trace.json" : "trace.json");
}
