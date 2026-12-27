const nsFile = (path) => String(path).split(/[/\\]/).pop();
const nsTime = (us) => (us >= 1000 ? fmt(us / 1000, 3) + " ms" : fmt(us, 3) + " µs");
const nsLaunches = (n) => count(n) + (n === 1 ? " launch" : " launches");
const nsArrow =
  '<svg width="13" height="14" viewBox="0 0 13 14" fill="none" aria-hidden="true"><path d="m4 3 4 4-4 4" stroke="currentColor" stroke-width="1.5"/></svg>';

function nsLead(r) {
  const d = r.brief.diagnosis,
    first = r.tool === "ncu" ? r.kernels[0] : d.hotspot,
    m = first?.metrics;
  let text = esc(d.scope);
  if (r.tool === "ncu") {
    const timed = r.kernels.filter((row) => row.duration_us != null).length;
    const scope =
      r.brief.recorded_count > r.kernels.length
        ? count(r.kernels.length) + " of " + nsLaunches(r.brief.recorded_count) + " saved"
        : timed > 1
          ? "Longest of " + count(timed) + " timed launches"
          : timed
            ? "One timed launch"
            : "";
    const counters = [
      ["DRAM", m?.dram_throughput_pct],
      ["SM", m?.sm_throughput_pct],
    ]
      .filter(([, v]) => v != null)
      .map(([label, v]) => `<b>${label} ${fmt(v, 2)}%</b>`);
    text = [scope, counters.length ? counters.join(" · ") + " of peak" : ""]
      .filter(Boolean)
      .map((part) => `<span>${part}</span>`)
      .join("");
  } else if (r.timeline?.longest_gap && d.focus === "gap") {
    const gap = r.timeline.longest_gap;
    text = `Longest gap <b>${nsTime(gap.duration_us)}</b> · Starts at <b>${nsTime(gap.start_us)}</b>`;
  } else if (first && d.focus === "kernel") {
    text =
      nsLaunches(first.calls) +
      (first.med_ns != null ? ` · Median <b>${nsTime(first.med_ns / 1000)}</b>` : "") +
      ` · Total <b>${nsTime(first.total_ns / 1000)}</b>`;
  }
  if (r.timeline?.patterns?.graph_nodes)
    text += " · " + count(r.timeline.patterns.graph_nodes) + "&nbsp;graph&nbsp;nodes";
  const title = esc(d.headline)
    .replace(/([\d,.]+ (?:ms|µs)|[\d,.]+%)/g, "<em>$1</em>")
    .replace(/Matmul (\d+×\d+)/g, "Matmul&nbsp;$1");
  return `<div class="lead ns-lead"><div><h1>${title}</h1><p class="${r.tool === "ncu" ? "ns-counter" : ""}">${text}</p></div>
    <button class="ns-action" id="ns-toggle" aria-controls="ns-agent" aria-expanded="false">Agent brief</button></div>`;
}

function saveJson(json, filename) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([json], { type: "application/json" }));
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 5000);
}

function nsAgent(brief) {
  const text = brief.summary;
  const json = JSON.stringify(brief, null, 2);
  byId("ns-agent").innerHTML =
    `<div class="section-head"><h2>Agent brief</h2>
    <div class="ns-tools"><button class="ns-action" id="ns-copy">Copy text</button>
    <button class="ns-action" id="ns-save">Save JSON</button></div></div>
    <pre id="ns-text">${esc(text)}</pre>` +
    detail("Structured evidence", `<pre>${esc(json)}</pre>`);
  byId("ns-toggle").onclick = (e) => {
    const open = byId("ns-agent").hidden;
    byId("ns-agent").hidden = !open;
    byId("ns-charts").hidden = open;
    e.currentTarget.setAttribute("aria-expanded", open);
    e.currentTarget.textContent = open ? "View charts" : "Agent brief";
  };
  bindBriefCopy(byId("ns-copy"), byId("ns-text"));
  byId("ns-save").onclick = () => saveJson(json, "nsight-brief.json");
}

function nsDetails(row) {
  const fields = [
    ["Median", row.med_ns, (v) => nsTime(v / 1000)],
    ["Mean", row.avg_ns, (v) => nsTime(v / 1000)],
    ["Shortest", row.min_ns, (v) => nsTime(v / 1000)],
    ["Longest", row.max_ns, (v) => nsTime(v / 1000)],
    ["Total time", row.total_ns, (v) => nsTime(v / 1000)],
    ["Calls", row.calls, count],
    ["Launch time", row.duration_us, nsTime],
    ["Grid", row.grid_size, esc],
    ["Block", row.block_size, esc],
    ["Process", row.process_id, esc],
  ];
  const m = row.metrics || {};
  for (const [key, name] of Object.entries({
    dram_throughput_pct: "DRAM throughput",
    sm_throughput_pct: "Compute throughput",
    memory_throughput_pct: "Memory throughput",
    tensor_pipe_pct: "Tensor activity",
    achieved_occupancy_pct: "Occupancy",
    theoretical_occupancy_pct: "Occupancy limit",
    l2_hit_rate_pct: "L2 hit rate",
    issue_active_pct: "Issue activity",
  }))
    fields.push([name, m[key], (v) => fmt(v, 2) + "%"]);
  fields.push(
    ["DRAM bytes", m.dram_bytes, count],
    ["Registers / thread", m.registers_per_thread, count],
  );
  const limits = row.occupancy_limiter
    ? `<p>Occupancy limit · ${esc(row.occupancy_limiter)}</p>`
    : "";
  const stalls = Array.isArray(row.top_stalls)
    ? row.top_stalls
        .map((s) => `<p>${esc(s.reason)} · ${pct(s.share_pct)} of stall cycles</p>`)
        .join("")
    : "";
  const checks = [
    ...(Array.isArray(row.triage?.checks) ? row.triage.checks : []),
    ...(Array.isArray(row.hints) ? row.hints.map((h) => h.text) : []),
  ].filter(Boolean);
  return (
    `<code>${esc(row.name)}</code>` +
    facts(fields.filter(([, v]) => v != null).map(([label, v, render]) => [label, render(v)])) +
    limits +
    stalls +
    (checks.length ? detail("Profiler checks", checks.map((c) => `<p>${esc(c)}</p>`).join("")) : "")
  );
}

function nsTable(r, selectKernel) {
  const rows = r.kernels,
    compute = r.tool === "ncu";
  const value = (row, key) => row[key] ?? row.metrics?.[key];
  const has = (key) => rows.some((row) => Number.isFinite(value(row, key)));
  const long = compute && rows.some((row) => row.duration_us >= 1000);
  const traffic = rows.reduce((n, row) => Math.max(n, row.metrics?.dram_bytes || 0), 0);
  const size = traffic >= 1e9 ? 1e9 : traffic >= 1e6 ? 1e6 : 1e3;
  const bytes = size === 1e9 ? "GB" : size === 1e6 ? "MB" : "KB";
  const options = (
    compute
      ? [
          ["duration_us", long ? "Time (ms)" : "Time (µs)", (v) => fmt(v / (long ? 1000 : 1), 3)],
          ["dram_throughput_pct", "DRAM (%)", (v) => fmt(v, 2) + "%"],
          ["sm_throughput_pct", "SM (%)", (v) => fmt(v, 2) + "%"],
          ["dram_bytes", "Traffic (" + bytes + ")", (v) => fmt(v / size, 2)],
          ["achieved_occupancy_pct", "Occupancy", (v) => fmt(v, 2) + "%"],
        ]
      : [
          ["time_pct", "Share (%)", (v) => pct(v)],
          ["med_ns", "Median (µs)", (v) => fmt(v / 1000, 2)],
          ["total_ns", "Total (ms)", (v) => fmt(v / 1e6, 3)],
          ["calls", "Calls", count],
        ]
  ).filter(([key]) => has(key));
  const columns = options.slice(0, 4);
  const max = new Map(
    options.map(([k]) => [
      k,
      k.endsWith("pct") ? 100 : rows.reduce((v, row) => Math.max(v, value(row, k) || 0), 0),
    ]),
  );
  let sort = 0,
    descending = true,
    showAll = false;
  const root = byId("ns-rows");
  root.dataset.columns = columns.length;
  if (options.length > 2) {
    const selector = document.createElement("div");
    selector.className = "switch ns-switch";
    selector.setAttribute("aria-label", "Chart metric");
    selector.innerHTML = options
      .slice(1)
      .map(([, label], i) => `<button aria-pressed="${!i}">${label.split(" (")[0]}</button>`)
      .join("");
    root.before(selector);
    const buttons = [...selector.children];
    for (const [i, button] of buttons.entries())
      button.onclick = () => {
        markSelection(buttons, i);
        const choice = options[i + 1];
        columns.splice(
          1,
          columns.length - 1,
          choice,
          ...options
            .slice(1)
            .filter((c) => c !== choice)
            .slice(0, 2),
        );
        if (sort > 1) sort = 0;
        paint();
      };
  }
  const cell = (row, i) => {
    const [key, , render] = columns[i],
      n = value(row, key);
    if (!Number.isFinite(n)) return '<span class="ns-cell" aria-label="Not measured">—</span>';
    const width = max.get(key) ? Math.min(100, (100 * n) / max.get(key)) : 0;
    return `<span class="ns-cell">${i < 2 ? `<i style="--width:${width}%"></i>` : ""}<span>${render(n)}</span></span>`;
  };
  function paint() {
    const key = columns[sort]?.[0];
    const ordered = [...rows].sort((a, b) => {
      const left = value(a, key),
        right = value(b, key);
      if (left == null || right == null) return Number(left == null) - Number(right == null);
      return descending ? right - left : left - right;
    });
    root.innerHTML = `<div class="ns-row ns-col"><span>${compute ? "Launch" : "Kernel"}</span>${columns
      .map(
        ([, label], i) =>
          `<button data-sort="${i}" aria-pressed="${sort === i}">${label}${sort === i ? (descending ? " ↓" : " ↑") : ""}</button>`,
      )
      .join("")}</div>`;
    const visible = ordered.slice(0, showAll ? ordered.length : 6);
    root.insertAdjacentHTML(
      "beforeend",
      visible
        .map(
          (row, i) => `
      <button class="ns-row ns-kernel" aria-expanded="false" aria-controls="ns-row-${i}">
      <span class="ns-label" title="${esc(row.name)}"><span>${esc(row.label)}</span>${compute && row.id != null ? `<small>#${esc(row.id)}</small>` : ""}</span>
      ${columns.map((_, i) => cell(row, i)).join("")}${nsArrow}</button>
      <div class="ns-detail" id="ns-row-${i}" hidden></div>`,
        )
        .join(""),
    );
    for (const [i, b] of root.querySelectorAll("[data-sort]").entries())
      b.onclick = () => {
        descending = sort === i ? !descending : true;
        sort = i;
        paint();
        root.querySelectorAll("[data-sort]")[i].focus({ preventScroll: true });
      };
    for (const [i, b] of root.querySelectorAll(".ns-kernel").entries())
      b.onclick = () => {
        const panel = b.nextElementSibling;
        if (panel.hidden) {
          panel.innerHTML = nsDetails(visible[i]);
          selectKernel?.(visible[i].name);
        }
        panel.hidden = !panel.hidden;
        b.setAttribute("aria-expanded", !panel.hidden);
      };
    if (rows.length > 6) {
      root.insertAdjacentHTML(
        "beforeend",
        `<button id="ns-more" aria-expanded="${showAll}">${showAll ? "Show top 6" : "Show all " + count(rows.length)}</button>`,
      );
      byId("ns-more").onclick = () => {
        showAll = !showAll;
        paint();
        if (!showAll) root.scrollIntoView({ block: "nearest" });
      };
    }
  }
  paint();
}

function nsTrace(r) {
  const t = r.timeline,
    root = byId("ns-trace"),
    events = t.events;
  const span = t.end_us - t.start_us;
  const stats = [
    ["Window", span],
    ["Recorded work", t.busy_us],
    ["No recorded work", t.idle_us],
    ["Copy overlap", t.overlap_us],
  ];
  root.innerHTML = `<div class="ns-stats">${stats.map(([name, us]) => `<div>${name}<b>${nsTime(us)}</b></div>`).join("")}</div>`;
  if (!events.length) return;
  const lane = (e) => e.lane ?? e.stream;
  const lanes = [...new Set(events.map(lane))];
  const lookup = new Map(r.kernels.map((row) => [row.name, row.label]));
  const duration = (e) => e.end_us - e.start_us;
  let selected = events.reduce((j, e, i) => (duration(e) > duration(events[j]) ? i : j), 0);
  let zoom = 1,
    start = t.start_us,
    gap = t.longest_gap;
  const width = () => span / zoom;
  const clamp = (x) => Math.max(t.start_us, Math.min(t.end_us - width(), x));
  const name = (e) => lookup.get(e.name) || e.name || e.kind;
  const kinds = new Set(events.map((e) => e.kind));
  root.insertAdjacentHTML(
    "beforeend",
    `<div class="section-head"><h2>GPU streams</h2>
    <div class="ns-tools"><button class="ns-action" aria-label="Zoom out" id="ns-minus">−</button>
    <button class="ns-action" aria-label="Reset zoom" id="ns-zoom">1×</button>
    <button class="ns-action" aria-label="Zoom in" id="ns-plus">+</button></div></div>
    <div role="slider" tabindex="0" aria-label="CUDA events, use arrow keys to navigate" aria-valuemin="1"
      aria-valuemax="${events.length}" id="ns-plot"></div>
    <input aria-label="Pan timeline" type="range" id="ns-pan" min="0" max="10000" value="0" hidden>
    <div class="ns-readout" id="ns-event"></div><div class="ns-key">
    ${[
      ["kernel", "Kernel"],
      ["copy", "Copy"],
      ["memset", "Fill"],
    ]
      .filter(([k]) => kinds.has(k))
      .map(([k, l]) => `<span class="ns-${k}-key">${l}</span>`)
      .join("")}
    <span class="ns-pick">Selected</span><span>${count(t.event_count)} events</span></div>
    ${t.truncated ? `<p class="caution">Showing the first ${count(events.length)} events. Totals cover the full window.</p>` : ""}`,
  );
  const plot = byId("ns-plot"),
    pan = byId("ns-pan");
  const choose = (i) => {
    selected = i;
    const e = events[i];
    if (e.end_us <= start || e.start_us >= start + width()) {
      byId("ns-event").textContent = "No displayed event in this window";
      return;
    }
    const label = `${name(e)} · ${nsTime(duration(e))} · ${nsTime(e.start_us)} from start`;
    plot.setAttribute("aria-valuenow", i + 1);
    plot.setAttribute("aria-valuetext", label);
    byId("ns-event").innerHTML = `<strong>${esc(name(e))}</strong>
      <span>${nsTime(duration(e))}</span><span>Start ${nsTime(e.start_us)}</span>`;
    plot.querySelector(".ns-selected")?.classList.remove("ns-selected");
    plot.querySelector(`[data-event="${i}"]`)?.classList.add("ns-selected");
  };
  function draw() {
    const end = start + width(),
      dx = (v) => (100 * (v - start)) / width(),
      n = plot.clientWidth > 620 ? 6 : 3;
    const useMs = width() >= 2000;
    const ticks = Array.from({ length: n + 1 }, (_, i) =>
      fmt((start + (width() * i) / n) / (useMs ? 1000 : 1), useMs ? 2 : 1),
    );
    const grouped = new Map(lanes.map((stream) => [stream, []]));
    events.forEach((e, i) => {
      if (e.end_us <= start || e.start_us >= end) return;
      const x = Math.max(0, dx(e.start_us)),
        size = Math.min(100, dx(e.end_us)) - x;
      const color = { kernel: "--blue", copy: "--green", memset: "--muted" }[e.kind];
      grouped
        .get(lane(e))
        .push(
          `<i data-event="${i}" style="left:${x}%;width:${size}%;background:var(${color})"></i>`,
        );
    });
    if (gap && gap.start_us < end && gap.end_us > start) {
      const x = Math.max(0, dx(gap.start_us)),
        size = Math.min(100, dx(gap.end_us)) - x;
      const space = ((plot.clientWidth - 43) * size) / 100;
      const label = "Gap " + nsTime(gap.duration_us);
      if (space > 18)
        grouped
          .get(lanes[0])
          .push(
            `<span class="ns-gap" title="${label}" style="left:${x}%;width:${size}%">${space > label.length * 8 + 8 ? label : ""}</span>`,
          );
    }
    plot.innerHTML =
      `<div class="ns-axis"><small>${useMs ? "ms" : "µs"}</small>
      <div>${ticks.map((tick) => `<span>${tick}</span>`).join("")}</div></div>` +
      lanes
        .map(
          (
            stream,
            j,
          ) => `<div class="ns-lane"><small title="Stream ${esc(stream)}">S${esc(stream ?? "–")}</small>
        <div data-lane="${j}">${grouped.get(stream).join("")}</div></div>`,
        )
        .join("");
    byId("ns-minus").disabled = zoom === 1;
    byId("ns-plus").disabled = zoom >= 64;
    byId("ns-zoom").textContent = zoom + "×";
    pan.hidden = zoom === 1;
    pan.value = zoom === 1 ? 0 : (10000 * (start - t.start_us)) / (span - width());
    choose(selected);
  }
  function center() {
    const e = events[selected];
    start = clamp((e.start_us + e.end_us - width()) / 2);
    draw();
  }
  byId("ns-plus").onclick = () => {
    zoom *= 2;
    center();
  };
  byId("ns-minus").onclick = () => {
    zoom /= 2;
    center();
  };
  byId("ns-zoom").onclick = () => {
    zoom = 1;
    gap = t.longest_gap;
    center();
  };
  root.addEventListener("focusgap", (event) => {
    gap = event.detail;
    const next = events.findIndex((e) => e.start_us === gap.end_us);
    selected = next >= 0 ? next : events.findIndex((e) => e.end_us === gap.start_us);
    zoom = 1;
    while (zoom < 64 && width() >= gap.duration_us * 6) zoom *= 2;
    start = clamp((gap.start_us + gap.end_us - width()) / 2);
    draw();
    plot.focus({ preventScroll: true });
  });
  pan.oninput = () => {
    start = clamp(t.start_us + ((span - width()) * Number(pan.value)) / 10000);
    const first = events.findIndex((e) => e.end_us > start && e.start_us < start + width());
    if (first >= 0) selected = first;
    draw();
  };
  plot.onkeydown = (e) => {
    const i = {
      ArrowRight: selected + 1,
      ArrowLeft: selected - 1,
      Home: 0,
      End: events.length - 1,
    }[e.key];
    if (!Number.isInteger(i)) return;
    e.preventDefault();
    selected = Math.min(events.length - 1, Math.max(0, i));
    const event = events[selected];
    if (event.end_us <= start || event.start_us >= start + width()) center();
    else choose(selected);
  };
  plot.onclick = (e) => {
    const hit = e.target.closest("[data-event]");
    if (hit) choose(Number(hit.dataset.event));
  };
  resizeChart = draw;
  draw();
  return (kernel) => {
    let match = -1;
    events.forEach((e, i) => {
      if (
        e.kind === "kernel" &&
        e.name === kernel &&
        (match < 0 || duration(e) > duration(events[match]))
      )
        match = i;
    });
    if (match < 0) return;
    selected = match;
    if (zoom > 1) center();
    else choose(selected);
  };
}

function nsInstructions(groups) {
  const samples = groups
    .filter((g) => g.instructions.length)
    .sort((a, b) => b.stall_samples - a.stall_samples);
  const root = byId("ns-source");
  const choices = samples.map((group, i) => {
    const label = group.label || group.kernel;
    const duplicate = samples.some((other) => other !== group && other.label === label);
    return `<option value="${i}">${esc(label)}${duplicate ? " · " + count(group.stall_samples) + " samples" : ""}</option>`;
  });
  root.innerHTML = `<div class="section-head"><h2>Instruction stalls</h2>
    <select aria-label="Sampled kernel" id="ns-sample">${choices.join("")}</select></div>
    <p id="ns-coverage"></p><div id="ns-instructions"></div>`;
  const select = byId("ns-sample");
  function draw() {
    const group = samples[select.selectedIndex];
    select.title = group.name || group.kernel;
    byId("ns-coverage").textContent =
      count(group.stall_samples) + " stall samples · First recorded launch";
    const peak = group.instructions.reduce((max, row) => Math.max(max, row.stall_samples), 1);
    const heading =
      '<div class="ns-instruction-head"><span>Instruction</span><span>Share</span><span>Samples</span></div>';
    byId("ns-instructions").innerHTML =
      heading +
      group.instructions
        .map((row) => {
          const reason = row.top_stall ? String(row.top_stall).replaceAll("_", " ") : "";
          const reasonShare =
            row.top_stall_pct == null ? "" : ` · ${pct(row.top_stall_pct)} of these samples`;
          return `<details><summary>
        <code>${esc(row.sass.trim().split(/\s+/)[0])}<small title="${esc(row.address)}">…${esc(String(row.address).slice(-5))}</small></code>
        <span class="ns-cell"><i style="--width:${(100 * row.stall_samples) / peak}%"></i><span>${pct(row.share_pct)}</span></span>
        <span>${count(row.stall_samples)}</span>${nsArrow}</summary>
        <div><code>${esc(row.address)}  ${esc(row.sass)}</code>
        ${reason ? `<p>Leading stall · ${esc(reason)}${reasonShare}</p>` : ""}
        ${row.line ? `<code>${esc(row.line)}</code>` : ""}</div>
      </details>`;
        })
        .join("");
  }
  select.onchange = draw;
  draw();
}

function nsDiff(c) {
  if (!c?.matched && !c?.windows) return "";
  const heading = "Compare with " + nsFile(c.baseline);
  const counts = [count(c.matched) + " matched"];
  if (c.only_before) counts.push(count(c.only_before) + " only before");
  if (c.only_after) counts.push(count(c.only_after) + " only after");
  const note = `<p>${esc(c.scope)} · ${counts.join(" · ")}</p>`;
  const warning = c.count_changes
    ? '<p class="caution">Launch counts differ. A shorter total can come from fewer calls.</p>'
    : "";
  const rows = c.rows.map((row) => [
    `<span title="${esc(row.name)}">${esc(row.label)}</span>`,
    `${count(row.before_calls)} → ${count(row.after_calls)}`,
    nsTime(row.before_us),
    nsTime(row.after_us),
    `<span class="${row.before_calls !== row.after_calls || row.delta_us === 0 ? "" : row.delta_us > 0 ? "caution" : "positive"}">${row.delta_us > 0 ? "+" : row.delta_us < 0 ? "−" : ""}${nsTime(Math.abs(row.delta_us))}</span>`,
    row.change_pct == null ? "—" : fmt(row.change_pct) + "%",
  ]);
  const changes = (c.transfers || []).flatMap(({ direction, before, after }) => {
    const rows = [[direction, before.bytes, after.bytes, pipelineBytes]];
    if (before.events !== after.events)
      rows.push([
        direction === "GPU → CPU" ? "Downloads" : "Uploads",
        before.events,
        after.events,
        pipelineCount,
      ]);
    return rows;
  });
  const copyTable = changes.length ? changeTable("Transfers", "Before", "After", changes) : "";
  const list = rows.length
    ? table(["Kernel", "Launches", "Before", "After", "Change", "Delta"], rows)
    : "";
  return detail(
    heading,
    compareWindows(c.windows) +
      copyTable +
      note +
      warning +
      `<div class="ns-comparison">${list}</div>`,
  );
}

function showNsight(r) {
  const d = r.brief.diagnosis;
  const notes = d.limitations.map((s) => `<p>${esc(s)}</p>`).join("");
  const copies = r.memory_transfers?.copies;
  const transfers =
    Array.isArray(copies) && copies.length
      ? detail(
          "Memory transfers",
          table(
            ["Direction", "Copies", "Bytes", "Sum (ms)"],
            copies.map((c) => [
              esc(c.direction || "Unknown"),
              count(c.events),
              count(c.bytes),
              fmt(c.sum_duration_ms, 3),
            ]),
          ),
        )
      : "";
  const download = r.timeline?.events?.length
    ? `<button class="ns-action" id="ns-export">Save ${r.timeline.truncated ? "partial " : ""}Perfetto trace</button>`
    : "";
  byId("dashboard").innerHTML = `<div class="ns">${nsLead(r)}
    <div id="ns-charts">${nsExperiments(r)}
    ${r.timeline ? '<div id="ns-trace"></div>' : ""}
    <div id="ns-views" role="group" aria-label="GPU analysis"></div>
    <div id="ns-kernels">${r.kernels.length ? '<div id="ns-rows"></div>' : ""}</div>
    <div id="ns-extra" hidden></div>
    ${r.brief.instruction_count ? '<section id="ns-source"></section>' : ""}
    ${d.recommendation ? "" : `<div class="ns-next"><h2>Next measurement</h2><p>${esc(d.next_step)}</p></div>`}
    ${nsDiff(r.comparison)}${transfers}
    ${detail("Capture details", `<p>${esc(nsFile(r.source))} · ${esc(d.scope)}</p>` + notes + download)}
    </div><div id="ns-agent" hidden></div></div>`;
  nsAgent(r.brief);
  bindScenarios(r);
  if (download) byId("ns-export").onclick = () => saveTrace(r.timeline, r.device);
  nsViews(r);
  const selectKernel = r.timeline ? nsTrace(r) : null;
  if (r.kernels.length) nsTable(r, selectKernel);
  if (r.brief.instruction_count) nsInstructions(r.hot_instructions);
}
