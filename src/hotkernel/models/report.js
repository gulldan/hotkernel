const modelViews = __HOTKERNEL_MODELS__;
function modelName(r) {
  const pos = Array.isArray(r.cmd) ? r.cmd.indexOf("analyze") : -1;
  const path = r.script || (pos >= 0 && r.cmd[pos + 1]);
  if (!path) return "PyTorch model";
  const name = String(path).split(/[/\\]/).pop().replace(/\.py$/, "");
  if (name === "swiglu_model") return "SwiGLU";
  return name
    .replace(/_model$/, "")
    .replaceAll("_", " ")
    .replace(/\b(cpu|gpu)\b/gi, (s) => s.toUpperCase())
    .replace(/\btopk\b/i, "top-k")
    .replace(/^./, (c) => c.toUpperCase());
}

const latencyMs = (v) => (v < 0.1 ? time(v) : fmt(v, 3) + " ms");
function latencyStory(r) {
  const { p50_ms: mid, n, samples_ms: samples = [] } = r.latency;
  const name = esc(modelName(r));
  const limit = mid * 2;
  const start = samples.findLastIndex((v) => v < limit) + 1;
  const tail = samples.length - start;
  const early = median(samples.slice(0, start)),
    late = median(samples.slice(start));
  if (samples.length === n && start >= 3 && tail >= 2 && early > 0 && late / early >= 2) {
    return {
      title: `Last ${count(tail)} calls took <em class="spike">${fmt(late / early)}×</em> as long`,
      text: `Median <b>${latencyMs(early)}</b> → <b>${latencyMs(late)}</b> at call&nbsp;${start + 1}`,
      index: start,
      ratio: late / early,
    };
  }
  const slow = samples.filter((ms) => ms >= limit).length;
  if (mid > 0 && samples.length === n && slow) {
    const peak = samples.reduce((a, b) => Math.max(a, b));
    return {
      title: `<em class="spike">${slow} of ${count(n)}</em> calls ≥&nbsp;2×&nbsp;median`,
      text: `Peak <b>${latencyMs(peak)}</b> at <b>call&nbsp;${samples.indexOf(peak) + 1}</b>`,
    };
  }
  return {
    title: `${name} median <em>${latencyMs(mid)}</em>`,
    text: `${count(n)} timed calls · P95 <b>${latencyMs(r.latency.p95_ms)}</b>`,
    showsStats: true,
  };
}

function comparableModels(r) {
  const path = (d) =>
    d.script ||
    (Array.isArray(d.cmd) && d.cmd.includes("analyze") && d.cmd[d.cmd.indexOf("analyze") + 1]);
  if (!path(r) || !r.latency.samples_ms?.length) return [];
  return runs.filter(
    (d, i) =>
      kinds[i] === "model" &&
      path(d) === path(r) &&
      d.device.name === r.device.name &&
      d.latency.samples_ms?.length === r.latency.samples_ms.length,
  );
}

function drawRuns(root, peers, active, selected, choose) {
  const n = peers[0].latency.samples_ms.length;
  const max =
    peers.reduce((v, r) => r.latency.samples_ms.reduce((a, b) => Math.max(a, b), v), 0) || 1;
  const height = 64,
    w = root.clientWidth,
    small = w < 620;
  if (w < 1) return;
  const left = small ? 41 : 58,
    right = small ? 76 : 246;
  const plotWidth = w - left - right,
    pitch = plotWidth / Math.max(1, n - 1);
  const x = (i) => left + pitch * i;
  const y = (v) => height - 5 - (v / max) * (height - 14);
  const axis = Array.from({ length: n }, (_, i) =>
    i === 0 ||
    i === n - 1 ||
    pitch >= 27 ||
    ((i + 1) % 5 === 0 && i * pitch > 27 && (n - 1 - i) * pitch > 27)
      ? `<text x="${x(i)}" y="14" text-anchor="middle">${i + 1}</text>`
      : "",
  ).join("");
  const header = `<svg height="21" width="100%"><text y="14">Call</text>${axis}
    <text class="call-index" x="${w - (small ? 1 : 155)}" y="14" text-anchor="end"></text>
    ${small ? "" : `<text x="${w - 77}" y="14" text-anchor="end">Median</text><text x="${w - 1}" y="14" text-anchor="end">P95</text>`}
    </svg>`;
  const grid = Array.from({ length: n }, (_, i) =>
    pitch >= 14 || i % Math.ceil(20 / pitch) === 0
      ? `<path class="grid" d="M${x(i)} 0V${height}"/>`
      : "",
  ).join("");
  root.innerHTML =
    header +
    peers
      .map((run, j) => {
        const t = run.latency,
          values = t.samples_ms;
        const trace = values.map((v, i) => x(i) + "," + y(v)).join(" ");
        const peaks = values
          .map((v, i) => {
            if (!t.p50_ms || v < t.p50_ms * 2) return "";
            return (
              (i
                ? `<path d="M${x(i - 1)} ${y(values[i - 1])}L${x(i)} ${y(v)}" stroke="var(--red)" stroke-width="2"/>`
                : "") + `<circle cx="${x(i)}" cy="${y(v)}" r="2.6" fill="var(--red)"/>`
            );
          })
          .join("");
        return `<svg class="trace-row" width="100%" height="${height}" aria-hidden="true">
      <text class="${run === active ? "active-label" : ""}" x="0" y="36">${small ? "R" : "Run "}${j + 1}</text>
      ${grid}
      <path d="M${trace} V${height - 1} H${left}Z" fill="var(--blue)" opacity=".09"/>
      <polyline stroke="var(--blue)" stroke-width="2" stroke-linejoin="round" points="${trace}" fill="none"/>
      ${peaks}<g class="marker"></g>
      <text class="call-value" x="${w - (small ? 1 : 155)}" y="36" text-anchor="end"></text>
      ${
        small
          ? ""
          : `<text x="${w - 77}" y="36" text-anchor="end">${fmt(t.p50_ms, 3)}</text>
        <text x="${w - 1}" y="36" text-anchor="end">${fmt(t.p95_ms, 3)}</text>`
      }
    </svg>`;
      })
      .join("");
  function inspect(i) {
    selected = Math.min(n - 1, Math.max(0, i));
    choose(selected);
    const values = [];
    root.querySelector(".call-index").textContent = `Call ${selected + 1}`;
    root.querySelectorAll(".trace-row").forEach((svg, j) => {
      const t = peers[j].latency,
        v = t.samples_ms[selected],
        px = x(selected);
      const highlight = t.p50_ms > 0 && v >= t.p50_ms * 2;
      svg.querySelector(".marker").innerHTML =
        `<path d="M${px} 0V${height}" stroke="currentColor" opacity=".6"/>
        <circle r="4.5" stroke="var(--panel)" stroke-width="1.6" cx="${px}" cy="${y(v)}" fill="${highlight ? "var(--red)" : "var(--blue)"}"/>`;
      const cell = svg.querySelector(".call-value");
      cell.style.fill = highlight ? "var(--red)" : "var(--ink)";
      cell.textContent = fmt(v, 3);
      values.push(`Run ${j + 1}, ${latencyMs(v)}`);
    });
    root.setAttribute("aria-valuenow", selected + 1);
    root.setAttribute("aria-valuetext", `Call ${selected + 1}. ${values.join(". ")}`);
  }
  root.onpointerdown = root.onpointermove = (e) => {
    const delta = e.clientX - root.getBoundingClientRect().left - left;
    if (delta >= -10 && delta <= plotWidth + 10) inspect(Math.round(delta / pitch));
  };
  root.onkeydown = (e) => {
    const next = { ArrowLeft: selected - 1, ArrowRight: selected + 1, Home: 0, End: n - 1 }[e.key];
    if (Number.isInteger(next)) {
      e.preventDefault();
      inspect(next);
    }
  };
  inspect(selected);
}

function latencyView(r, peers, story, trial) {
  const t = r.latency;
  const plot = t.samples_ms?.length;
  const modes = [
    ...(trial ? ["Pairs", "Saved"] : []),
    ...(peers.length > 1 ? ["Compare"] : []),
    "Line",
    "Bars",
  ];
  return `<section class="timeline">
    <div class="section-head"><div class="chart-title"><h2 id="plot-title">Latency</h2>${
      story.showsStats
        ? ""
        : `
      <span class="single-stat">Median <b>${latencyMs(t.p50_ms)}</b></span>
      <span class="single-stat" title="95th percentile">P95 <b>${latencyMs(t.p95_ms)}</b></span>`
    }</div>
      ${plot ? `<div class="switch" id="plot-mode">${modes.map((mode) => `<button>${mode}</button>`).join("")}</div>` : ""}
    </div>
    ${
      plot
        ? `<div id="latency-chart" tabindex="0" role="slider" aria-label="Latency by call"
      aria-valuemin="1" aria-valuemax="${plot}" aria-describedby="chart-help"></div>
      <span class="sr-only" id="chart-help">Use arrow keys to inspect calls. Home and End jump to the first and last call.</span>`
        : '<p class="note">This file only contains summary statistics.</p>'
    }
    <div class="chart-foot">${plot ? '<div class="plot-key"><span>Per call</span><span>≥ 2× median</span></div>' : ""}
    ${conditionNote(r.gpu_state)}</div>
  </section>`;
}

function conditionNote(state) {
  const messages = [];
  const n = state?.other_process_count;
  if (!Number.isInteger(n)) messages.push("GPU load unknown.");
  else if (n > 0)
    messages.push(`GPU shared with ${count(n)} other ${n === 1 ? "process" : "processes"}.`);
  if (state?.throttled) messages.push("GPU throttled.");
  if (!messages.length) return "";
  return `<div class="condition" title="Repeat on an idle GPU before comparing speeds."><svg width="16" height="16" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.6" aria-hidden="true">
    <circle cx="10" cy="10" r="8"/><path d="M10 9v5m0-9v2"/></svg>${messages.join(" ")}</div>`;
}

function latencyChart(r, story, peers, trial) {
  const t = r.latency;
  const root = byId("latency-chart"),
    samples = t.samples_ms;
  const max = samples.reduce((a, b) => Math.max(a, b));
  const count = samples.length;
  const unit = max < 0.1 ? 1000 : 1;
  const order = 10 ** Math.floor(Math.log10((max * unit || 1) / 4));
  const step = order * [1, 2, 2.5, 5, 10].find((v) => v * order >= (max * unit) / 4);
  const levels = Math.max(1, Math.ceil((max * unit) / step));
  const markers = Math.max(0, Math.min(5, 1 - Math.floor(Math.log10(step))));
  const slow = (i) => t.p50_ms > 0 && samples[i] >= 2 * t.p50_ms;
  const color = (i) => (slow(i) ? "var(--red)" : "var(--blue)");
  let selected = story.index ?? samples.indexOf(max),
    pairIndex = 0,
    mode = "Line";
  function paint() {
    root.classList.toggle("compare", mode === "Compare");
    const paired = mode === "Pairs" || mode === "Saved";
    root.classList.toggle("paired", paired);
    root.classList.toggle("savings", mode === "Saved");
    if (paired) {
      pairedChart(root, trial, mode === "Saved", pairIndex, (i) => (pairIndex = i));
      return;
    }
    root.setAttribute("aria-valuemax", count);
    root.setAttribute("aria-label", "Latency by call");
    if (mode === "Compare") {
      drawRuns(root, peers, r, selected, (i) => (selected = i));
      return;
    }
    const w = root.clientWidth,
      h = root.clientHeight;
    if (!w || !h) return;
    const top = 16,
      bottom = h - 27,
      left = 47,
      right = w - 16;
    const pitch = (right - left) / count;
    const x = (i) => left + (i + 0.5) * pitch;
    const y = (v) => bottom - ((v * unit) / (levels * step)) * (bottom - top);
    const points = samples.map((v, i) => [x(i), y(v)]);
    const hit = (e) => {
      const dx = e.clientX - root.getBoundingClientRect().left;
      inspect(Math.floor((dx - left) / pitch));
    };
    root.onpointermove = root.onpointerdown = hit;
    const grid = Array.from({ length: levels + 1 }, (_, i) => {
      const py = y((i * step) / unit);
      const label =
        Number((step * i).toFixed(markers)) + (i === levels ? (unit > 1 ? " µs" : " ms") : "");
      return `<path class="grid" d="M${left} ${py}H${right}"/><text x="${left - 9}" y="${py + 4}" text-anchor="end">${label}</text>`;
    }).join("");
    const stride = Math.ceil(42 / pitch);
    const axis = points
      .map(([px], i) =>
        i === 0 ||
        i === count - 1 ||
        ((i + 1) % stride === 0 && i * pitch >= 29 && count - 1 - i >= stride)
          ? `<text x="${px}" y="${h - 5}" text-anchor="middle">${i + 1}</text>`
          : "",
      )
      .join("");
    let graph = "";
    if (mode === "Line") {
      graph = `<defs><linearGradient id="fill" x2="0" y2="100%">
         <stop stop-color="var(--blue)" stop-opacity=".26"/><stop offset="1" stop-color="var(--blue)" stop-opacity=".015"/>
        </linearGradient></defs>
        <path fill="url(#fill)" d="M${points.join(" L")} V${bottom} H${x(0)} Z"/>`;
      graph += points
        .map(
          ([px, py], i) =>
            (i
              ? `<path d="M${points[i - 1]} L${px} ${py}" stroke="${color(i)}" stroke-width="2.4"/>`
              : "") + (pitch > 9 ? `<circle cx="${px}" cy="${py}" r="3" fill="${color(i)}"/>` : ""),
        )
        .join("");
    } else {
      const width = Math.min(40, pitch * 0.7);
      graph = points
        .map(
          ([px, py], i) =>
            `<rect x="${px - width / 2}" y="${py}" width="${width}" height="${bottom - py}" rx="2" fill="${color(i)}"/>`,
        )
        .join("");
    }
    root.innerHTML = `<svg width="100%" height="100%" aria-hidden="true">${grid}${axis}
       <text x="0" y="${h - 5}">Call</text>
       ${graph}<g id="cursor"></g></svg><div id="sample-time"></div>`;
    function inspect(i) {
      selected = Math.max(0, Math.min(count - 1, i));
      const [px, py] = points[selected],
        v = samples[selected];
      const label = `Call ${selected + 1} of ${count}, ${latencyMs(v)}`;
      byId("cursor").innerHTML =
        `<path d="M${px} ${top}V${bottom}" stroke="currentColor" opacity=".55" stroke-dasharray="3 3"/>
        <circle cx="${px}" cy="${py}" r="5" fill="${color(selected)}" stroke="var(--panel)" stroke-width="2"/>`;
      const tip = byId("sample-time");
      tip.innerHTML = `Call ${selected + 1}<b>${latencyMs(v)}</b>`;
      tip.style.left =
        Math.min(
          w - tip.offsetWidth,
          Math.max(0, px + (px > w * 0.55 ? -tip.offsetWidth - 14 : 14)),
        ) + "px";
      tip.style.top =
        Math.max(0, Math.min(bottom - tip.offsetHeight, py - tip.offsetHeight / 2)) + "px";
      root.setAttribute("aria-valuenow", selected + 1);
      root.setAttribute("aria-valuetext", label);
    }
    root.onkeydown = (e) => {
      const target = { ArrowLeft: selected - 1, ArrowRight: selected + 1, Home: 0, End: count - 1 }[
        e.key
      ];
      if (Number.isInteger(target)) {
        e.preventDefault();
        inspect(target);
      }
    };
    inspect(selected);
  }
  const lead = document.querySelector(".lead");
  const comparison = lead.innerHTML;
  const key = document.querySelector(".plot-key");
  const singleKey = key.innerHTML;
  resizeChart = paint;
  const controls = byId("plot-mode");
  bindRows(controls, (i) => {
    mode = controls.children[i].textContent;
    const baseline = mode === "Line" || mode === "Bars";
    key.innerHTML =
      mode === "Saved"
        ? `<span>${trial.label} faster</span><span>Slower</span>`
        : mode === "Pairs"
          ? `<span>Baseline</span><span>${trial.label}</span>`
          : singleKey;
    byId("plot-title").textContent =
      mode === "Pairs"
        ? "Paired latency"
        : mode === "Saved"
          ? "Time saved per pair"
          : trial && mode === "Compare"
            ? "Baseline by run"
            : trial && baseline
              ? "Baseline latency"
              : "Latency";
    if (trial || !baseline) lead.innerHTML = comparison;
    else lead.innerHTML = `<h1>${story.title}</h1><p>${story.text}</p>`;
    paint();
  });
}

const gpuViews = {
  kernels: [
    "GPU kernels",
    "CUDA events can overlap. Their share of GPU time does not tell us how much faster the whole model could run.",
  ],
  ops: [
    "PyTorch",
    "GPU time includes nested PyTorch operations. Adding these rows would double-count work.",
  ],
  cpu_ops: ["CPU", "CPU time excludes nested operations and can overlap with GPU work."],
  stages: ["Stages", "GPU time includes nested stages. These timings may overlap."],
};

function gpuStep(key, row) {
  if (key === "cpu_ops")
    return "Check the timeline for gaps in GPU activity while this CPU operation runs.";
  if (key === "ops")
    return "Time this operation with the same input shapes, then check the full model.";
  if (key === "stages")
    return "Break this stage down by operation to find the most expensive part.";
  if (/memcpy|memset/i.test(row.name))
    return "Check whether compute waits for this memory operation in Nsight Systems.";
  return "Use Nsight Compute to check whether memory traffic or arithmetic limits this kernel.";
}

function gpuBreakdown(profile, key) {
  const field = key === "cpu_ops" ? "self_cpu_time_us" : "device_time_us";
  const steps = profile.profiled_calls > 0 ? profile.profiled_calls : 1;
  const per = profile.profiled_calls > 0 ? "Per call" : "Total";
  const rows = profile[key]
    .filter((r) => Number.isFinite(r[field]) && r[field] > 0)
    .sort((a, b) => b[field] - a[field]);
  const share =
    key === "kernels" &&
    rows.length &&
    rows.every((r) => Number.isFinite(r.pct) && r.pct >= 0 && r.pct <= 100);
  const mm = rows.filter((r) => /gemm/i.test(r.name));
  const fraction = mm.reduce((total, r) => total + r.pct, 0);
  const title =
    share && mm.length && fraction >= 50 && fraction <= 100
      ? `Matmul · <em>${pct(fraction)}</em> of CUDA time`
      : {
          kernels: "CUDA time",
          ops: "PyTorch operations",
          cpu_ops: "CPU time",
          stages: "Model stages",
        }[key];
  byId("gpu-title").innerHTML = title;
  byId("gpu-note").textContent = gpuViews[key][1];
  const root = byId("gpu-rows");
  root.classList.toggle("duration-only", !share);
  if (key === "stages" && profile.cpu_stages?.length) {
    const stages = new Map(
      [...profile.cpu_stages, ...profile.stages].map((stage) => [stage.name, stage]),
    );
    const timed = Array.from(stages.values()).filter(
      (stage) => Number.isFinite(stage.cpu_time_us) && Number.isFinite(stage.device_time_us),
    );
    if (timed.length) {
      root.innerHTML =
        changeTable(
          per,
          "Host",
          "CUDA",
          timed.map((s) => [s.name, s.cpu_time_us / steps, s.device_time_us / steps, pipelineTime]),
        ) +
        '<p class="stage-note">Host time includes waits. Nested stages and GPU activity can overlap.</p>';
      return;
    }
  }
  if (!rows.length) {
    root.textContent = "No durations recorded.";
    return;
  }
  const label = (r) => esc(r.label || r.name || "Unnamed operation");
  const avg = (r) => (r.calls > 0 ? fmt(r[field] / r.calls, 2) + " µs" : "—");
  root.innerHTML =
    `<div class="gpu-row columns"><span>${key === "kernels" ? "Kernel" : "Operation"}</span>
      <span>${share ? "CUDA share" : "Relative time"}</span><span>${per}</span>
      <span class="event">Events</span><span class="event">Per event</span></div>` +
    rows
      .map((r, i) => {
        const width = share ? r.pct : (100 * r[field]) / rows[0][field];
        return `<button class="gpu-row" aria-expanded="false" aria-controls="op-${i}">
        <span>${label(r)}</span>
        <span class="gpu-share"><i><i style="width:${width}%"></i></i>${share ? pct(r.pct) : ""}</span>
        <span>${fmt(r[field] / steps, 2)} µs</span>
        <span class="event">${count(r.calls)}</span><span class="event">${avg(r)}</span>
        <svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" aria-hidden="true"><path d="m5 3 5 5-5 5"/></svg>
      </button><div id="op-${i}" class="op-detail" hidden></div>`;
      })
      .join("");
  const buttons = [...root.querySelectorAll("button")];
  buttons.forEach((button, i) => {
    button.onclick = () => {
      const detail = button.nextElementSibling;
      const open = detail.hidden;
      for (const other of buttons) {
        other.setAttribute("aria-expanded", "false");
        other.nextElementSibling.hidden = true;
      }
      if (!open) return;
      button.setAttribute("aria-expanded", "true");
      const row = rows[i];
      const events = row.calls
        ? `<p class="mobile-events">${count(row.calls)} events · ${avg(row)} per event</p>`
        : "";
      detail.innerHTML = `${events}<p>${gpuStep(key, row)}</p>
        <pre>${esc(row.name)}${row.input_shapes ? "\n" + esc(row.input_shapes) : ""}</pre>`;
      detail.hidden = false;
    };
  });
}

function bindProfiles(r, view) {
  const picker = byId("profile-picker"),
    controls = byId("gpu-controls");
  const paint = () => {
    const key = picker.value;
    const profile = key === "baseline" ? r.profile : r[key].profile;
    const selected = controls.querySelector('[aria-pressed="true"]')?.dataset.key;
    const keys = Object.keys(gpuViews).filter((name) => profile[name]?.length);
    for (const [i, row] of profile.kernels.entries())
      row.label = view.labels[key][i] || row.short_name || row.name;
    controls.innerHTML = keys
      .map((name) => `<button data-key="${name}">${gpuViews[name][0]}</button>`)
      .join("");
    bindRows(controls, (i) => gpuBreakdown(profile, keys[i]));
    if (selected && keys.includes(selected)) controls.children[keys.indexOf(selected)].click();
  };
  picker.onchange = paint;
  paint();
}

function showModel(r, index, active) {
  const { latency, profile } = r;
  const story = latencyStory(r);
  const peers = comparableModels(r);
  const view = modelViews[index];
  const checked = ["candidate", "compile"].map((key) => pairedTrial(r, view, key)).filter(Boolean);
  const trial = checked.find((item) => item.key === active) ?? checked[0];
  const multiple = checked.length > 1;
  const changes = peers.map(latencyStory).filter((s) => s.index != null);
  const compare = peers.length > 1 && changes.length > 0;
  const summary = compare
    ? `<em class="spike">${changes.length} of ${peers.length}</em> runs slowed at the end`
    : story.title;
  const run = compare ? `Run&nbsp;${peers.indexOf(r) + 1} · ` : "";
  const explanation =
    run +
    (compare && story.index != null
      ? `Median latency rose <b>${fmt(story.ratio)}×</b> at <b>call&nbsp;${story.index + 1}</b>`
      : story.text);
  const profiles = Object.keys(view.labels).filter(
    (key) => !multiple || key === "baseline" || key === trial.key,
  );
  const labels = { baseline: "Baseline", candidate: "Candidate", compile: "torch.compile" };
  const keys = Object.keys(gpuViews).filter((key) => profile[key]?.length);
  const environment = [
    ["GPU", esc(r.device.name)],
    ["PyTorch", esc(r.torch)],
    ["CUDA", esc(r.cuda)],
    ["Peak memory", Number.isFinite(r.peak_allocated_mib) && fmt(r.peak_allocated_mib) + " MiB"],
  ].filter(([, value]) => value);

  const switcher = multiple
    ? `<div id="trial-mode" class="switch" role="group" aria-label="Compare against baseline">
        ${checked.map((item) => `<button aria-pressed="${trial === item}">${item.label}</button>`).join("")}</div>`
    : "";
  const results = (multiple ? [trial.key] : ["candidate", "compile"])
    .map((key) =>
      modelTrial(
        r[key],
        labels[key],
        view.trials?.[key],
        trial?.key === key ? repeatResults(r, trial, peers) : "",
      ),
    )
    .join("");
  byId("dashboard").innerHTML =
    switcher +
    (trial ? trialLead(trial) : lead(summary, explanation)) +
    results +
    (trial ? "" : pipelineIdeas(view.pipeline, "What to test")) +
    latencyView(r, peers, story, trial) +
    (trial ? pipelineIdeas(view.pipeline, "Baseline findings", trial) : "") +
    (!profile.kernels.length
      ? "<p>No CUDA events recorded. Check that the model runs on the GPU and CUPTI is available.</p>"
      : "") +
    (keys.length
      ? `<section class="breakdown">
      <div class="section-head"><h2 id="gpu-title"></h2>
        <div class="profile-options"><select id="profile-picker" aria-label="Profile to inspect" ${profiles.length > 1 ? "" : "hidden"}>${profiles.map((key) => `<option value="${key}">${labels[key]}</option>`).join("")}</select>
        <div class="switch" id="gpu-controls"></div></div></div>
      <div id="gpu-rows"></div>
    </section>`
      : "") +
    `<details class="model-brief"><summary>Agent brief</summary>
      <div class="brief-controls">
        <select aria-label="Advice for" id="advice-variant" ${Object.keys(view.briefs).length < 2 ? "hidden" : ""}>
           ${Object.keys(view.briefs)
             .map((key) => `<option value="${key}">${labels[key]}</option>`)
             .join("")}
        </select>
        <button id="advice-copy">Copy text</button>
      </div>
      <pre id="advice-text"></pre></details>` +
    detail("Measurement details", `<p id="gpu-note"></p>` + facts(environment));
  const brief = byId("advice-variant"),
    advice = byId("advice-text");
  brief.value = trial?.key ?? Object.keys(view.trials || {})[0] ?? "baseline";
  brief.onchange = () => {
    advice.textContent = view.briefs[brief.value];
  };
  brief.onchange();
  bindBriefCopy(byId("advice-copy"), advice);
  if (multiple) {
    const selector = "#trial-mode button";
    document.querySelectorAll(selector).forEach((button, i) => {
      button.onclick = () => {
        if (trial === checked[i]) return;
        showModel(r, index, checked[i].key);
        document.querySelectorAll(selector)[i].focus({ preventScroll: true });
      };
    });
  }
  if (latency.samples_ms?.length) latencyChart(r, story, peers, trial);
  if (keys.length) bindProfiles(r, view);
}
