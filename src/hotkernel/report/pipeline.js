function pipelineTime(us) {
  if (!Number.isFinite(us)) return "—";
  if (us >= 1000) return fmt(us / 1000, 2) + " ms";
  return fmt(us, us < 10 ? 2 : 1) + " µs";
}
function pipelineBytes(n) {
  if (n < 1024) return count(n) + " B";
  if (n >= 1073741824) return fmt(n / 1073741824, 2) + " GiB";
  return n >= 1048576 ? fmt(n / 1048576, 1) + " MiB" : fmt(n / 1024, 1) + " KiB";
}
const pipelineCount = (n) => fmt(n, Number.isInteger(n) ? 0 : 1);

function changeTable(title, before, after, rows) {
  const cell = (value, max, format) =>
    `<td><i aria-hidden="true" style="--pct:${max > 0 ? (100 * value) / max : 0}%"></i><span>${format(value)}</span></td>`;
  return `<table class="change-table">
    <thead><tr><th scope="col">${esc(title)}</th><th scope="col">${esc(before)}</th><th scope="col">${esc(after)}</th></tr></thead>
    <tbody>${rows.map(([label, a, b, format]) => `<tr><th scope="row">${esc(label)}</th>${cell(a, Math.max(a, b), format)}${cell(b, Math.max(a, b), format)}</tr>`).join("")}</tbody>
    </table>`;
}

function pipelineIdeas(items, heading = "Pipeline experiments", trial = null) {
  if (!Array.isArray(items) || !items.length) return "";
  const words = (s) =>
    esc(s)
      .replace(/(\d) (µs|ms|MiB|KiB|GiB|B)\b/g, "$1&nbsp;$2")
      .replace(/Matmul (\d+×\d+)/g, "Matmul&nbsp;$1")
      .replace(/(?:CPU → GPU → CPU|GPU → CPU → GPU|CPU → GPU|GPU → CPU)/g, (s) =>
        s.replaceAll(" ", "&nbsp;"),
      );
  const labels = {
    architecture: "GPU",
    preprocess: "Input",
    postprocess: "Output",
    fusion: "Fuse",
    roundtrip: "Copies",
    scalar_read: "Reads",
  };
  function metric(item) {
    const m = item.measurements;
    if (!m) return "";
    if (m.repeats) return (m.lower_bound ? "≥ " : "") + count(m.repeats) + " repeats";
    if (m.bytes) return m.avg_bytes < 65536 ? count(m.events) + " copies" : pipelineBytes(m.bytes);
    if (m.reads_per_call) return pipelineCount(m.reads_per_call) + " per call";
    if (m.copies_per_call) return pipelineCount(m.copies_per_call) + " per call";
    return m.pairs
      ? pipelineTime(m.copy_us_per_call) + " copying"
      : pipelineTime(m.cpu_us_per_call) + " CPU";
  }
  function evidence(item) {
    const m = item.measurements;
    if (m?.repeats) {
      const lead = `Stream ${m.lane ?? m.stream} · ${pipelineTime(m.total_us)} in kernels · ${pipelineTime(m.gap_us)} between launches`;
      if (m.epilogue_share_pct == null) return words(lead);
      const tail = item.operations.slice(1).join(" → ");
      return (
        words(lead) +
        `</p><p>${words(tail)} took <b>${pipelineTime(m.epilogue_us)}</b> (${pct(m.epilogue_share_pct)} of kernel time in this chain).`
      );
    }
    if (m?.bytes) {
      const parts = [
        item.operations.join(" → "),
        count(m.events) + " copies",
        pipelineBytes(m.avg_bytes) + " on average",
      ];
      if (Number.isFinite(m.exposed_us))
        parts.push(pipelineTime(m.exposed_us) + " outside kernels");
      if (m.pageable_events === m.events) parts.push("Pageable host memory");
      if (m.affine_after_upload)
        parts.push(
          `GPU conversion or copy, offset and scale followed ${count(m.affine_after_upload)} uploads on the same stream`,
        );
      return words(parts.join(" · "));
    }
    if (m?.reads || m?.copies || m?.pairs) return words(item.evidence);
    if (m?.cpu_us_per_call) return "CPU · " + item.operations.map(words).join(" → ");
    return words(item.evidence);
  }
  function row(item) {
    const fusion = item.kind === "fusion";
    const match = trial?.gpu_matches.find(
      (x) => x.kind === item.kind && x.source_stage === item.measurements?.stage,
    );
    const name = fusion ? item.operations.map(words).join(" → ") : words(item.title);
    const location = item.location
      ? `<code>${esc(item.location.file)}:${esc(item.location.line)}</code>`
      : "";
    const result = match
      ? `<p>${trial.label} · GPU stage “${words(match.stage)}” ran ${match.operations.map(words).join(" → ")}.</p>`
      : "";
    const action = match ? "" : `<p>${words(item.change)}</p>`;
    const example =
      !match && item.example ? `<pre aria-label="PyTorch example">${esc(item.example)}</pre>` : "";
    return `<details class="idea">
      <summary><span>${esc(labels[item.kind])}</span><strong>${name}</strong>
        <b>${metric(item)}</b><svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true"><path d="M4 2.5 9 7l-5 4.5" stroke="currentColor" fill="none" stroke-width="1.5"/></svg>
      </summary>
      <div>${location}<p>${evidence(item)}</p>${result}${action}${example}
      <p><b>Verify</b> ${words(item.verify)}</p></div></details>`;
  }
  return `<div class="pipeline"><h2>${esc(heading)}</h2>${items.map(row).join("")}</div>`;
}

function bindBriefCopy(button, source) {
  button.onclick = async () => {
    try {
      await navigator.clipboard.writeText(source.textContent);
      button.textContent = "Copied";
    } catch {
      getSelection().selectAllChildren(source);
      button.textContent = "Text selected";
    }
    setTimeout(() => {
      button.textContent = "Copy text";
    }, 1600);
  };
}
