function pipelineIdeas(items, model = false) {
  if (!Array.isArray(items) || !items.length) return "";
  const words = (s) =>
    esc(s)
      .replace(/(\d) (µs|ms|MiB|KiB)\b/g, "$1&nbsp;$2")
      .replace(/Matmul (\d+×\d+)/g, "Matmul&nbsp;$1");
  const labels = {
    preprocess: "Input",
    postprocess: "Output",
    fusion: "Fuse",
    roundtrip: "Copies",
  };
  const duration = (us) =>
    us >= 1000 ? fmt(us / 1000, 2) + " ms" : fmt(us, us < 10 ? 2 : 0) + " µs";
  const bytes = (n) => (n >= 1048576 ? fmt(n / 1048576, 1) + " MiB" : fmt(n / 1024, 1) + " KiB");
  function metric(item) {
    const m = item.measurements;
    if (!m) return "";
    if (m.repeats) return (m.lower_bound ? "≥ " : "") + count(m.repeats) + " repeats";
    if (m.bytes) return bytes(m.bytes);
    const us = m.cpu_us_per_call ?? m.copy_us_per_call;
    return Number.isFinite(us) ? duration(us) : "";
  }
  function evidence(item) {
    const m = item.measurements;
    if (m?.repeats)
      return words(
        `Stream ${m.lane ?? m.stream} · ${duration(m.total_us)} in kernels · ${duration(m.gap_us)} between launches`,
      );
    if (m?.bytes)
      return words(
        `${count(m.events)} ${item.operations.join(" → ")} transfers · ${bytes(m.bytes / m.events)} on average`,
      );
    if (m?.cpu_us_per_call) return "CPU · " + item.operations.map(words).join(" → ");
    return words(item.evidence);
  }
  function row(item) {
    const fusion = item.kind === "fusion";
    const name = fusion ? item.operations.map(words).join(" → ") : words(item.title);

    return `<details class="idea">
      <summary><span>${esc(labels[item.kind])}</span><strong>${name}</strong>
        <b>${metric(item)}</b><svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true"><path d="M4 2.5 9 7l-5 4.5" stroke="currentColor" fill="none" stroke-width="1.5"/></svg>
      </summary>
      <div><p>${evidence(item)}</p><p>${words(item.change)}</p>
      <p><b>Verify</b> ${words(item.verify)}</p></div></details>`;
  }
  return `<div class="pipeline">
    <h2>${model ? "Baseline time per call" : "Pipeline experiments"}</h2>
    ${items.map(row).join("")}</div>`;
}
