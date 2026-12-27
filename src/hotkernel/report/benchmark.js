function showBenchmark(r) {
  const root = byId("dashboard");
  if (!r.correct) {
    root.innerHTML = lead(esc(r.headline), "Resolve the output mismatch before comparing timings.");
    return;
  }
  const [lo, hi] = r.speedup_ci95;
  const headline =
    r.verdict === "faster"
      ? `CUDA Graph replay was <em>${fmt(r.speedup, 2)}× faster</em>`
      : esc(r.headline);
  const scope = `<b>${r.shape.map(count).join(" × ")}</b> input · <b>${r.checks}</b> output checks passed`;
  const max = Math.max(...r.pairs.flatMap((pair) => [pair.eager_us, pair.graph_us]));
  const top = Math.ceil(max / 10) * 10;
  const position = (x) => (100 * x) / top;
  const us = (x) => fmt(x, 2) + "&nbsp;µs";
  const rows = [
    ["Eager", r.eager_p50_us],
    ["Replay", r.graph_p50_us],
  ];
  const bars = rows
    .map(
      ([label, n]) => `
    <div><span>${label}</span><div><i style="width:${position(n)}%"></i></div><b>${us(n)}</b></div>`,
    )
    .join("");
  const pairs = r.pairs
    .map(
      ({ eager_us: a, graph_us: b }, i) => `
    <button type="button" aria-label="Pair ${i + 1}, eager ${us(a)}, replay ${us(b)}" style="--a:${position(a)}%;--b:${position(b)}%">
      <i></i><span>${i + 1}</span></button>`,
    )
    .join("");
  root.innerHTML = `<div class="bench">${lead(headline, scope)}
    <section><div class="chart-title"><h2>Median step time</h2><span>Lower is better</span></div>
    <div class="bench-bars">${bars}</div>
    <p><span>Median ratio across ${r.pairs_count} pairs <b>${fmt(r.speedup, 2)}×</b></span><span>95% interval <b>${fmt(lo, 2)}–${fmt(hi, 2)}×</b></span></p></section>
    <section><div class="chart-title"><h2>Paired runs</h2><span>${count(r.steps_per_sample)} steps per run</span></div>
      <div id="bench-readout" aria-live="polite"></div>
      <div class="bench-plot"><div class="bench-axis">${[top, top / 2, 0].map((x) => `<span>${fmt(x, 0)} µs</span>`).join("")}</div>
      <div id="bench-pairs">${pairs}</div></div>
    </section>
    ${r.caveats.length ? detail("How this was measured", r.caveats.map((c) => `<p>${esc(c)}</p>`).join("")) : ""}</div>`;
  const buttons = [...byId("bench-pairs").children];
  function select(i) {
    const { eager_us: a, graph_us: b } = r.pairs[i];
    buttons.forEach((button, j) => {
      button.tabIndex = i === j ? 0 : -1;
      button.setAttribute("aria-pressed", i === j);
    });
    byId("bench-readout").innerHTML =
      `<span>Pair ${i + 1}</span><b>Eager ${us(a)}</b><b>Replay ${us(b)}</b><span>${fmt(a / b, 2)}×</span>`;
  }
  buttons.forEach((button, i) => {
    button.onfocus = button.onclick = () => select(i);
    button.onpointerenter = (e) => {
      if (e.pointerType === "mouse" && !byId("bench-pairs").contains(document.activeElement))
        select(i);
    };
    button.onkeydown = (e) => {
      const next = { ArrowRight: i + 1, ArrowLeft: i - 1, Home: 0, End: buttons.length - 1 }[e.key];
      if (!Number.isInteger(next)) return;
      e.preventDefault();
      buttons[Math.max(0, Math.min(next, buttons.length - 1))].focus();
    };
  });
  select(0);
}
