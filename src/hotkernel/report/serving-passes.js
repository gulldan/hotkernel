// Each point is a whole replay. The aggregate label uses the pooled measurements.
function servingPasses(parent, add, baseline, trial, metric, trialLabel) {
  const series = trial === baseline ? [baseline] : [trial, baseline];
  const { read } = metric;
  const format = (v) => (Number.isFinite(v) ? metric.format(v) : "—");
  const rounds = baseline.rounds.length;
  const values = series.map((t) => t.rounds.map(read));
  const finite = values.flat().filter(Number.isFinite);
  const keys = add(parent, "div", "", "srv-legend");
  const legend = series.map((t) => {
    const item = add(keys, "div");
    item.className = t === baseline && series.length > 1 ? "srv-reference" : "";
    add(item, "span", trialLabel(t)).title = t.name;
    return add(item, "strong");
  });
  const label = add(keys, "span", "", "srv-inspect");
  function describe(i) {
    label.textContent = i === null ? "Overall" : "Pass " + (i + 1);
    legend.forEach((tag, j) => {
      tag.textContent = format(i === null ? read(series[j].metrics) : values[j][i]);
    });
  }
  describe(null);
  if (!finite.length) {
    add(parent, "p", "No complete measurements for these passes.", "note");
    return;
  }
  const max = Math.max(...finite);
  const min = Math.min(...finite);
  const span = Math.max(max - min, max * 0.06, metric.floor);
  const decade = 10 ** Math.floor(Math.log10(span));
  const step = decade * (span >= 5 * decade ? 1 : span >= 2 * decade ? 0.5 : 0.25);
  const low = Math.max(0, Math.floor((min - span * 0.15) / step) * step);
  const high = Math.min(metric.ceiling ?? Infinity, Math.ceil((max + span * 0.15) / step) * step);
  const y = (v) => (100 * (high - v)) / (high - low);
  const x = (i) => (100 * (i + 0.5)) / rounds;
  const chart = add(parent, "div", "", "srv-plot");
  chart.setAttribute("role", "group");
  chart.setAttribute("aria-label", metric.title + " by pass");
  const ticks = add(chart, "div", "", "srv-ticks");
  ticks.setAttribute("aria-hidden", "true");
  for (const v of [high, (high + low) / 2, low])
    add(ticks, "span", format(v).replace(/\.0+(?=\s|%|$)/, ""));
  add(ticks, "small", "Pass");
  const plot = add(chart, "div", "", "srv-area");
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", "0 0 100 100");
  svg.setAttribute("preserveAspectRatio", "none");
  svg.setAttribute("aria-hidden", "true");
  plot.append(svg);
  for (const [j, line] of values.entries()) {
    const path = document.createElementNS(ns, "path");
    let d = "";
    for (const [i, v] of line.entries()) {
      if (!Number.isFinite(v)) continue;
      d += (Number.isFinite(line[i - 1]) ? "L" : "M") + x(i) + " " + y(v);
    }
    path.setAttribute("d", d);
    path.setAttribute("vector-effect", "non-scaling-stroke");
    if (j) path.classList.add("srv-reference");
    svg.prepend(path);
  }
  let pinned = null;
  const buttons = [];
  function highlight(i) {
    for (const [j, button] of buttons.entries()) {
      button.classList.toggle("inspecting", j === i);
      button.setAttribute("aria-pressed", j === pinned);
    }
    describe(i);
  }
  for (let i = 0; i < rounds; i++) {
    const button = add(plot, "button");
    buttons.push(button);
    const labels = series.map((t, j) => t.name + " " + format(values[j][i]));
    button.setAttribute("aria-label", "Pass " + (i + 1) + ", " + labels.join(", "));
    button.setAttribute("aria-pressed", "false");
    if (i % Math.ceil(rounds / 10) === 0) add(button, "span", count(i + 1));
    for (const [j, line] of values.entries()) {
      if (!Number.isFinite(line[i])) continue;
      const dot = add(button, "i", "", j ? "srv-reference" : "");
      dot.style.top = y(line[i]) + "%";
      if (series.length === 1 && rounds <= 4) {
        const text = format(line[i]).replace(/\s(?:req|tok)\/s$/, "");
        add(dot, "b", text, y(line[i]) < 20 ? "srv-below" : "");
      }
    }
    button.onpointerenter = () => highlight(i);
    button.onfocus = () => highlight(i);
    button.onblur = () => highlight(pinned);
    button.onclick = () => {
      pinned = pinned === i ? null : i;
      highlight(pinned);
    };
    button.onkeydown = (event) => {
      if (event.key === "Escape") {
        pinned = null;
        highlight(null);
      }
      if (event.key === "ArrowRight" || event.key === "ArrowLeft") {
        event.preventDefault();
        buttons[(i + (event.key === "ArrowRight" ? 1 : -1) + rounds) % rounds].focus();
      }
    };
  }
  plot.onpointerleave = () => highlight(pinned);
}
