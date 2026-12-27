"use strict";

const byId = (id) => document.getElementById(id);
const runs = JSON.parse(byId("runs").textContent);
const esc = (value) =>
  String(value ?? "").replace(
    /[&<>"']/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c],
  );
const fmt = (v, places = 1) =>
  Number.isFinite(v)
    ? v.toLocaleString("en-US", { maximumFractionDigits: places, minimumFractionDigits: places })
    : "—";
const count = (n) => fmt(n, 0);
const scale = (v) => (v > 0 ? fmt(v, 3) + "×" : "—");
const time = (v) =>
  !Number.isFinite(v)
    ? "—"
    : v >= 1000
      ? fmt(v / 1000, 3) + " s"
      : v > 0 && v < 0.1
        ? fmt(v * 1000) + " µs"
        : fmt(v, v >= 100 ? 1 : v >= 1 ? 2 : 3) + " ms";
const pct = (v) => (v > 0 && v < 0.1 ? "&lt;0.1%" : fmt(v) + "%");
const delta = (v) =>
  v > 0 ? (v > 1 ? "−" : v < 1 ? "+" : "") + pct(Math.abs(100 / v - 100)) : "—";
const median = (values) => {
  if (!values.length || !values.every(Number.isFinite)) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const i = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[i] : (sorted[i - 1] + sorted[i]) / 2;
};
const verdicts = {
  faster: "Faster",
  slower: "Slower",
  inconclusive: "Inconclusive",
  incorrect: "Output changed",
  invalid: "Invalid baseline",
  matched: "Outputs match",
};
const verdict = (
  r,
) => `<span class="${r?.verdict === "faster" ? "positive" : r?.verdict === "inconclusive" ? "" : "caution"}"
  title="${esc(r?.reason || r?.error)}">${esc(verdicts[r?.verdict] || "Failed")}</span>`;
const detail = (title, body) => `<details><summary>${esc(title)}</summary>${body}</details>`;
const lead = (headline, text) => `<div class="lead"><h1>${headline}</h1><p>${text}</p></div>`;
const facts = (rows) =>
  `<dl>${rows
    .map(([name, value]) => `<div><dt>${esc(name)}</dt><dd>${value}</dd></div>`)
    .join("")}</dl>`;
const nextStep = (text, title = "What to check next") =>
  `<div class="next"><h3>${esc(title)}</h3><p>${text}</p></div>`;
function bars(a, b, max = Math.max(a, b), names = ["Baseline", "Candidate"]) {
  if (![a, b, max].every((x) => Number.isFinite(x) && x > 0)) return "";
  return `<div class="timings">${[a, b]
    .map(
      (ms, i) => `<div>
    <span>${esc(names[i])}</span><b>${time(ms)}</b>
    <div class="track"><i class="${i === 0 ? "base" : b > a ? "loss" : ""}" style="width:${(100 * ms) / max}%"></i></div>
  </div>`,
    )
    .join("")}</div>`;
}

function markSelection(buttons, index) {
  for (const [i, button] of buttons.entries()) button.setAttribute("aria-pressed", i === index);
}

function bindRows(container, select) {
  const buttons = [...container.querySelectorAll("button")];
  buttons.forEach((button, i) => {
    button.onclick = () => {
      markSelection(buttons, i);
      select(i);
    };
  });
  buttons[0]?.click();
}

function table(headers, rows) {
  return `<div class="tableArea" tabindex="0"><table><thead><tr>
    ${headers.map((h) => `<th scope="col">${esc(h)}</th>`).join("")}
    </tr></thead><tbody>${rows
      .map((cells) => `<tr>${cells.map((v) => `<td>${v}</td>`).join("")}</tr>`)
      .join("")}</tbody></table></div>`;
}
