"use strict";

const byId = (id) => document.getElementById(id);
const runs = JSON.parse(byId("runs").textContent);
const esc = (value) =>
  String(value ?? "").replace(
    /[&<>"']/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c],
  );
const fmt = (v, places = 1) =>
  Number(v).toLocaleString("ru-RU", { maximumFractionDigits: places, minimumFractionDigits: places });
const scale = (ratio) => (ratio > 0 ? fmt(ratio, 3) + "×" : "—");
const time = (ms) =>
  !Number.isFinite(ms)
    ? "—"
    : ms >= 1000
      ? fmt(ms / 1000, 3) + " с"
      : ms > 0 && ms < 0.01
        ? "<0,01 мс"
        : fmt(ms, ms >= 100 ? 1 : 2) + " мс";
const pct = (value) => (value > 0 && value < 0.1 ? "<0,1 %" : fmt(value) + " %");
const delta = (ratio) =>
  ratio > 0 ? (ratio > 1 ? "−" : ratio < 1 ? "+" : "") + pct(Math.abs(100 / ratio - 100)) : "—";
function bars(before, after, max = Math.max(before, after)) {
  if (!(before > 0 && after > 0)) return "";
  return (
    '<div class="times">' +
    [before, after]
      .map(
        (ms, i) => `
    <span>${i ? "Кандидат" : "Исходный"}</span>
    <div class="rail"><i class="bar ${i ? (after <= before ? "after" : "slower") : ""}" style="width:${(100 * ms) / max}%"></i></div>
    <b>${time(ms)}</b>`,
      )
      .join("") +
    "</div>"
  );
}
const verdicts = {
  faster: "Быстрее",
  slower: "Медленнее",
  inconclusive: "Неясно",
  incorrect: "Вывод изменился",
  invalid: "Ошибка эталона",
};
function verdict(result) {
  const color = result?.verdict === "faster" ? "yes" : result?.verdict === "inconclusive" ? "" : "no";
  return `<span class="${color}" title="${esc(result?.reason || result?.error)}">${esc(verdicts[result?.verdict] || "Ошибка")}</span>`;
}
