const kinds = __HOTKERNEL_KINDS__;
const tabTitle = (r, i) => {
  switch (kinds[i]) {
    case "search": return r.analysis?.tab || r.plan.name;
    case "model": return "GPU · " + modelName(r);
    case "profile": return "CPU · Профиль";
    case "verify": return "CPU · Сравнение";
  }
};
function show(index) {
  const r = runs[index];
  const kind = kinds[index];
  document.querySelectorAll("#tabs button")
    .forEach((btn, i) => btn.setAttribute("aria-pressed", i === index));
  byId("device").textContent = kind === "model" ? "GPU" : "CPU";
  byId("host").textContent = r.device?.name || r.cpu?.model || "";
  byId("date").textContent = kind === "search" && Number.isFinite(r.elapsed_s)
    ? [(r.started || "").slice(0, 10), "Поиск занял " + fmt(r.elapsed_s) + " с"].filter(Boolean).join(" · ")
    : "";
  const dashboard = byId("dashboard");
  switch (kind) {
    case "search": showSearch(r); break;
    case "model": showModel(r, index); break;
    case "profile": dashboard.innerHTML = cpuProfileView(r); break;
    case "verify": dashboard.innerHTML = cpuVerifyView(r); break;
  }
}
if (runs.length > 1) {
  const names = runs.map(tabTitle);
  byId("tabs").innerHTML = names.map((name, i) => {
    const suffix = names.indexOf(name) === names.lastIndexOf(name) ? "" : " · " + (i + 1);
    const mark = kinds[i] === "search" ? tone(runs[i]) : "";
    return `<button><i class="dot ${mark}"></i>${esc(name)}${suffix}</button>`;
  }).join("");
  [...byId("tabs").children].forEach((btn, i) => (btn.onclick = () => show(i)));
}
byId("print").onclick = () => window.print();
show(0);
