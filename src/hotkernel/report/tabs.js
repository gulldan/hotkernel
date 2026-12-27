const kinds = __HOTKERNEL_KINDS__;
const titles = runs.map((r, i) => {
  switch (kinds[i]) {
    case "search": return searchTitle(r);
    case "model": return modelName(r);
    case "verify": return "Run comparison";
    case "profile": return "CPU profile";
  }
});
const uniqueTitles = titles.map((title, index) => {
  if (titles.indexOf(title) === titles.lastIndexOf(title)) return title;
  const n = titles.slice(0, index + 1).filter((t) => t === title).length;
  return title + " · Run " + n;
});
const tabs = byId("tabs"), picker = byId("picker");
let resizeChart;
function show(index) {
  const r = runs[index];
  resizeChart = null;
  [...tabs.querySelectorAll("button")].forEach((btn, i) => btn.setAttribute("aria-pressed", i === index));
  picker.selectedIndex = index;
  byId("host").textContent = r.device?.name || r.cpu?.model || (r.core != null ? "CPU " + r.core : "");
  byId("active-title").textContent = uniqueTitles[index];
  byId("meta").textContent = kinds[index] === "model" ?
    [r.torch && "PyTorch " + r.torch, r.cuda && "CUDA " + r.cuda, Number.isFinite(r.peak_allocated_mib) && fmt(r.peak_allocated_mib) + " MiB peak allocation"].filter(Boolean).join(" · ") : "";
  document.title = uniqueTitles[index] + " | HotKernel";
  const dashboard = byId("dashboard");
  switch (kinds[index]) {
    case "model": showModel(r, index); break;
    case "search": showSearch(r); break;
    case "profile":
    case "verify":
      dashboard.innerHTML = kinds[index] === "profile" ? cpuProfileView(r) : cpuVerifyView(r);
      bindCpuComparison(r);
      break;
  }
}
if (runs.length > 1) {
  const icons = {
    model: "M2 12h5l3-9 4 18 3-9h5",
    search: "M4 5h16v14H4zM8 2v3m8-3v3M8 19v3m8-3v3M1 9h3m-3 6h3m16-6h3m-3 6h3M9 9h6v6H9z",
    verify: "M3 7h17l-4-4m5 14H4l4 4",
    profile: "M3 20v-6m6 6V5m6 15v-9m6 9V2",
  };
  picker.hidden = false;
  document.body.classList.add("multi");
  uniqueTitles.forEach((title, index) => {
    const group = (i) => kinds[i] === "model" ? "GPU" : "CPU";
    if (index === 0 || group(index) !== group(index-1)) {
      const label = document.createElement("div");
      label.textContent = group(index) + " measurements";
      tabs.append(label);
    }
    const button = document.createElement("button");
    button.innerHTML = `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" aria-hidden="true"
      stroke="currentColor" stroke-width="1.7" stroke-linejoin="round" stroke-linecap="round"><path d="${icons[kinds[index]]}"/></svg>`;
    button.append(title);
    button.onclick = () => { show(index); window.scrollTo(0, 0); };
    tabs.append(button);
    picker.add(new Option(button.textContent, index));
  });
  picker.onchange = () => show(picker.selectedIndex);
}
window.addEventListener("resize", () => resizeChart?.());
window.addEventListener("beforeprint", () => resizeChart?.());
window.addEventListener("afterprint", () => resizeChart?.());
byId("print").onclick = () => window.print();
show(0);
