const kinds = __HOTKERNEL_KINDS__;
const titles = runs.map((r, i) => {
  switch (kinds[i]) {
    case "retrieval":
      if (r.reader_margin != null) return "Early exit · " + r.concurrency + " active";
      return r.concurrency === 1 ? "QA · Single request" : "QA · " + r.concurrency + " active";
    case "serving":
      if (r.experiment === "analysis") {
        if (!r.trials.length) return "Prefix estimate";
        if (r.replay === "invariant") return "Batch invariance";
        if (r.replay === "fixed") return "Fixed groups";
        if (r.replay === "continuous") return "Continuous";
        return "Trace comparison";
      }
      if (r.experiment === "prefix") return "Prefix test · " + r.requests;
      if (r.experiment === "scheduler") return "Prefill budgets";
      if (r.experiment === "decode") return "Decode search";
      if (r.experiment === "nvfp4") return "FP8 vs NVFP4";
      if (r.experiment === "adaptive") return "Adaptive vLLM";
      if (r.experiment === "nsight") return "CUDA tuning";
      if (r.experiment === "control")
        return "Repeatability · " + (r.trials[0].engine === "sglang" ? "SGLang" : "vLLM");
      if (r.replay === "invariant")
        return (r.trials[0].engine === "sglang" ? "SGLang" : "vLLM") + " tuning";
      return "LLM serving";
    case "optimization":
      if (typeof r.workload === "string" && r.workload) return r.workload;
      if (r.precisions?.length === 1 && typeof r.precisions[0] === "string")
        return precisionLabel(r.precisions[0]) + " only";
      return "Model optimization";
    case "benchmark":
      return "Graph replay";
    case "nsight":
      return r.tool === "nsys" ? "Nsight Systems" : "Nsight Compute";
    case "search":
      return searchTitle(r);
    case "model":
      return modelName(r);
    case "verify":
      return "Run comparison";
    case "profile":
      return "CPU profile";
    default:
      throw new Error(`Unknown measurement type: ${kinds[i]}`);
  }
});
const uniqueTitles = titles.map((title, index) => {
  if (titles.indexOf(title) === titles.lastIndexOf(title)) return title;
  if (kinds[index] === "nsight") {
    const stem = (r) => nsFile(r.source).replace(/\.(sqlite|nsys-rep|ncu-repz?|json|csv)$/i, "");
    const label = stem(runs[index]);
    const unique = runs.filter((r, i) => titles[i] === title && stem(r) === label).length === 1;
    if (unique && label && label.length <= 16) {
      const tool = runs[index].tool === "nsys" ? "Systems" : "Compute";
      return label.toLowerCase() === tool.toLowerCase() ? title : tool + " · " + label;
    }
  }
  const n = titles.slice(0, index + 1).filter((t) => t === title).length;
  if (kinds[index] === "serving" && runs[index].experiment === "control") {
    const engine = runs[index].trials[0].engine === "sglang" ? "SGLang" : "vLLM";
    return engine + " control " + n;
  }
  return (kinds[index] === "optimization" ? "Optimization" : title) + " · Run " + n;
});
const tabs = byId("tabs"),
  picker = byId("picker");
let resizeChart;
function show(index) {
  const r = runs[index];
  resizeChart = null;
  markSelection(tabs.querySelectorAll("button"), index);
  picker.selectedIndex = index;
  byId("host").textContent =
    kinds[index] === "nsight"
      ? nsFile(r.source)
      : kinds[index] === "benchmark"
        ? r.device
        : ["serving", "retrieval"].includes(kinds[index])
          ? r.gpu || "Offline analysis"
          : r.device?.name || r.cpu?.model || (r.core != null ? "CPU " + r.core : "");
  byId("active-title").textContent = uniqueTitles[index];
  document.title = uniqueTitles[index] + " | HotKernel";
  const dashboard = byId("dashboard");
  switch (kinds[index]) {
    case "retrieval":
      showRetrieval(r);
      break;
    case "serving":
      showServing(r, index);
      break;
    case "optimization":
      showOptimization(r);
      break;
    case "benchmark":
      showBenchmark(r);
      break;
    case "nsight":
      showNsight(r);
      break;
    case "model":
      showModel(r, index);
      break;
    case "search":
      showSearch(r);
      break;
    case "profile":
    case "verify":
      dashboard.innerHTML = kinds[index] === "profile" ? cpuProfileView(r) : cpuVerifyView(r);
      bindCpuComparison(r);
      break;
  }
}
if (runs.length > 1) {
  const icons = {
    retrieval: "M16 16l5 5M10 17a7 7 0 1 1 0-14 7 7 0 0 1 0 14Z",
    serving: "M3 4h18v6H3zM3 14h18v6H3zM6 7h2M6 17h2",
    optimization: "M3 6h18M3 12h12M3 18h7M15 17l2 2 5-6",
    benchmark: "M4 5h15v14H4zM8 15v-4m4 4V8m4 7v-2",
    nsight: "M2 4h11v4H2zM9 11h13v4H9zM3 18h6v3H3z",
    model: "M2 12h5l3-9 4 18 3-9h5",
    search: "M4 5h16v14H4zM8 2v3m8-3v3M8 19v3m8-3v3M1 9h3m-3 6h3m16-6h3m-3 6h3M9 9h6v6H9z",
    verify: "M3 7h17l-4-4m5 14H4l4 4",
    profile: "M3 20v-6m6 6V5m6 15v-9m6 9V2",
  };
  picker.hidden = false;
  document.body.classList.add("multi");
  uniqueTitles.forEach((title, index) => {
    const group = (i) =>
      ["serving", "retrieval"].includes(kinds[i])
        ? "LLM"
        : ["model", "optimization", "nsight", "benchmark"].includes(kinds[i])
          ? "GPU"
          : "CPU";
    if (index === 0 || group(index) !== group(index - 1)) {
      const label = document.createElement("div");
      label.textContent = group(index) + " measurements";
      tabs.append(label);
    }
    const button = document.createElement("button");
    button.innerHTML = `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" aria-hidden="true"
      stroke="currentColor" stroke-width="1.7" stroke-linejoin="round" stroke-linecap="round"><path d="${icons[kinds[index]]}"/></svg>`;
    button.append(title);
    button.onclick = () => {
      show(index);
      window.scrollTo(0, 0);
    };
    tabs.append(button);
    picker.add(new Option(button.textContent, index));
  });
  picker.onchange = () => {
    show(picker.selectedIndex);
    window.scrollTo(0, 0);
  };
}
window.addEventListener("resize", () => resizeChart?.());
window.addEventListener("beforeprint", () => resizeChart?.());
window.addEventListener("afterprint", () => resizeChart?.());
byId("print").onclick = () => window.print();
show(0);
