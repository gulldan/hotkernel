function modelName(r) {
  const index = Array.isArray(r.cmd) ? r.cmd.indexOf("analyze") : -1;
  const script = r.script || (index >= 0 && r.cmd[index + 1]);
  if (!script) return "Модель PyTorch";
  const name = String(script).split(/[/\\]/).pop().replace(/\.py$/, "");
  return name === "swiglu_model" ? "SwiGLU" : name;
}

const gpuLabels = __HOTKERNEL_LABELS__;
const gpuMs = (v) => v > 0 && v < 0.001 ? "&lt;0,001 мс" : fmt(v, 3) + " мс";
function latencyPlot(latency) {
  const samples = latency.samples_ms;
  if (!samples?.length) return "<small>В файле нет времени отдельных вызовов.</small>";
  const max = samples.reduce((a, b) => Math.max(a, b), latency.p50_ms) || 1;
  const median = latency.p50_ms;
  const spikes = median > 0 && max >= 2 * median;
  const limit = spikes ? 2 * median : latency.p95_ms;
  const plot = samples.map((ms, i) => {
    const label = `Вызов ${i + 1} · ${gpuMs(ms)}`;
    const slow = ms > median && ms >= limit;
    return `<button aria-label="${label}" class="${slow ? "slow" : ""}">
      <i style="height:${100 * ms / max}%"></i></button>`;
  }).join("");
  return `<div class="between"><h3>Время по вызовам</h3>
    <output id="sample-time" class="small">Максимум · ${gpuMs(max)}</output></div>
    <div class="gpu-plot"><div class="gpu-series">${plot}
    <i class="midline" style="bottom:${100 * median / max}%"></i></div></div>
    <div class="between small gpu-key"><span>Медиана</span><span>${spikes ? "От 2 × медианы" : "От 95-го процентиля"}</span></div>`;
}

function gpuWarnings(state) {
  const notes = [];
  if (!Number.isInteger(state?.other_process_count)) {
    notes.push("Нет данных о других процессах на видеокарте.");
  } else if (state.other_process_count > 0) {
    notes.push(`Других процессов на GPU — ${state.other_process_count}. Для сравнения скорости повторите замер на свободной карте.`);
  }
  if (state?.throttled) notes.push("Частота GPU снижалась. Проверьте охлаждение и питание.");
  return notes.length ? `<div class="gpu-warning">${notes.join(" ")}</div>` : "";
}

function modelTrial(trial, title) {
  if (!trial) return "";
  const pair = trial.comparison;
  const valid = !trial.error && ["faster", "slower", "inconclusive"].includes(pair?.verdict)
    && Number.isFinite(pair.speedup) && pair.speedup > 0;
  const text = valid
    ? `<h3>${verdict(pair)} · ${scale(pair.speedup)}</h3>
      <p class="small">Среднее время вызова всей модели</p>
      ${bars(pair.baseline?.mean_ms, pair.candidate?.mean_ms)}`
    : `<p class="no">${esc(trial.error || pair?.reason || "Нет надёжного сравнения")}</p>`;
  return `<section class="card diag"><div><h2>${title}</h2></div><div>${text}</div></section>`;
}

const gpuViews = {
  kernels: ["Ядра GPU", "Доля суммарного времени событий CUDA. Они могут перекрываться, поэтому доля не показывает, насколько ускорится модель."],
  ops: ["PyTorch", "Время GPU с учётом вложенных операций. Строки нельзя складывать."],
  cpu_ops: ["CPU", "Собственное время операций на CPU без вложенных вызовов. Оно может совпадать по времени с работой GPU."],
  stages: ["Этапы", "Время GPU на отмеченных в коде этапах. Вложенные этапы могут пересекаться."],
};
function gpuStep(key, row) {
  if (key === "cpu_ops") return "Проверьте на временной шкале, простаивает ли GPU во время этой операции.";
  if (key === "ops") return "Измерьте эту операцию отдельно с теми же размерами входа. Затем проверьте время всей модели.";
  if (key === "stages") return "Разбейте этап на операции и повторите профиль, чтобы найти самую затратную часть.";
  if (/memcpy|memset/i.test(row.name))
    return "В Nsight Systems проверьте, ждут ли вычисления завершения работы с памятью.";
  return "В Nsight Compute сравните загрузку вычислительных блоков и пропускной способности памяти у этого ядра.";
}

function showGpuRows(profile, key) {
  const data = profile[key];
  const steps = profile.profiled_calls > 0 ? profile.profiled_calls : 1;
  const units = profile.profiled_calls > 0 ? "на вызов модели" : "за весь профиль";
  const field = key === "cpu_ops" ? "self_cpu_time_us" : "device_time_us";
  const ranked = data.filter((row) => Number.isFinite(row[field]) && row[field] >= 0)
    .sort((a, b) => b[field] - a[field]);
  const shares = key === "kernels" && ranked.every((r) => Number.isFinite(r.pct) && r.pct >= 0 && r.pct <= 100);
  const rows = ranked.map((row) => {
    const name = key === "kernels" ? row.label : row.name;
    const us = fmt(row[field] / steps, 2) + " мкс";
    const width = shares ? row.pct : 100 * row[field] / (ranked[0][field] || 1);
    return {row, name: esc(name), us, width, value: shares ? pct(row.pct) : us};
  });
  byId("gpu-note").textContent = gpuViews[key][1] + (shares ? "" : " Длительность " + units + ".");
  byId("gpu-rows").innerHTML = rows.map(({name, width, value}) =>
    `<button><span class="name">${name}</span><span class="rail">
      <i class="bar" style="width:${width}%"></i></span><b>${value}</b></button>`).join("");
  const buttons = [...byId("gpu-rows").children];
  function select(index) {
    buttons.forEach((btn, i) => btn.setAttribute("aria-pressed", i === index));
    const {row, name, us, value} = rows[index];
    const count = Number.isInteger(row.calls) ? ` · событий за профиль — ${row.calls}` : "";
    byId("gpu-focus").innerHTML = `
      <span class="eyebrow">${index === 0 ? "Основные затраты" : "Выбрано в профиле"}</span>
      <h3>${name}</h3><div class="effect"><strong>${value}</strong>
      ${shares ? "суммарного времени CUDA" : units}</div>
      <p>${us} ${units}${count}</p>
      <div class="hint">${gpuStep(key, row)}</div>
      <details><summary>Имя в профиле и параметры</summary><pre>${esc(row.name)}${row.input_shapes ? "\n" + esc(row.input_shapes) : ""}</pre></details>`;
  }
  buttons.forEach((button, i) => (button.onclick = () => select(i)));
  if (rows.length) select(0);
  else byId("gpu-focus").textContent = "В профиле нет длительностей.";
}

function showModel(r, index) {
  const {latency, profile} = r;
  profile.kernels.forEach((row, i) => {
    row.label = gpuLabels[index][i] || row.short_name || row.name || "Без имени";
  });
  const keys = Object.keys(gpuViews).filter((key) => profile[key]?.length);
  const info = [
    r.torch && "PyTorch " + r.torch, r.cuda && "CUDA " + r.cuda,
    Number.isFinite(r.peak_allocated_mib) && "Пик памяти PyTorch · " + fmt(r.peak_allocated_mib) + " МиБ",
  ].filter(Boolean).join(" · ");
  byId("dashboard").innerHTML = `
    <section class="intro gpu-intro"><div>
      <span class="eyebrow">Модель целиком · замеров — ${fmt(latency.n, 0)}</span>
      <h1>${esc(modelName(r))}</h1>
      <div class="gpu-stats"><div><strong>${gpuMs(latency.p50_ms)}</strong><small>Медиана</small></div>
      <div><strong>${gpuMs(latency.p95_ms)}</strong><small>95-й процентиль</small></div></div>
      <small>${esc(info)}</small>
    </div><div>${latencyPlot(latency)}</div></section>
    ${gpuWarnings(r.gpu_state)}
    ${modelTrial(r.candidate, "Изменённая модель") + modelTrial(r.compile, "torch.compile")}
    ${!profile.kernels.length ? '<p class="findings">Нет замеров ядер CUDA. Проверьте, что модель запущена на GPU и профилировщик имеет доступ к CUPTI.</p>' : ""}
    ${keys.length ? `<section class="card diag"><div>
      <div class="between"><h2>Куда уходит время</h2>
      <div class="toggle" id="gpu-controls">${keys.map((key) => `<button>${gpuViews[key][0]}</button>`).join("")}</div></div>
      <p class="small graphNote" id="gpu-note"></p>
      <div id="gpu-rows"></div>
      <small>Выберите строку, чтобы увидеть подробности.</small>
    </div><div class="advice" id="gpu-focus" aria-live="polite"></div></section>` : ""}`;
  document.querySelectorAll(".gpu-series button").forEach((button) => {
    const inspect = () => (byId("sample-time").textContent = button.getAttribute("aria-label"));
    button.onfocus = button.onpointerenter = button.onclick = inspect;
  });
  const controls = [...document.querySelectorAll("#gpu-controls button")];
  controls.forEach((btn, index) => (btn.onclick = () => {
    controls.forEach((item) => item.setAttribute("aria-pressed", item === btn));
    showGpuRows(profile, keys[index]);
  }));
  controls[0]?.click();
}
