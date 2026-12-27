function cpuCommand(argv) {
  if (!Array.isArray(argv)) return "—";
  const skip = /(^|\/)taskset$/.test(argv[0]) && argv[1] === "-c" ? 3 : 0;
  return esc(argv.slice(skip).join(" "));
}

function cpuProfileView(r) {
  const rows = Array.isArray(r.hotspots)
    ? r.hotspots.filter((h) => Number.isFinite(h?.cycles_pct) && h.cycles_pct >= 0 && h.cycles_pct <= 100)
    : [];
  const lead = rows[0];
  const unknown = !lead?.symbol || /^(?:0x|\[unknown\]$|\?\?$)/i.test(lead.symbol);
  const samples = Number.isSafeInteger(r.samples) && r.samples > 0 ? r.samples : 0;
  let step = "Проверьте, какие вычисления повторяются в первой функции. Сравните всю команду через cpu-verify.";
  if (unknown) step = "Сохраните имена функций при сборке и повторите профилирование.";
  if (samples < 2) step = "Слишком мало наблюдений. Повторите замер на более длительной нагрузке.";
  if (r.error) step = "Проверьте ошибку второго запуска под perf stat.";
  if (!lead) step = "Проверьте доступ к perf или измерьте этапы программы отдельно.";
  return `<section class="intro"><div><h1>Профиль CPU</h1>
    <p><code>${cpuCommand(r.cmd)}</code></p>
    <small>CPU ${esc(r.core)} · наблюдений perf — ${samples ? fmt(samples, 0) : "—"}</small></div>
    <div>${lead ? `<div class="metric"><strong>${pct(lead.cycles_pct)}</strong>
      <span class="tag name">${unknown ? "Адрес без имени функции" : esc(lead.symbol)}</span></div>
      <p>Доля тактов пользовательского кода в выборке perf</p>` : "<h2>Нет данных о функциях</h2>"}</div></section>
    ${lead ? `<section class="card"><h2>На какие функции уходят такты CPU</h2>
    <p class="small graphNote">Включён запуск программы. Ожидание и работа ядра ОС в выборку не входят.</p>
    ${rows.map((h, i) => `<div class="cpu-location">
      <div><code>${esc(h.symbol || "Без имени")}</code> <small>${esc(h.dso)}</small></div>
      <div class="rail"><i class="bar ${i ? "" : "after"}" style="width:${h.cycles_pct}%"></i></div>
      <b>${fmt(h.cycles_pct, 2)} %</b></div>`).join("")}</section>` : ""}
    <section class="findings"><h2>Что проверить</h2>
    ${r.error ? `<p class="no">${esc(r.error)}</p>` : ""}<p>${step}</p></section>`;
}

function cpuPairChart(r) {
  const a = r.baseline.samples_ms, b = r.candidate.samples_ms;
  if (!Array.isArray(a) || !Array.isArray(b) || !a.length || a.length !== b.length ||
      a.length > 1000 || ![...a, ...b].every((v) => Number.isFinite(v) && v > 0)) return "";
  const max = Math.max(...a, ...b);
  return `<section class="card"><div class="between"><h2>Время в каждой паре</h2>
    <div class="cpu-key"><span>Исходный</span><span>Кандидат</span></div></div>
    <p class="small graphNote">Высота столбцов от 0 до ${time(max)}. Сверху — отношение времени исходной команды ко времени кандидата.</p>
    <div class="cpu-pairs" tabindex="0" aria-label="Пары запусков по порядку">
    ${a.map((ms, i) => {
      const label = `Пара ${i + 1} · исходный ${time(ms)} · кандидат ${time(b[i])}`;
      return `<div role="img" title="${label}" aria-label="${label}">
        <b>${scale(ms / b[i])}</b><div><i style="height:${100 * ms / max}%"></i><i style="height:${100 * b[i] / max}%"></i></div>
        <small>${i + 1}</small></div>`;
    }).join("")}</div></section>`;
}

function cpuVerifyView(r) {
  const commands = `<p>Исходный · <code>${cpuCommand(r.cmds?.baseline)}</code></p>
    <p>Кандидат · <code>${cpuCommand(r.cmds?.candidate)}</code></p>`;
  const [lo, hi] = Array.isArray(r.speedup_ci95) ? r.speedup_ci95 : [];
  const a = r.baseline?.median_ms, b = r.candidate?.median_ms;
  const valid = !r.error && ["faster", "slower", "inconclusive"].includes(r.verdict)
    && Number.isSafeInteger(r.output?.bytes) && r.output.bytes > 0 && /^[0-9a-f]{64}$/i.test(r.output.sha256)
    && [a, b, lo, hi, r.speedup].every((x) => Number.isFinite(x) && x > 0)
    && lo <= r.speedup && r.speedup <= hi;
  if (!valid) {
    const reason = r.error || r.reason || "Для сравнения нужны совпадающий непустой вывод и полные замеры.";
    return `<section class="intro"><div><h1>Проверка CPU</h1>${commands}</div>
      <div><h2>Сравнение не прошло проверку</h2><p>${esc(reason)}</p></div></section>
      <p class="hint">Сохраните исходный вариант. Проверьте вывод обеих команд на одном входе.</p>`;
  }
  const win = r.verdict === "faster", loss = r.verdict === "slower";
  return `<section class="intro"><div><h1>Сравнение команд</h1>${commands}
    <small>CPU ${esc(r.cpu?.core)} · пар запусков — ${esc(r.baseline.n)} · вывод совпал, ${fmt(r.output.bytes, 0)} байт за запуск</small></div>
    <div><div class="metric"><strong>${scale(r.speedup)}</strong>
      <span class="tag ${win ? "yes" : loss ? "no" : ""}">${win ? "Кандидат быстрее" : loss ? "Кандидат медленнее" : "Различие не доказано"}</span></div>
    <p>95%-й доверительный интервал · ${scale(lo)} — ${scale(hi)}</p>
    ${bars(a, b)}<p>Медианы времени всей команды</p></div></section>
    ${cpuPairChart(r)}
    <section class="findings"><h2>${win ? "Повторите проверку ещё в двух сериях" : "Оставьте исходную команду"}</h2>
    <p>Итог — медиана отношений внутри пар. Время включает запуск, вычисления и запись вывода.</p></section>`;
}
