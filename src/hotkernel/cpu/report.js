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
const colors = ["#157561", "#4162a2", "#b15b28", "#8260a4", "#627c46", "#517888", "#97455c", "#717971"];
const statusNames = {
  confirmed: "Прирост подтверждён",
  unconfirmed: "Прирост не подтверждён",
  rejected: "Вариант отклонён",
  error: "Проверка прервана",
  running: "Поиск идёт",
};
const phaseNames = {
  control: "Сравниваем исходный вариант с самим собой",
  screen: "Проверяем варианты",
  repeat: "Повторяем лучшие",
  confirm: "Проверяем на других данных",
  audit: "Сверяем контрольный набор",
  diagnose: "Разбираем время по этапам",
};
const tone = (r) => (r.status === "confirmed" ? "yes" : r.status === "running" ? "" : "no");
const sample = (p, key) => esc(p[key + "_label"] || p[key]);
function label(p, params = {}) {
  return Object.entries(params)
    .map(([k, v]) => esc(p.labels?.[v] ?? k + "=" + v))
    .join(" · ");
}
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
function overview(r) {
  const p = r.plan,
    traces = r.checks;
  const mid = (side) => traces.map((c) => c[side]?.median_ms).sort((a, b) => a - b)[1];
  const running = r.status === "running";
  return `<section class="intro"><div><h1>${esc(p.name)}</h1><p>${esc(p.description || p.command)}</p>
    <small>${esc(p.hardware || "CPU " + r.cpu?.core)} · ${sample(p, "holdout")}</small></div>
    <div><div class="metric">${r.speedup ? `<strong>${scale(r.speedup)}</strong>` : ""}
    <span class="tag ${tone(r)}">${esc(statusNames[r.status])}</span></div>
    ${r.speedup ? bars(mid("baseline"), mid("candidate")) : ""}
    ${r.selected ? `<p>${label(p, r.selected)}${r.speedup ? " · " + delta(r.speedup) + " времени" : ""}</p>` : ""}
    ${
      running
        ? `<p>${esc(phaseNames[r.phase])} · ${r.trials.length} из ${Number(p.budget)} вариантов</p>
       <progress class="progress" value="${r.trials.length}" max="${Number(p.budget)}"></progress><small>Обновите страницу, чтобы увидеть следующие замеры.</small>`
        : ""
    }
    ${r.error ? `<p class="notice">${esc(r.error)}</p>` : ""}
    ${r.status === "rejected" ? `<p class="notice">${esc(r.audit?.reason || traces.at(-1)?.reason || traces.at(-1)?.error || "Не удалось сверить результат.")}</p>` : ""}
    </div></section>`;
}

const stageNames = {
  read_ms: "Чтение данных",
  open_ms: "Открытие файлов",
  parse_ms: "Разбор строк",
  infer_ms: "Обработка",
  write_ms: "Запись результата",
  release_ms: "Освобождение памяти",
  decode_ms: "Декодирование",
  model_ms: "Работа модели",
  utf8_ms: "Преобразование текста",
  transfer_ms: "Передача данных",
  DynamicQuantizeMatMul: "Умножение матриц INT8",
  STFT: "Расчёт спектра звука",
  Gather: "Выборка элементов",
  Mul: "Умножение",
  Add: "Сложение",
  Transpose: "Перестановка осей",
  Where: "Выбор по условию",
};
const hints = {
  read_ms:
    "Сравните чтение блоками и проверку кодировки сразу для групп байтов. Повторите опыт с холодным файловым кешем.",
  open_ms: "Сравните один длинный процесс с повторным открытием файлов для каждого короткого запроса.",
  parse_ms:
    "Попробуйте искать все разделители за один проход. Проверьте пустые строки и последнюю строку без перевода.",
  infer_ms:
    "Сравните поэлементную обработку с групповой. Отдельно измерьте число повторных обращений к одним и тем же данным.",
  write_ms: "Проверьте буферизацию записи. При сравнении оставьте весь вывод, включая переводы строк.",
  release_ms: "Сравните повторное использование рабочих буферов с выделением памяти на каждый запрос.",
  decode_ms:
    "Сравните декодирование в переиспользуемый буфер и обычное. Сверьте все отсчёты звукового сигнала.",
  model_ms:
    "Откройте профиль операций модели. Сравните работу со спектром и матричные операции на одинаковой длине записи.",
  utf8_ms:
    "Проверьте, сколько раз копируется текст ответа. Меняйте преобразование только после проверки точного совпадения строк.",
  transfer_ms:
    "Сравните один и несколько запросов на соединение. При росте нагрузки измерьте время ожидания в очереди.",
  STFT: "Проверьте деление сигнала на блоки с тем же окном. Даже малые расхождения могут поменять слова в ответе.",
  DynamicQuantizeMatMul:
    "Сгруппируйте записи по длине и проверьте, как меняется время матричных операций. Фиксируйте число ядер и сверяйте все тексты.",
};
function chartData(r, side) {
  const analysis = r.analysis || {};
  if (side === "operations") return analysis.operations.map((o) => ({ key: o.name, ms: o.ms }));
  return Object.entries(r.diagnostics?.[side]?.stages || {})
    .filter(([k, v]) => k.endsWith("_ms") && Number.isFinite(v) && v >= 0)
    .map(([key, ms]) => ({ key, ms }));
}
const stageName = (r, key) =>
  r.analysis?.labels?.[key] || r.plan.stage_labels?.[key] || stageNames[key] || key.replace(/_ms$/, "");
const focusSide = (r) => (r.status === "confirmed" ? "candidate" : "baseline");
function findings(r) {
  if (r.status !== "confirmed" && r.status !== "unconfirmed") return "";
  const side = focusSide(r);
  const stages = chartData(r, side).sort((a, b) => b.ms - a.ms);
  const total = stages.reduce((sum, row) => sum + row.ms, 0);
  const perf = r.diagnostics?.[side]?.perf;
  const spot = perf?.hotspots?.[0];
  const facts = [];
  let step = "Измерьте этапы по отдельности или соберите профиль команды с помощью perf.";
  if (spot && Number.isFinite(spot.cycles_pct) && spot.cycles_pct >= 0 && spot.cycles_pct <= 100) {
    const symbol = String(spot.symbol ?? "").trim();
    const unknown = !symbol || symbol === "??" || symbol === "[unknown]" || /^0x/i.test(symbol);
    const location = unknown ? "адрес без имени функции" : `<code>${esc(symbol)}</code>`;
    facts.push(`На ${location} пришлось ${pct(spot.cycles_pct)} тактов пользовательского кода.`);
    if (Number.isSafeInteger(perf.samples) && perf.samples > 0)
      facts.push(`Размер выборки perf — ${fmt(perf.samples, 0)}.`);
    step = unknown
      ? "Сохраните имена функций при сборке и повторите профилирование."
      : "Проверьте эту функцию на повторные вычисления и измерьте изменение на всей команде.";
    if (perf.samples === 1) {
      facts.push("Одного наблюдения недостаточно для вывода.");
      step = "Повторите профилирование на более длительной нагрузке.";
    }
    if (perf.error) step = "Проверьте ошибку второго запуска под perf stat.";
  }
  if (total > 0 && Number.isFinite(total)) {
    const { key, ms } = stages[0];
    facts.unshift(
      `Самый долгий этап — <strong>«${esc(stageName(r, key))}»</strong>, ${time(ms)} (${pct((100 * ms) / total)} суммарного времени измеренных этапов).`,
    );
    step = "Разбейте этот этап на части и измерьте, какая из них занимает больше всего времени.";
  }
  const heading = side === "candidate" ? "Профиль кандидата" : "Оставьте исходный вариант";
  return `<section class="findings"><h2>${heading}</h2>
    <p>${facts.join(" ") || "Данных для поиска узкого места пока нет."}</p>
    <p class="muted">${step}</p></section>`;
}
function graph(r) {
  const sides = ["baseline", "candidate", "operations"]
    .filter((s) => s !== "operations" || r.analysis?.operations?.length)
    .filter((s) => chartData(r, s).some((row) => row.ms > 0));
  if (!sides.length) return "";
  const names = { baseline: "Исходный", candidate: "Кандидат", operations: "Внутри модели" };
  return `<section class="card diag"><div>
    <div class="graphHead"><div class="between"><h2>Куда уходит время</h2>
      <div class="toggle">${sides.map((s) => `<button data-side="${s}">${names[s]}</button>`).join("")}</div></div>
      <p class="small graphNote" id="scope"></p></div>
    <div class="flow" id="flow" aria-hidden="true"></div><div class="legend" id="legend"></div>
    <p class="small graphNote">Выберите этап, чтобы увидеть подсказку и оценить возможную экономию.</p>
    </div><div class="advice"><span class="eyebrow">Что проверить</span>
    <h3 id="title"></h3><p id="shift" class="change" hidden></p><p id="hint"></p>
    <div class="whatif"><label for="factor">Ускорение этапа · <b id="multiple"></b>×</label>
    <input type="range" min="1" max="5" step="0.1" value="2" id="factor">
    <div class="effect" aria-live="polite"><strong id="effect"></strong><span id="saved"></span></div>
    <small>Оценка при неизменном времени остальных этапов. Это прогноз.</small></div>
    </div></section>`;
}

function renderGraph(r) {
  const controls = [...document.querySelectorAll("[data-side]")];
  if (!controls.length) return;
  const extra = r.analysis || {};
  const field = byId("factor");
  let key;
  function draw(side) {
    controls.forEach((btn) => btn.setAttribute("aria-pressed", btn.dataset.side === side));
    const items = chartData(r, side).sort((a, b) => b.ms - a.ms);
    const total = items.reduce((a, b) => a + b.ms, 0);
    if (items.length > 8) {
      items.push({ key: "Прочие", ms: items.splice(7).reduce((a, b) => a + b.ms, 0) });
    }
    const isOps = side === "operations";
    const scope = isOps ? extra.profile_label : extra.stage_label;
    byId("scope").textContent =
      (scope || "Отдельный замер на проверочных данных. Сумма этапов") + " · " + time(total);
    const share = (i) => (100 * items[i].ms) / total;
    byId("flow").innerHTML = items
      .map(
        (row, i) =>
          `<div style="background:${colors[i]};width:${share(i)}%">${share(i) > 25 ? pct(share(i)) : ""}</div>`,
      )
      .join("");
    byId("legend").innerHTML = items
      .map(
        (row, i) => `<button>
      <span class="dot" style="background:${colors[i]}"></span><span class="name">${esc(stageName(r, row.key))}</span>
      <small>${time(row.ms)}</small><b>${pct(share(i))}</b></button>`,
      )
      .join("");
    const buttons = [...byId("legend").children];
    function select(i) {
      key = items[i].key;
      buttons.forEach((b, j) => b.setAttribute("aria-pressed", i === j));
      byId("title").textContent = stageName(r, key) + " · " + pct(share(i));
      const a = r.diagnostics?.baseline?.stages?.[key],
        b = r.diagnostics?.candidate?.stages?.[key];
      byId("shift").hidden = isOps || !Number.isFinite(a) || !Number.isFinite(b);
      byId("shift").textContent = "Исходный → кандидат · " + time(a) + " → " + time(b);
      byId("hint").textContent =
        extra.tips?.[key] ||
        r.plan.tips?.[key] ||
        hints[key] ||
        "Разбейте этап на части и замерьте самую долгую. Сравните варианты на том же входе, затем проверьте совпадение полного вывода.";
      field.oninput = () => {
        const x = Number(field.value);
        const saved = items[i].ms * (1 - 1 / x);
        byId("multiple").textContent = fmt(x);
        byId("effect").textContent = "−" + pct((100 * saved) / total);
        byId("saved").textContent = time(saved) + (isOps ? " от суммы операций" : " от суммы этапов");
      };
      field.oninput();
    }
    buttons.forEach((b, i) => (b.onclick = () => select(i)));
    [...byId("flow").children].forEach((b, i) => (b.onclick = () => select(i)));
    select(
      Math.max(
        0,
        items.findIndex((x) => x.key === key),
      ),
    );
  }
  controls.forEach((b) => (b.onclick = () => draw(b.dataset.side)));
  draw((controls.find((btn) => btn.dataset.side === focusSide(r)) || controls[0]).dataset.side);
}
function diagnosticNotes(r) {
  if (r.status !== "confirmed" && r.status !== "unconfirmed") return "";
  const notes = new Set();
  for (const side of ["baseline", "candidate"]) {
    const d = r.diagnostics?.[side];
    if (d?.perf?.error) notes.add("perf · " + d.perf.error);
    if (d?.stages?.error) notes.add("Этапы · " + d.stages.error);
  }
  if (r.plan.stages && !chartData(r, "baseline").some((row) => row.ms > 0))
    notes.add("В исходном варианте не найдено этапов с положительной длительностью.");
  if (!r.plan.stages)
    notes.add(
      "Чтобы увидеть время по этапам, включите stages в плане. При HK_STAGES=1 программа должна записывать в stderr длительности этапов в миллисекундах.",
    );
  if (!notes.size) return "";
  return `<section class="card"><h2>Как уточнить профиль</h2>
    ${
      notes.size > 0 && (!r.plan.stages || !chartData(r, "baseline").length)
        ? '<p class="graphNote">Выведите одну строку JSON с непересекающимися этапами, например <code>{"read_ms":8,"compute_ms":52}</code>.</p>'
        : ""
    }
    ${Array.from(notes, (n) => `<p class="notice small">${esc(n)}</p>`).join("")}</section>`;
}

function hotspots(r) {
  const blocks = ["baseline", "candidate"]
    .map((side, i) => {
      const perf = r.diagnostics?.[side]?.perf;
      if (!perf?.hotspots?.length) return "";
      return `<div><h3>${i ? "Кандидат" : "Исходный"}</h3>${perf.hotspots
        .slice(0, 6)
        .map(
          (h) => `
      <div class="spot"><span class="name" title="${esc(h.symbol)}">${esc(h.symbol)}</span>
        <b>${pct(h.cycles_pct)}</b></div>
      <div class="rail"><i class="bar ${i ? "after" : ""}" style="width:${Number(h.cycles_pct)}%"></i></div>`,
        )
        .join("")}</div>`;
    })
    .join("");
  if (!blocks) return "";
  return `<section class="card"><h2>Какие функции загружают CPU</h2>
    <p class="small graphNote">Доля тактов по выборке perf. Эти проценты нельзя складывать со временем этапов. Начните с первой функции и проверьте, как часто она вызывается.</p>
    <div class="detailgrid">${blocks}</div></section>`;
}
function groupComparison(groups) {
  if (!groups?.rows?.length) return "";
  const max = Math.max(...groups.rows.map((g) => Math.max(g.before_ms, g.after_ms)));
  if (!(max > 0)) return "";
  return `<h3 class="additional">${esc(groups.title)}</h3>
    <p class="small graphNote">${esc(groups.note)}</p>
    <div class="groups">${groups.rows
      .map(
        (g) => `
      <div><p>${esc(g.label)} · ${Number(g.count)} <b>${delta(g.before_ms / g.after_ms)}</b></p>
        ${bars(g.before_ms, g.after_ms, max)}</div>`,
      )
      .join("")}</div>`;
}
function auditBlock(r) {
  const a = r.audit,
    extra = r.analysis || {};
  if (!a && !extra.advice) return "";
  const rows =
    a?.verdict === "matched"
      ? [
          ["Команда · исходная", time(a.baseline?.median_ms)],
          ["Команда · кандидат", time(a.candidate?.median_ms)],
          ["Отношение времени", scale(a.speedup)],
          ["Изменение времени", delta(a.speedup)],
          ...(extra.metrics || []).map((m) => [m.label, m.value]),
        ]
      : [];
  return `<section class="card">
    <div class="between"><h2>${a ? "Контрольный запуск · " + sample(r.plan, "audit") : "Рекомендация"}</h2>
    ${a ? (a.verdict === "matched" ? '<span class="tag yes">Вывод совпал</span>' : '<span class="tag no">Сверка не пройдена</span>') : ""}</div>
    ${
      rows.length
        ? `<div class="evidence">${rows.map(([k, v]) => `<div><p>${esc(k)}</p><strong>${esc(v)}</strong></div>`).join("")}</div>
    <p class="correctness">Порядок запусков — исходный, кандидат, кандидат, исходный. Оценка по двум парам ориентировочная. ${esc(extra.note)}</p>`
        : ""
    }
    ${groupComparison(extra.groups)}
    ${extra.advice ? `<p class="hint">${esc(extra.advice)}</p>` : ""}</section>`;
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
function alternatives(r) {
  if (!r.trials.length) return "";
  const rows = [...r.trials].sort((a, b) => (b.screen?.speedup || 0) - (a.screen?.speedup || 0));
  const diffs = rows.map((row) => (row.screen?.speedup ? 1 - 1 / row.screen.speedup : 0));
  const max = Math.max(0.01, ...diffs.map(Math.abs));
  return `<section class="card"><div class="between"><h2>Что проверил поиск</h2>
    <small>${sample(r.plan, "screen")} · ${rows.length} из ${Number(r.plan.budget)} вариантов</small></div>
    <p class="small graphNote">Первый отбор · до шести пар запусков. Вправо от центра — экономия времени. В финал попадает один вариант после повторного замера.</p>
    <div class="tableArea"><table><thead><tr><th>Вариант</th><th class="extra">Медленнее / быстрее</th>
    <th>Время</th><th class="extra">Первый тест</th><th>Повтор</th><th>Отбор</th></tr></thead><tbody>
    ${rows
      .map((row, i) => {
        const selected = r.selected && JSON.stringify(row.params) === JSON.stringify(r.selected);
        const diff = (diffs[i] / max) * 50;
        return `<tr class="${selected ? "selected" : ""}"><td>${label(r.plan, row.params)}${selected ? ' <span class="tag yes">Финал</span>' : ""}</td>
      <td class="extra"><div class="track"><i class="line" style="left:50%"></i>
      ${diff ? `<b class="bar" style="left:${50 + Math.min(diff, 0)}%;width:${Math.abs(diff)}%;background:${diff > 0 ? "#14836b" : "#c88145"}"></b>` : ""}</div></td>
      <td>${delta(row.screen?.speedup)}</td><td class="extra">${scale(row.screen?.speedup)}</td>
      <td>${scale(row.repeat?.speedup)}</td><td>${verdict(row.repeat || row.screen)}</td></tr>`;
      })
      .join("")}</tbody></table></div>
    <p class="small graphNote">Для выбора финалиста учитываются оба замера. Столбец «Отбор» показывает результат последнего. Выигрыш на этих данных ещё требует проверки.</p>
    </section>`;
}
function series(c, i) {
  return `
    <tr><td>Серия ${i + 1}</td><td>${time(c.baseline?.median_ms)}</td><td>${time(c.candidate?.median_ms)}</td>
    <td>${scale(c.speedup)}</td><td>${c.speedup_ci95?.map(scale).join(" — ") || "—"}</td><td>${verdict(c)}</td></tr>`;
}
function seriesTable(checks) {
  if (!checks.length) return "";
  return `<div class="tableArea"><table>
    <thead><tr><th>Проверка</th><th>Исходный</th><th>Кандидат</th><th>Отношение</th>
    <th>95 % интервал</th><th>Итог</th></tr></thead>
    <tbody>${checks.map(series).join("")}</tbody></table></div>`;
}
function supplement(extra) {
  if (!extra?.checks?.length) return "";
  return `<h3 class="additional">${esc(extra.title)}</h3>
     <p class="small graphNote">${esc(extra.comment)}</p>
     ${seriesTable(extra.checks)}`;
}
function confirmation(r) {
  if (!r.control) return "";
  const a = r.audit,
    cuts = r.checks,
    p = r.plan;
  const passed = cuts.filter((t) => t.verdict === "faster").length;
  const reason =
    r.status !== "unconfirmed"
      ? ""
      : passed < 3
        ? "Интервал хотя бы одной серии заходит в область шума или показывает замедление. Исходную настройку стоит сохранить."
        : "В контрольном запуске выигрыш не превысил 1 %. Исходную настройку стоит сохранить.";
  return `<section class="card"><div class="between"><h2>Насколько устойчив результат</h2><small>${sample(p, "holdout")} · ${Number(p.pairs)} пар в серии</small></div>
    ${seriesTable(cuts)}
    ${reason ? `<p class="hint">${reason}</p>` : ""}
    ${supplement(r.analysis?.confirmation)}
    <p class="correctness">Эталон против самого себя · ${scale(r.control.speedup)} · ${r.control.verdict === "inconclusive" ? "различий не выявлено" : "контроль не пройден"}.</p>
    <details><summary>Как проверяли и какие команды запускали</summary>
    <p>Сначала отбор на отдельном наборе и повторная проверка лучших. В финале используется один фиксированный вариант. Для каждого запуска сравниваются длина и SHA-256 всего стандартного вывода, включая прогрев.</p>
    <p>Измеряется время команды от старта до завершения. Порядок меняется в каждой паре. Вверху показаны медианы времени трёх серий и отдельно медиана парных коэффициентов серий. Из-за порядка вычисления отношение показанных времён может отличаться.</p>
    <p>В трёх исходных сериях нижняя граница 95 % интервала ускорения должна быть выше 1,01×. ${p.audit ? "Коэффициент двух дополнительных пар также должен превышать 1,01×." : ""}</p>
    <pre>${esc(JSON.stringify({ command: p.command, parameters: p.parameters, inputs: [p.screen, p.holdout, p.audit].filter(Boolean), selected: r.selected, commands: cuts[0]?.cmds, output: cuts[0]?.output, audit: a?.output }, null, 2))}</pre>
    </details></section>`;
}
function show(index) {
  const r = runs[index];
  document
    .querySelectorAll("#tabs button")
    .forEach((btn, i) => btn.setAttribute("aria-pressed", i === index));
  byId("host").textContent = r.cpu?.model || "";
  byId("date").textContent =
    (r.started || "").slice(0, 10) + " · Поиск занял " + fmt(r.elapsed_s) + " с";
  byId("dashboard").innerHTML =
    overview(r) +
    findings(r) +
    graph(r) +
    auditBlock(r) +
    alternatives(r) +
    confirmation(r) +
    hotspots(r) +
    diagnosticNotes(r);
  renderGraph(r);
}
if (runs.length > 1) {
  byId("tabs").innerHTML = runs
    .map((r) => `<button><i class="dot ${tone(r)}"></i>${esc(r.analysis?.tab || r.plan.name)}</button>`)
    .join("");
  [...byId("tabs").children].forEach((btn, i) => (btn.onclick = () => show(i)));
}
byId("print").onclick = () => window.print();
show(0);
