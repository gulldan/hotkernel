"""Russian terminal views for live measurements and their local replays."""

from __future__ import annotations

import math
from typing import Any

from hotkernel.report.labels import kernel_label

Result = dict[str, Any]
_VERDICTS = {
    "faster": "Быстрее",
    "slower": "Медленнее",
    "inconclusive": "Разница не доказана",
    "incorrect": "Результаты различаются",
    "invalid": "Сравнение недостоверно",
    "confirmed": "Ускорение подтверждено",
    "unconfirmed": "Ускорение не подтверждено",
    "rejected": "Вариант отклонён",
    "running": "Поиск идёт",
    "error": "Проверка прервана",
}
_WIDTH = 14
_NAME_LIMIT = 52
_TIMES = "\N{MULTIPLICATION SIGN}"
_DASH = "\N{EN DASH}"


def _num(value: float) -> str:
    return f"{value:.4g}".replace(".", ",")


def _bar(fraction: float) -> str:
    if not math.isfinite(fraction):
        return " " * _WIDTH
    steps = round(_WIDTH * 8 * min(1, max(0, fraction)))
    whole, part = divmod(max(1, steps) if fraction > 0 else 0, 8)
    return ("█" * whole + (" ▏▎▍▌▋▊▉"[part] if part else "")).ljust(_WIDTH, "░")


def _share(pct: float, label: str, *, lead: bool = True) -> str:
    marker = "▸" if lead else " "
    if len(label) > _NAME_LIMIT:
        label = label[: _NAME_LIMIT - 19] + "…" + label[-18:]
    return f"{marker} {_bar(pct / 100)}  {_num(pct):>5} %  {label}"


def _verdict(data: Result) -> str:
    status = data.get("verdict") or data.get("status")
    ratio = f"  ·  {_num(data['speedup'])}{_TIMES}" if data.get("speedup") else ""
    return _VERDICTS.get(status, "Нет оценки") + ratio


def _timing(data: Result) -> list[str]:
    medians = data.get("holdout_median_ms", {})
    times = [
        medians.get(side) or data.get(f"{side}_ms") or data.get(side, {}).get("median_ms")
        for side in ("baseline", "candidate")
    ]
    lines = []
    if all(times):
        lines.append("Команда целиком  ·  медианы времени")
        for label, ms in zip(("Исходный", "Вариант"), times, strict=True):
            lines.append(f"  {label:<9} {_bar(ms / max(times))}  {_num(ms)} мс")
    ranges = [
        f"{_num(lo)}{_DASH}{_num(hi)}{_TIMES}"
        for row in data.get("checks", [data])
        if row.get("speedup_ci95")
        for lo, hi in [row["speedup_ci95"]]
    ]
    if ranges:
        title = "Интервалы 95 % по сериям" if "checks" in data else "Доверительный интервал 95 %"
        lines.append(f"  {title}  " + "  ·  ".join(ranges))
    return lines


def _verify(data: Result) -> list[str]:
    lines = [f"CPU  ·  Сравнение команд  ·  {_verdict(data)}", *_timing(data)]
    if data.get("reason"):
        lines.append(f"! {data['reason']}")
    size = data.get("output_bytes") or data.get("output", {}).get("bytes")
    if size and data.get("speedup"):
        lines.append(f"  Пар замеров  {data['pairs_requested']}  ·  Вывод совпал, {size} байт")
    lines.append(
        "→ Повторите сравнение ещё дважды на типичных входных данных."
        if data.get("verdict") == "faster"
        else "→ Оставьте исходный вариант."
    )
    return lines


def _search(data: Result) -> list[str]:
    lines = [f"CPU  ·  {_verdict(data)}  ·  Проверено вариантов  {data['tested']}"]
    if "selected" in data:
        choices = [
            ", ".join(f"{k}={v}" for k, v in data[key].items()) for key in ("baseline", "selected")
        ]
        lines.append("  " + "  →  ".join(choices))
    lines.extend(_timing(data))
    status = data["status"]
    audit = data.get("audit", {})
    if audit.get("speedup"):
        ratio = _num(audit["speedup"])
        lines.append(f"  Контрольный набор  {ratio}{_TIMES}  ·  только две пары")
    if status == "running":
        return [*lines, "→ Поиск продолжается. Откройте результат повторно после завершения."]
    if status in {"error", "rejected"}:
        last = audit or (data["checks"] or [{}])[-1]
        if reason := last.get("reason") or last.get("error"):
            lines.append(f"! {reason}")
        return [*lines, "→ Сохраните исходный вариант и проверьте стабильность вывода."]
    return lines + _focus(data["diagnosis"], confirmed=status == "confirmed")


def _focus(diagnosis: Result, *, confirmed: bool) -> list[str]:
    lines = []
    if not confirmed:
        lines.append("! Оставьте исходный вариант. Выигрыш не прошёл все проверки.")
    row = diagnosis["focus"]["candidate" if confirmed else "baseline"]
    if row:
        side = "вариант" if confirmed else "исходная команда"
        lines.append(f"Отдельный профиль  ·  {side}")
    stage, spot = row.get("stage"), row.get("hotspot")
    if stage:
        name = f"{stage.get('label') or stage['name']}  ·  {_num(stage['ms'])} мс"
        lines.append(_share(stage["stage_pct"], f"от суммы этапов  ·  {name}"))
    if spot:
        lines.append(_share(spot["cycles_pct"], f"от выборки тактов CPU  ·  {spot['symbol']}"))
    if stage:
        label = stage.get("label") or stage["name"]
        lines.append(f"→ Разберите этап «{label}». Проверьте изменение на других данных.")
    elif spot:
        lines.append(_perf_step(diagnosis, row.get("samples")))
    else:
        lines.append("→ Измерьте время по этапам или запустите cpu-profile.")
    return lines


def _perf_step(diagnosis: Result, samples: int | None) -> str:
    if samples == 1:
        return "→ Одной точки недостаточно. Увеличьте объём работы и повторите cpu-profile."
    if diagnosis.get("kind") == "cpu_address":
        return "→ Сохраните имена функций при сборке и повторите cpu-profile."
    if diagnosis.get("next_tool") == "profile_cpu":
        return "→ Проверьте ошибку второго запуска perf и повторите cpu-profile."
    return "→ Проверьте повторные вычисления и сравните команды через cpu-verify."


def _profile(data: Result) -> list[str]:
    diag = data["diagnosis"]
    samples = data.get("samples")
    lines = ["CPU  ·  Доля тактов пользовательского кода по выборке perf"]
    if not diag.get("hotspot"):
        return [*lines, "→ Проверьте доступ к perf. Команды можно сравнить через cpu-verify."]
    if samples:
        lines.append(f"  Ядро {data['core']}  ·  Точек выборки  {samples}")
    for i, row in enumerate((data.get("hotspots") or [diag["hotspot"]])[:5]):
        name = f"{row['symbol']}  ·  {row['dso']}"
        lines.append(_share(row["cycles_pct"], name, lead=i == 0))
    lines.append("  Доли тактов не показывают длительность всей команды.")
    lines.append(_perf_step(diag, samples))
    return lines


def _model(data: Result) -> list[str]:
    timing, diag = data["latency"], data["diagnosis"]
    lines = [
        f"GPU  ·  {data['device']['name']}  ·  Вызовов модели  {timing['n']}",
        f"  Медиана  {_num(timing['p50_ms'])} мс  ·  95-й процентиль  {_num(timing['p95_ms'])} мс",
    ]
    state = data.get("gpu_state") or {}
    if (count := state.get("other_process_count")) is None:
        lines.append("! Список процессов на GPU недоступен.")
    elif count:
        lines.append(f"! Других процессов на GPU  {count}. Повторите замер на свободной карте.")
    if state.get("throttled"):
        lines.append("! Частота GPU снижалась. Проверьте охлаждение и питание.")
    for key, label in (("candidate", "Изменённая модель"), ("compile", "torch.compile")):
        if trial := data.get(key):
            verdict = trial.get("error") or _verdict(trial["comparison"])
            lines.append(f"  {label}  ·  {verdict}")
    if not diag.get("hotspot"):
        return [*lines, "→ Нет замеров CUDA. Проверьте запуск на GPU и доступ к CUPTI."]
    lines.append("Доля суммарного времени CUDA исходной модели  ·  события могут перекрываться")
    for i, row in enumerate((data.get("profile", {}).get("kernels") or [diag["hotspot"]])[:5]):
        name = str(row.get("name") or "")
        name = kernel_label(name) or row.get("short_name") or name
        if "pct" in row:
            lines.append(_share(row["pct"], name, lead=i == 0))
        else:
            lines.append(f"  {name}  ·  {_num(row['device_time_us'])} мкс за профиль")
    lines.append(
        "→ Проверьте перекрытие копирований и вычислений в Nsight Systems."
        if diag["kind"] in {"cuda_copy", "cuda_memset"}
        else "→ Сравните загрузку памяти и вычислительных блоков в Nsight Compute."
    )
    return lines


def render_terminal(result: Result, *, color: bool = False) -> str:
    """Render a compact local report, allowing only our own terminal escapes."""
    lines = []
    if "latency" in result:
        lines = _model(result)
    elif result.get("event") == "cycles:u" or result.get("source") == "profile_cpu":
        lines = _profile(result)
    elif "checks" in result:
        lines = _search(result)
    elif "verdict" in result:
        lines = _verify(result)
    if error := result.get("error"):
        lines.insert(0, f"! Ошибка  {error}")
    if path := result.get("report"):
        lines.append(f"Отчёт HTML  {path}")
    for i, line in enumerate(lines):
        clean = "".join(c if c.isprintable() else " " for c in line)
        accent = {"!": "1;33", "▸": "1;36", "→": "1;32"}.get(clean[:1], "1" if i == 0 else "")
        lines[i] = f"\033[{accent}m{clean}\033[0m" if color and accent else clean
    return "\n".join(lines)
