"""Read the same visual evidence on the command line and from saved measurements."""

from __future__ import annotations

import re

import pytest

from hotkernel.terminal import render_terminal


def test_verify_live_and_replay_render_identical_times() -> None:
    pair = {
        "pairs_requested": 12,
        "verdict": "inconclusive",
        "speedup": 1.2,
        "speedup_ci95": [0.97, 1.33],
    }
    live = render_terminal(
        {
            **pair,
            "baseline": {"median_ms": 15},
            "candidate": {"median_ms": 10},
            "output": {"bytes": 8000},
        }
    )
    saved = render_terminal(
        {
            **pair,
            "source": "verify_cpu",
            "baseline_ms": 15,
            "candidate_ms": 10,
            "output_bytes": 8000,
        }
    )
    assert saved == live
    assert "15 мс" in live
    assert "10 мс" in live
    assert "1,2" in live
    assert "0,97" in live
    assert "8000 байт" in live
    assert "Оставьте исходный" in live
    assert "░" in live
    assert "{" not in live


@pytest.mark.parametrize(
    ("status", "focus", "absent"),
    [("confirmed", "read_ms", "compute_ms"), ("unconfirmed", "compute_ms", "read_ms")],
)
def test_search_highlights_the_kept_command(status: str, focus: str, absent: str) -> None:
    text = render_terminal(
        {
            "status": status,
            "tested": 3,
            "baseline": {"mode": "avx2"},
            "selected": {"mode": "asm"},
            "holdout_median_ms": {"baseline": 8, "candidate": 6},
            "audit": {"verdict": "matched", "speedup": 1.2},
            "checks": [{"speedup_ci95": [1.1, 1.3]}],
            "diagnosis": {
                "focus": {
                    "baseline": {"stage": {"name": "compute_ms", "ms": 4, "stage_pct": 70}},
                    "candidate": {"stage": {"name": "read_ms", "ms": 2, "stage_pct": 50}},
                }
            },
            "report": "local.html",
        }
    )
    assert "mode=avx2" in text
    assert "mode=asm" in text
    assert focus in text
    assert absent not in text
    assert "от суммы этапов" in text
    assert "две пары" in text
    assert "local.html" in text


def test_profile_uses_reported_cycle_share_and_sanitizes_ansi() -> None:
    lead = {"symbol": "asm\033[2J\r\ntest", "dso": "energy", "cycles_pct": 57, "samples": 8}
    report = {"source": "profile_cpu", "core": 2, "samples": 10, "diagnosis": {"hotspot": lead}}
    plain = render_terminal(report)
    color = render_terminal(report, color=True)
    assert "57 %" in plain
    assert "80 %" not in plain
    assert "тактов" in plain
    assert "\033[" not in plain
    assert "\033[2J" not in color
    assert "\033[" in color
    assert re.sub(r"\033\[[0-9;]*m", "", color) == plain


def test_model_reports_other_gpu_processes_and_overlapping_events() -> None:
    lead = {"name": "Memcpy HtoD", "pct": 32}
    result = {
        "latency": {"p50_ms": 1.25, "p95_ms": 3, "n": 15},
        "device": {"name": "RTX"},
        "gpu_state": {"other_process_count": 6, "throttled": True},
        "diagnosis": {"hotspot": lead, "kind": "cuda_copy"},
        "profile": {"kernels": [lead, {"name": "long" * 30, "pct": 31}]},
        "candidate": {"comparison": {"verdict": "slower", "speedup": 0.7}},
    }
    text = render_terminal(result)
    assert "процессов на GPU  6" in text
    assert "Частота" in text
    assert "медленнее" in text.lower()
    assert "1,25 мс" in text
    assert "32 %" in text
    assert "перекрываться" in text
    assert "Nsight Systems" in text
    assert max(map(len, text.splitlines())) <= 80


def test_failure_and_report_paths_stay_legible() -> None:
    assert "отказ" in render_terminal({"error": "отказ"})
    assert "run.html" in render_terminal({"report": "run.html"})
    text = render_terminal({"tested": 0, "checks": [], "status": "running"})
    assert "Поиск продолжается" in text
    assert "подтверждено" not in text


def test_kernel_labels_distinguish_matrix_tiles() -> None:
    rows = [
        {"name": "ampere_bf16_s1688gemm_bf16_128x128_ldg8", "pct": 52.26},
        {"name": "ampere_bf16_s16816gemm_bf16_64x64_sliced1x2", "pct": 31.17},
    ]
    text = render_terminal(
        {
            "latency": {"p50_ms": 1, "p95_ms": 3, "n": 20},
            "device": {"name": "RTX"},
            "diagnosis": {"hotspot": rows[0], "kind": "cuda_kernel"},
            "profile": {"kernels": rows},
        }
    )
    assert "Умножение матриц · 128 \N{MULTIPLICATION SIGN} 128" in text
    assert "Умножение матриц · 64 \N{MULTIPLICATION SIGN} 64" in text
    assert "ampere" not in text
