"""Read the same visual evidence on the command line and from saved measurements."""

from __future__ import annotations

import re

import pytest

from hotkernel.profiling.labels import kernel_label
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
    assert "No clear difference" in live.splitlines()[0]
    assert "15 ms" in live
    assert "10 ms" in live
    assert "1.2" in live
    assert "0.97" in live
    assert "8,000 bytes" in live
    assert live.endswith("Keep the baseline.")
    assert "░" in live
    assert "{" not in live


@pytest.mark.parametrize(
    ("status", "focus", "absent"),
    [
        ("confirmed", "Reading input", "Computation"),
        ("unconfirmed", "Computation", "Reading input"),
    ],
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
                    "baseline": {
                        "stage": {"name": "compute_ms", "ms": 4, "stage_pct": 70, "label": "Расчёт"}
                    },
                    "candidate": {
                        "stage": {"name": "read_ms", "ms": 2, "stage_pct": 50, "label": "Чтение"}
                    },
                }
            },
            "report": "local.html",
        }
    )
    assert "mode=avx2" in text
    assert "mode=asm" in text
    assert focus in text
    assert absent not in text
    assert "of stage time" in text
    assert "two pairs" in text
    assert not re.search(r"[\u0400-\u04ff]", text)
    assert text.startswith("Speedup confirmed" if status == "confirmed" else "Keep the baseline")
    assert "local.html" in text


def test_profile_uses_reported_cycle_share_and_sanitizes_ansi() -> None:
    lead = {"symbol": "asm\033[2J\r\ntest", "dso": "energy", "cycles_pct": 57, "samples": 8}
    report = {"source": "profile_cpu", "core": 2, "samples": 10, "diagnosis": {"hotspot": lead}}
    plain = render_terminal(report)
    color = render_terminal(report, color=True)
    assert "57%" in plain
    assert "80%" not in plain
    assert "sampled user-space cycles" in plain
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
    assert "6 other GPU processes" in text
    assert "GPU clocks dropped" in text
    assert "Slower" in text.splitlines()[0]
    assert "1.25 ms" in text
    assert "32%" in text
    assert "overlap" in text
    assert "Memory copy" in text
    assert "Nsight Systems" in text
    assert max(map(len, text.splitlines())) <= 80


def test_failure_and_report_paths_stay_legible() -> None:
    assert "denied" in render_terminal({"error": "denied"})
    assert "run.html" in render_terminal({"report": "run.html"})
    text = render_terminal({"tested": 0, "checks": [], "status": "running"})
    assert text.startswith("Search in progress")
    assert "confirmed" not in text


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
    assert "Matrix multiplication · 128 \N{MULTIPLICATION SIGN} 128" in text
    assert "Matrix multiplication · 64 \N{MULTIPLICATION SIGN} 64" in text
    assert "ampere" not in text


@pytest.mark.parametrize(
    ("name", "label"),
    [
        ("[CUDA memset]", "Memory fill"),
        ("elementwise_kernel<CUDAFunctor_add>", "Element-wise addition"),
        ("elementwise_kernel<silu_kernel>", "SiLU activation"),
        ("custom_attention", None),
    ],
)
def test_known_kernel_labels_do_not_hide_unknown_symbols(name: str, label: str | None) -> None:
    assert kernel_label(name) == label


@pytest.mark.parametrize(
    ("label", "expected"), [("Audio frames", "Audio frames"), ("Обработка", "audio_ms")]
)
def test_custom_stage_label_or_original_name(label: str, expected: str) -> None:
    stage = {"name": "audio_ms", "label": label, "stage_pct": 72, "ms": 4}
    report = {
        "status": "confirmed",
        "tested": 1,
        "checks": [],
        "diagnosis": {"focus": {"candidate": {"stage": stage}}},
    }
    assert expected in render_terminal(report)
