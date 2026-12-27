"""Compact terminal views for saved Nsight profiles."""

from __future__ import annotations

from pathlib import Path

from hotkernel.explain import explain_result
from hotkernel.profiling.insights import inspect_nsight
from hotkernel.terminal import render_terminal

_FIXTURES = Path(__file__).parent / "fixtures"
_COMPUTE = str(_FIXTURES / "ncu_raw.csv")
_SYSTEMS = str(_FIXTURES / "nsys_cuda_gpu_kern_sum.csv")


def test_nsight_visual_explain_and_inspect_match() -> None:
    for path in (_COMPUTE, _SYSTEMS):
        output = render_terminal(inspect_nsight(path))
        assert output == render_terminal(explain_result(path))
        assert "▸" in output
        assert max(map(len, output.splitlines())) <= 80
    compute = render_terminal(inspect_nsight(_COMPUTE))
    assert "Nsight Compute" in compute
    assert "1.421 ms" in compute
    assert "18.43 µs" in compute
    assert "61.92%" in compute
    assert "534 MB" in compute
    systems = render_terminal(inspect_nsight(_SYSTEMS))
    assert "Nsight Systems" in systems
    assert "97.7%" in systems
    assert "8.006 ms" in systems
    assert "vectorized_elementwise_kernel" not in systems


def test_kernel_page_excludes_other_launches_and_handles_missing_values() -> None:
    page = inspect_nsight(_COMPUTE, view="kernels", kernel="gather")
    text = render_terminal(page)
    assert "gather" in text
    assert "transpose" not in text
    assert "0%" in text  # Tensor usage was measured.
    kernel = page["kernels"][0]
    kernel["duration_us"] = None
    kernel["metrics"] = {"sm_throughput_pct": 40.02, "dram_bytes": None}
    text = render_terminal(page)
    assert "40.02%" in text
    assert "SM" in text
    assert "DRAM" not in text
    assert "0%" not in text
    assert "None" not in text
    assert "µs" not in text
    empty = inspect_nsight(_COMPUTE, view="kernels", kernel="absent")
    assert "No rows" in render_terminal(empty)


def test_counters_do_not_invent_sm_throughput_or_duration() -> None:
    launch = {"id": "0", "label": "Fused", "metrics": {"tensor_pipe_pct": 33.69}}
    data = {
        "tool": "ncu",
        "diagnosis": {
            "hotspot": launch,
            "kind": "launch",
            "missing": ["sm_throughput_pct", "duration_us"],
        },
    }
    text = render_terminal(data)
    assert "Fused #0" in text
    assert "Tensor" in text
    assert "33.69%" in text
    assert "SM throughput" in text
    assert "replay time" in text
    assert "0%" not in text
    assert "0 µs" not in text


def test_timeline_shows_selected_streams_and_window() -> None:
    text = render_terminal(
        {
            "tool": "nsys",
            "device": 2,
            "next_offset": 2,
            "timeline": {
                "event_count": 12,
                "start_us": 10,
                "end_us": 30,
                "idle_us": 5,
                "overlap_us": 2,
                "events": [
                    {
                        "kind": "kernel",
                        "start_us": 10,
                        "end_us": 20,
                        "stream": 1,
                        "name": "void test<1>(int)",
                    },
                    {"kind": "copy", "start_us": 18, "end_us": 23, "stream": None, "name": "HtoD"},
                ],
            },
        }
    )
    assert "GPU 2" in text
    assert "12 recorded events" in text
    assert "20 µs window" in text
    assert "5 µs gaps" in text
    assert "2 µs kernel/copy overlap" in text
    assert "███████░░░░░░░" in text
    assert "test" in text
    assert "HtoD" in text
    assert "None" not in text
    assert "--offset 2" in text
    assert max(map(len, text.splitlines())) <= 80


def test_nsight_comparison_keeps_timing_scope_and_handles_zero_baseline() -> None:
    data = inspect_nsight(_SYSTEMS, baseline_file=_SYSTEMS, limit=1)
    row = data["comparison"]["rows"][0]
    row.update(before_us=2000, after_us=1500, delta_us=-500, change_pct=-25)
    output = render_terminal(data)
    assert "Summed" in output
    assert "3 matched" in output
    assert "2 ms" in output
    assert "1.5 ms" in output
    assert "-25.00%" in output
    assert "speedup" not in output.lower()
    assert "--offset 1" in output
    row.update(before_us=0, delta_us=1500, change_pct=None)
    output = render_terminal(data)
    assert "—" in output
    assert "None" not in output
