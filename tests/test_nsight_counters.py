"""Nsight Compute CSV layouts, units, and partial hardware counters."""

import csv
from pathlib import Path

import pytest

from hotkernel.profiling.reports import hot_instructions, ncu_raw_kernels, top_kernels

_DRAM = "dram__throughput.avg.pct_of_peak_sustained_elapsed"
_GPU_DRAM = "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed"
_SM = "sm__throughput.avg.pct_of_peak_sustained_elapsed"
_TENSOR = "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed"
_DURATION = "gpu__time_duration.sum"
_DETAILS = "ID,Process ID,Kernel Name,Metric Name,Metric Unit,Metric Value\n"
_ADVICE = (
    _DETAILS.rstrip() + ",Rule Name,Rule Type,Rule Description,Estimated Speedup Type,"
    "Estimated Speedup\n"
)


def test_custom_metrics_long_csv(tmp_path: Path) -> None:
    path = tmp_path / "launch.csv"
    path.write_text(
        "==WARNING== Uncontrolled GPU caches\n"
        + _DETAILS
        + f'0,8,"void fused<128, 512>()",{_DRAM},%,48.13\n'
        + f'0,8,"void fused<128, 512>()",{_TENSOR},%,31.28\n'
        + f'0,8,"void fused<128, 512>()",{_SM},%,40.02\n'
        + "==PROF== Disconnected\n"
    )
    result = top_kernels(str(path), tool="ncu")
    assert result["n_launches"] == 1
    (kernel,) = result["kernels"]
    assert kernel["id"] == "0"
    assert kernel["short_name"] == "fused"
    assert kernel["metrics"] == {
        "dram_throughput_pct": 48.13,
        "tensor_pipe_pct": 31.28,
        "sm_throughput_pct": 40.02,
    }
    assert "duration_us" not in kernel
    assert "bound_hint" not in kernel
    assert kernel["triage"]["decision"] is None


def test_custom_metrics_raw_csv(tmp_path: Path) -> None:
    path = tmp_path / "counters.csv"
    path.write_text(
        "==PROF== Collecting by Metric Name\n"
        f"ID,Kernel Name,{_DURATION},{_DRAM},dram__bytes.sum,{_TENSOR}\n"
        ",,ns,%,byte,%\n"
        '0,fused,2440256,54.21,"1,332,348,032",35.38\n'
        "1,fused,2640768,80.18,2132634240,33.69\n",
        encoding="utf-8-sig",
    )
    result = top_kernels(str(path), n=1, tool="ncu")
    assert result["n_launches"] == 2
    (kernel,) = result["kernels"]
    assert kernel["id"] == "1"
    assert kernel["duration_us"] == 2640.768
    assert kernel["metrics"] == {
        "dram_throughput_pct": 80.18,
        "dram_bytes": 2132634240,
        "tensor_pipe_pct": 33.69,
    }
    assert "bound_hint" not in kernel
    assert kernel["triage"]["decision"] is None


def test_partial_wave_is_distinct_from_too_few_blocks(tmp_path: Path) -> None:
    path = tmp_path / "launch.csv"
    path.write_text(
        "ID,Kernel Name,launch__grid_size,launch__sm_count,launch__waves_per_multiprocessor,"
        f"{_SM},gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed,{_DRAM}\n"
        ",,,SM,,%,%,%\n"
        "0,norm,512,128,0.33,7,33,33\n"
        "1,norm,42,128,0.33,7,33,33\n"
        "2,norm,42,128,0.33,7,90,90\n"
        "3,norm,128,128,0.25,7,33,33\n"
        "4,norm,0.5,128,0.33,7,33,33\n"
    )
    launches = top_kernels(str(path), tool="ncu")["kernels"]
    assert [r["triage"]["decision"] for r in launches] == ["3", "1", "7", "3", "3"]
    assert "512 blocks for 128 SMs" in launches[0]["triage"]["checks"][0]
    assert "grid_blocks" not in launches[4]["metrics"]


def test_details_launch_statistics_keep_counts_in_base_units(tmp_path: Path) -> None:
    path = tmp_path / "details.csv"
    path.write_text(
        _DETAILS
        + "0,8,norm,Grid Size,,512\n"
        + "0,8,norm,# SMs,SM,128\n"
        + "1,8,norm,Grid Size,Kblock,1\n"
        + "1,8,norm,# SMs,SM,0\n"
    )
    valid, invalid = top_kernels(str(path), tool="ncu")["kernels"]
    assert valid["metrics"]["grid_blocks"] == 512
    assert valid["metrics"]["sm_count"] == 128
    assert "grid_blocks" not in invalid["metrics"]
    assert "sm_count" not in invalid["metrics"]


@pytest.mark.parametrize(("unit", "duration"), [("nsecond", 1250000), ("µs", 1250), ("ms", 1.25)])
def test_export_units_agree_across_layouts(tmp_path: Path, unit: str, duration: float) -> None:
    raw, details = tmp_path / "wide.csv", tmp_path / "long.csv"
    raw.write_text(
        f"ID,Kernel Name,{_DURATION},dram__bytes_op_read.sum,dram__bytes_write.sum,{_GPU_DRAM}\n"
        f",,{unit},Kbyte,Mbyte,%\n"
        f"9,copy,{duration},500,1.5,65\n"
    )
    details.write_text(
        _DETAILS
        + f"9,3,copy,{_DURATION},{unit},{duration}\n"
        + "9,3,copy,dram__bytes.sum,Gbyte,0.002\n"
        + "9,3,copy,DRAM Throughput,%,65\n"
    )
    for path in (raw, details):
        (kernel,) = top_kernels(str(path), tool="ncu")["kernels"]
        assert kernel["duration_us"] == 1250
        assert kernel["metrics"]["dram_bytes"] == 2_000_000
        assert kernel["metrics"]["dram_throughput_pct"] == 65
    (launch,) = ncu_raw_kernels(str(raw), 1, 1_000_000)["kernels"]
    assert launch["metrics"]["traffic_ratio"] == 2


def test_missing_metrics_are_distinct_from_zero(tmp_path: Path) -> None:
    path = tmp_path / "partial.csv"
    path.write_text(
        f"ID,Kernel Name,{_SM},{_DRAM},dram__bytes_read.sum,dram__bytes_write.sum,"
        "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum,"
        "l1tex__data_pipe_lsu_wavefronts_mem_shared.sum,"
        "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum\n"
        ",,%,%,byte,byte,request,wavefront,sector\n"
        "0,read,NaN,0,512,N/A,3,10,0\n"
    )
    (kernel,) = top_kernels(str(path), tool="ncu")["kernels"]
    assert kernel["metrics"] == {"dram_throughput_pct": 0, "dram_read_bytes": 512}


def test_incompatible_units_do_not_become_bytes_or_percentages(tmp_path: Path) -> None:
    path = tmp_path / "rates.csv"
    path.write_text(
        _DETAILS
        + "3,8,copy,dram__bytes.sum,byte/s,1024\n"
        + "3,8,copy,Memory Throughput,Gbyte/s,42\n"
        + f"3,8,copy,{_DRAM},Gbyte/s,1000\n"
        + f"3,8,copy,{_DURATION},cycles,42\n"
        + f"3,8,copy,{_SM},%,5\n"
    )
    (kernel,) = top_kernels(str(path), tool="ncu")["kernels"]
    assert "duration_us" not in kernel
    assert kernel["metrics"]["sm_throughput_pct"] == 5
    assert (
        not {"dram_bytes", "dram_throughput_pct", "memory_throughput_pct"}
        & kernel["metrics"].keys()
    )


def test_repeated_ids_in_distinct_processes(tmp_path: Path) -> None:
    path = tmp_path / "processes.csv"
    path.write_text(
        _DETAILS
        + f"0,8,copy,{_DURATION},ns,1000\n"
        + f"0,9,copy,{_DURATION},us,2\n"
        + f"0,8,copy,{_DRAM},%,20\n"
        + f"0,9,copy,{_DRAM},%,80\n"
    )
    result = top_kernels(str(path), tool="ncu")
    assert [
        (k["process_id"], k["id"], k["duration_us"], k["metrics"]["dram_throughput_pct"])
        for k in result["kernels"]
    ] == [("9", "0", 2, 80), ("8", "0", 1, 20)]


@pytest.mark.parametrize(
    ("filename", "tool", "count"),
    [
        ("ncu_raw.csv", "ncu", 2),
        ("nsys_cuda_gpu_kern_sum.csv", "nsys", 3),
        ("nsys_nvtx_kern_sum.csv", "nsys", 1),
    ],
)
def test_auto_detects_export_and_counts_all_rows(filename: str, tool: str, count: int) -> None:
    result = top_kernels(str(Path(__file__).parent / "fixtures" / filename), n=1, tool="auto")
    assert result["tool"] == tool
    assert result.get("n_launches", result.get("n_kernels_total")) == count
    assert len(result["kernels"]) == 1
    if "nvtx" in filename:
        assert result["range"] == "hotkernel:timed"
        assert result["range_instances"] == 1
        assert result["kernels"][0]["calls"] == 50


def test_streaming_raw_csv_with_inline_units(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "raw.csv"
    path.write_text(
        "==PROF== Profiling\n"
        f' "Kernel Name", "ID", "{_DURATION} [msecond]", "dram__bytes.sum [MiB]"\n'
        "a,0,0.5,10\nb,1,2,4\nc,2,2,3\n",
        encoding="utf-8-sig",
    )
    opened = 0
    original = Path.open

    def open_once(file: Path, *, encoding: str, newline: str) -> object:
        nonlocal opened
        opened += 1
        return original(file, encoding=encoding, newline=newline)

    monkeypatch.setattr(Path, "open", open_once)
    result = top_kernels(str(path), n=1, tool="auto")
    assert opened == 1
    assert result["n_launches"] == 3
    (kernel,) = result["kernels"]
    assert kernel["id"] == "1"
    assert kernel["duration_us"] == 2000
    assert kernel["metrics"]["dram_bytes"] == 4 * 1024**2


def test_auto_details_multiline_rule(tmp_path: Path) -> None:
    path = tmp_path / "metrics.csv"
    path.write_text(
        "Kernel Name,ID,Metric Name,Metric Unit,Metric Value,Rule Name,Rule Description\n"
        'copy,0,Duration,μs,9,,\ncopy,0,,,,Rate,"line one\nline two"\n'
    )
    (kernel,) = top_kernels(str(path), tool="auto")["kernels"]
    assert kernel["duration_us"] == 9
    assert kernel["hints"][0]["text"] == "line one\nline two"


def test_compute_compact_metrics_and_full_advice(tmp_path: Path) -> None:
    path = tmp_path / "mixed.csv"
    path.write_text(
        _ADVICE
        + "0,8,gemm,Duration,us,191.23,\n"
        + "0,8,gemm,Compute (SM) Throughput,%,66.35,\n"
        + "0,8,gemm,Waves Per SM,,2.16,\n"
        + "0,8,gemm,Dynamic Shared Memory Per Block,byte/block,0,\n"
        + '0,8,gemm,,,,SOLBottleneck,OPT,"short grid, uneven waves",Local,4.2\n'
        + "1,8,gemm,Duration,ns,62784,,,,,\n"
    )
    first, second = top_kernels(str(path), tool="auto")["kernels"]
    assert first["duration_us"] == 191.23
    assert first["metrics"]["sm_throughput_pct"] == 66.35
    assert first["metrics"]["waves_per_sm"] == 2.16
    assert first["metrics"]["dynamic_smem_per_block"] == 0
    (hint,) = first["hints"]
    assert hint["text"] == "short grid, uneven waves"
    assert hint["estimated_speedup_pct"] == 4.2
    assert second["duration_us"] == 62.784
    assert "hints" not in second


@pytest.mark.parametrize(
    "row",
    [
        "0,8,gemm,Duration,us,123.4",
        "0,8,gemm,Duration,us,,",
        "0,8,gemm,,us,123.4,",
        "0,8,gemm,,,,SOLBottleneck",
        "0,8,gemm,Duration,us,123.4,SOLBottleneck",
        "0,8,gemm,Duration,us,123.4,,",
    ],
)
def test_compact_compute_rejects_partial_records(tmp_path: Path, row: str) -> None:
    path = tmp_path / "partial.csv"
    path.write_text(_ADVICE + "1,8,gemm,Duration,us,42,\n" + row + "\n")
    result = top_kernels(str(path), n=1, tool="ncu")
    assert "CSV record 2" in result["error"]
    assert "kernels" not in result


def test_compact_metric_requires_exact_advice_columns(tmp_path: Path) -> None:
    path = tmp_path / "unrelated.csv"
    path.write_text(_ADVICE.replace("Estimated Speedup Type", "Other") + "0,8,k,Duration,us,6,\n")
    assert "CSV record" in top_kernels(str(path), tool="ncu")["error"]


@pytest.mark.parametrize(
    "broken",
    [
        "ID,Kernel Name,Metric Name\n0,copy,Duration\n",
        f"ID,Kernel Name,{_DURATION},{_DURATION}\n0,copy,1,2\n",
        f"ID,Kernel Name,{_DURATION}\n0,copy,1\n1,copy\n",
        f'ID,Kernel Name,{_DURATION}\n0,copy,1\n1,"broken,2\n',
        _DETAILS + "bad,8,copy,Duration,ns,1\n",
        "Name,Instances,Total Time (ns)\ncopy,1.5,10\n",
        "Name,Instances,Total Time (ns)\ncopy,1,NaN\n",
        "NVTX Range,Kernel Name,Kern Inst,Total Time (ns)\n:other,k,1,1\n",
    ],
)
def test_bad_export_never_returns_partial_rankings(tmp_path: Path, broken: str) -> None:
    path = tmp_path / "broken.csv"
    path.write_text(broken)
    result = top_kernels(str(path), n=1, tool="auto")
    assert "error" in result
    assert "kernels" not in result


_SASS = "Address,Source,Warp Stall Sampling (Not-issued Samples),stall_wait (Not Issued)\n"


def test_sass_matches_source_by_full_name_and_preserves_quoted_lines(tmp_path: Path) -> None:
    sass, lines = tmp_path / "source.csv", tmp_path / "lines.csv"
    sass.write_bytes(
        (
            f"Kernel Name,first(int)\n{_SASS}"
            '0x9,unranked,2,2\n0x1,"LDG ""q"",\r\nR1",7,4\n0x2,ignored,7,1\n0x3,missing,n/a,0\n'
            f"Kernel Name,first(int)\n{_SASS}0x1,repeat,200,100\n"
            f"Kernel Name,first(float)\n{_SASS}0x1,other,3,-\n"
        ).encode()
    )
    lines.write_bytes(
        b"File Path,/path/a.cu\nFunction Name,first(int)\nLine No,Source,Address,Source\n"
        b'1,"a, ""x""\r\nline",-,-\n,,0x1,LDG\n'
        b"File Path,b.cu\nFunction Name,first(float)\nLine No,Source,Address,Source\n"
        b'8,b,-,-\n,,0x1,MOV\n"unread tail'
    )
    first, other = hot_instructions(str(sass), str(lines), 1)
    assert first["kernel"] == other["kernel"] == "first"
    assert first["name"] == "first(int)"
    assert first["stall_samples"] == 16
    (hot,) = first["instructions"]
    assert hot["share_pct"] == 43.8
    assert hot["line"] == 'a.cu:1 a, "x"\r\nline'
    assert hot["sass"] == 'LDG "q",\r\nR1'
    assert other["instructions"][0]["line"] == "b.cu:8 b"
    assert "top_stall" not in other["instructions"][0]


def test_sass_distinguishes_zero_from_unavailable_samples(tmp_path: Path) -> None:
    sass = tmp_path / "source.csv"
    sass.write_text(
        f"Kernel Name,absent\n{_SASS}0x9,load,[N/A],-\n"
        f"Kernel Name,idle\n{_SASS}0x1,NOP,0,0\n"
        f"Kernel Name,absent\n{_SASS}0x9,load,9,4\n"
    )
    (kernel,) = hot_instructions(str(sass), str(tmp_path / "missing.csv"))
    assert kernel["name"] == "idle"
    assert kernel["stall_samples"] == 0
    assert kernel["instructions"] == []


@pytest.mark.parametrize("row", ["0x1,short,2", "0x1,neg,-1,1", "0x1,bad,NaN,1", '0x1,"broken,2,1'])
def test_bad_sass_rejects_partial_results(tmp_path: Path, row: str) -> None:
    sass = tmp_path / "source.csv"
    sass.write_text(f"Kernel Name,copy\n{_SASS}0x2,valid,10,1\n{row}\n")
    with pytest.raises((ValueError, csv.Error)):
        hot_instructions(str(sass), str(tmp_path / "lines.csv"), 1)
