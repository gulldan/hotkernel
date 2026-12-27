"""Nsight Compute CSV layouts, units, and partial hardware counters."""

from pathlib import Path

import pytest

from hotkernel.profiling.reports import ncu_raw_kernels, top_kernels

_DRAM = "dram__throughput.avg.pct_of_peak_sustained_elapsed"
_GPU_DRAM = "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed"
_SM = "sm__throughput.avg.pct_of_peak_sustained_elapsed"
_TENSOR = "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed"
_DURATION = "gpu__time_duration.sum"
_DETAILS = "ID,Process ID,Kernel Name,Metric Name,Metric Unit,Metric Value\n"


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
