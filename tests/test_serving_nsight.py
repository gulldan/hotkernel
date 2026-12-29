"""Check the serving profiler against real SQLite activity tables and private replay data."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import anyio
import pytest
from mcp import types

from hotkernel import server
from hotkernel.explain import explain_result
from hotkernel.runtime import process, toolchain
from hotkernel.serving import optimize_serving
from hotkernel.serving.plan import Search, read_workload
from hotkernel.serving.profile import read_profile
from hotkernel.suggestions import suggest_optimizations

Row = dict[str, Any]


def _trace(path: Path, *, fused: bool = False, split: bool = False) -> None:
    with closing(sqlite3.connect(path)) as db:
        db.execute(
            "CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (deviceId, streamId, start, end, "
            "name, globalPid, contextId, graphId, graphNodeId, correlationId)"
        )
        for n in range(3):
            offset = n * 125_000
            calls = [(0, 60_000, "void gemm_kernel<bf16>()", 4)]
            if fused:
                calls.append((61_000, 76_000, "fused_qk_norm_rope", 4))
            else:
                calls.extend(
                    [
                        (61_000, 74_000, "rms_norm_kernel", 4),
                        (75_000, 90_000, "rotary_embedding_kernel", 5 if split else 4),
                    ]
                )
            db.executemany(
                "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (3, ?, ?, ?, ?, 10, 1, 7, 2, ?)",
                [(s, offset + a, offset + b, name, n) for a, b, name, s in calls],
            )
        db.commit()


@pytest.fixture
def replay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Row:
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}", encoding="utf-8")
    data = {
        "warm": [{"id": "warm", "prompt": [4], "limit": 1}],
        "queries": [{"id": f"private-{n}", "prompt": [n], "limit": 2} for n in (1, 2)],
        "eos": 7,
    }
    prompts = tmp_path / "prompts.json"
    prompts.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setenv("HOTKERNEL_PYTHON", "worker")
    monkeypatch.setattr(toolchain, "which_or_error", lambda _name: "/usr/bin/nsys")
    return {
        "model": str(model),
        "workload": str(prompts),
        "concurrency": 2,
        "repeats": 2,
        "engines": ["vllm"],
        "experiment": "nsight",
        "replay": "invariant",
        "save": str(tmp_path / "result.json"),
        "evidence_dir": str(tmp_path / "private"),
    }


def _worker(cmd: list[str], *, env: Row, timeout: int) -> Row:
    plan = json.loads(Path(cmd[-2]).read_bytes())
    assert timeout == plan["timeout_s"]
    out = Path(cmd[-1])
    profile = plan.get("nsight", False)
    fusion = "pass_config" in plan["settings"].get("compilation_config", {})
    dense = "worker_cls" in plan["settings"]
    if profile:
        assert env["HOTKERNEL_NSYS"] == "/usr/bin/nsys"
        assert plan["repeats"] == 1
        _trace(out.with_suffix(".nsight") / "trace.sqlite", fused=fusion)
    runtime = {"projections": {"eligible_layers": 4, "launched_shapes": 1}} if dense else {}
    wall = 200 if profile else 0.4 if dense else 0.5 if fusion else 1.0
    samples = [
        {"id": "private-1", "ids": [9, 7], "first": 20, "elapsed": 100},
        {"id": "private-2", "ids": [8 if dense else 10, 7], "first": 10, "elapsed": 80},
    ]
    run = {"peak": 2, "wall": wall, "samples": samples}
    protocol = {k: plan[k] for k in ("model", "workload_sha256", "concurrency", "replay", "seed")}
    raw = {
        "name": plan["name"],
        "engine": plan["engine"],
        "gpu": "RTX",
        "version": "test",
        "torch": "test",
        "protocol": dict(protocol, precision="BF16", order="alternating"),
        "runtime": runtime,
        "profiled": profile,
        "runs": [run] * plan["repeats"],
    }
    out.write_text(json.dumps(raw), encoding="utf-8")
    return {"returncode": 0, "stdout": "private log", "stderr": ""}


def _grid_worker(cmd: list[str], *, env: Row, timeout: int) -> Row:
    result = _worker(cmd, env=env, timeout=timeout)
    path = Path(cmd[-1]).with_suffix(".nsight") / "trace.sqlite"
    if path.exists():
        with closing(sqlite3.connect(path)) as db:
            db.executescript("""
                CREATE TABLE TARGET_INFO_GPU (id, smCount);
                INSERT INTO TARGET_INFO_GPU VALUES (3, 48);
                ALTER TABLE CUPTI_ACTIVITY_KIND_KERNEL ADD COLUMN gridX INTEGER;
                ALTER TABLE CUPTI_ACTIVITY_KIND_KERNEL ADD COLUMN gridY INTEGER DEFAULT 2;
                ALTER TABLE CUPTI_ACTIVITY_KIND_KERNEL ADD COLUMN gridZ INTEGER DEFAULT 1;
                ALTER TABLE CUPTI_ACTIVITY_KIND_KERNEL ADD COLUMN blockX INTEGER DEFAULT 128;
                ALTER TABLE CUPTI_ACTIVITY_KIND_KERNEL ADD COLUMN blockY INTEGER DEFAULT 1;
                ALTER TABLE CUPTI_ACTIVITY_KIND_KERNEL ADD COLUMN blockZ INTEGER DEFAULT 1;
                UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET gridX = CASE
                    WHEN name LIKE '%gemm%' AND correlationId > 0 THEN 24
                    WHEN name = 'rotary_embedding_kernel' AND correlationId = 2 THEN NULL
                    WHEN name = 'rms_norm_kernel' AND correlationId = 2 THEN 24
                    ELSE 8 END;
            """)
    return result


def test_small_grid_check_uses_all_kernel_time_and_only_measured_launches(
    replay: Row, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(process, "run", _grid_worker)
    data = optimize_serving(**replay)
    gemm, rotary, norm = data["trials"][0]["nsight"]["kernels"]
    assert gemm["geometry"]["small_grid_calls"] == 1
    assert norm["geometry"]["small_grid_ns"] == 26_000
    assert "Test smaller output tiles · rotary_embedding_kernel" in data["summary"]
    assert explain_result(replay["save"]) == data
    service = server._mcp_server(offline=True)
    args = {"result_file": replay["save"], "variant": "baseline"}
    response = anyio.run(service.call_tool, "suggest_optimizations", args)
    assert isinstance(response, types.CallToolResult)
    advice = response.structured_content
    assert advice is not None
    check = next(a for a in advice["actions"] if a["kind"] == "cuda_kernels")
    assert check["kernel"] == rotary
    assert check["kernel"]["geometry"]["hottest"]["grid"] == [8, 2, 1]
    assert "2/2 measured launches" in check["evidence"]
    assert "48 SMs" in check["evidence"]
    assert "11.4% of summed kernel time" in check["evidence"]
    assert "independent output tiles" in check["change"]
    assert "Nsight Compute" in check["verify"]
    assert "tested" not in check
    # The remaining small grids are either a single launch or below 10% of kernel time.
    del rotary["geometry"]
    Path(replay["save"]).write_text(json.dumps(data), encoding="utf-8")
    fallback = suggest_optimizations(replay["save"], variant="baseline")
    assert "Test smaller output tiles" not in fallback["summary"]
    assert fallback["actions"][0]["kernel"] == gemm


@pytest.mark.parametrize(("field", "value"), [("small_grid_calls", 3), ("sm_count", 49)])
def test_reject_invalid_or_conflicting_grid_evidence(
    replay: Row, monkeypatch: pytest.MonkeyPatch, field: str, value: int
) -> None:
    monkeypatch.setattr(process, "run", _grid_worker)
    data = optimize_serving(**replay)
    data["trials"][0]["nsight"]["kernels"][1]["geometry"][field] = value
    Path(replay["save"]).write_text(json.dumps(data), encoding="utf-8")
    assert "error" in explain_result(replay["save"])


def test_fusion_advice_compares_measured_tails_across_kinds(
    replay: Row, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(process, "run", _worker)
    data = optimize_serving(**replay)
    profile = data["trials"][0]["nsight"]
    norm = profile["fusion_candidates"][0]
    epilogue = {
        "kind": "epilogue",
        "kernels": ["gemm", "gelu"],
        "stream": 8,
        "repeats": 3,
        "total_us": 192,
    }
    profile["fusion_candidates"] = [epilogue, norm]

    def advice() -> Row:
        Path(replay["save"]).write_text(json.dumps(data), encoding="utf-8")
        result = suggest_optimizations(replay["save"], variant="baseline")
        return next(a for a in result["actions"] if a["kind"] == "fusion")

    assert advice()["chain"] == norm
    epilogue["epilogue_us"] = 1
    assert advice()["chain"] == norm
    epilogue["epilogue_us"] = 90
    tip = advice()
    assert tip["chain"] == epilogue
    assert "Epilogue · 34.09% of summed kernel time" in tip["evidence"]
    assert "tested" not in tip
    norm["epilogue_us"] = 1
    Path(replay["save"]).write_text(json.dumps(data), encoding="utf-8")
    assert "error" in explain_result(replay["save"])


def test_profile_search_through_mcp(replay: Row, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(process, "run", _worker)
    service = server._mcp_server(offline=True)
    response = anyio.run(service.call_tool, "optimize_serving", replay)
    assert isinstance(response, types.CallToolResult)
    data = response.structured_content
    assert data is not None
    assert data.get("status") == "confirmed", data
    base, fusion, dense, budget = data["trials"]
    assert data["selected"] == fusion["name"]
    config = base["settings"]["compilation_config"]
    assert fusion["settings"] == base["settings"] | {
        "compilation_config": config | {"pass_config": {"enable_qk_norm_rope_fusion": True}}
    }
    assert base["metrics"]["requests_per_second"] == 2
    assert base["recheck"]["metrics"]["requests_per_second"] == 2
    assert fusion["speedup"] == 2
    assert dense["speedup"] == 2.5
    assert dense["status"] == "rejected"
    assert dense["quality"]["matches"] == 2
    assert budget["status"] == "rejected"
    assert base["nsight"]["graph_nodes"] == 9
    assert base["nsight"]["device"] == 3
    assert base["nsight"]["kernels"][0]["name"] == "void gemm_kernel<bf16>()"
    assert base["nsight"]["fusion_candidates"][0]["repeats"] == 3
    assert fusion["nsight"]["fusion_candidates"] == []
    assert data["diagnosis"]["kernel_comparison"]["launches_after"] == 6
    assert data["diagnosis"]["kernel_comparison"]["fused_qk_calls_before"] == 0
    assert data["diagnosis"]["kernel_comparison"]["fused_qk_calls_after"] == 3
    assert budget["settings"] == base["settings"] | {"max_num_batched_tokens": 512}
    assert "private-1" not in json.dumps(data)
    assert "private log" not in json.dumps(data)
    assert explain_result(replay["save"]) == data
    advice = suggest_optimizations(replay["save"], variant="baseline")
    assert {a["kind"] for a in advice["actions"]} >= {"cuda_kernels", "fusion"}
    tested = {a["kind"]: a["tested"] for a in advice["actions"] if "tested" in a}
    assert tested["cuda_kernels"]["status"] == "rejected"
    assert tested["cuda_kernels"]["matches"] == 2
    assert tested["fusion"]["status"] == "confirmed"
    assert tested["fusion"]["speedup"] == 2
    assert "Tested  vLLM QK + RoPE" in advice["summary"]
    assert "RMSNorm → RoPE" in advice["summary"]
    assert "rotary_embedding_kernel" in advice["actions"][1]["chain"]["kernels"]
    assert "gemm_kernel" in data["summary"]
    assert "fusion" not in {a["kind"] for a in data["diagnosis"]["actions"]}
    html = Path(replay["save"]).with_suffix(".html")
    result = anyio.run(
        service.call_tool, "report_results", {"results": [replay["save"]], "output": str(html)}
    )
    assert isinstance(result, types.CallToolResult)
    assert not result.is_error
    assert "gemm_kernel" in html.read_text(encoding="utf-8")


@pytest.mark.parametrize("failure", ["outputs", "missing", "scope", "recheck", "candidate"])
def test_bad_capture_never_selects_a_winner(
    replay: Row, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    def corrupt(cmd: list[str], *, env: Row, timeout: int) -> Row:
        result = _worker(cmd, env=env, timeout=timeout)
        out = Path(cmd[-1])
        raw = json.loads(out.read_bytes())
        if raw["profiled"]:
            if failure == "outputs" or (failure == "candidate" and raw["name"] == "vLLM QK + RoPE"):
                raw["runs"][0]["samples"][0]["ids"] = [6, 7]
            if failure == "scope":
                raw["profiled"] = False
            if failure == "missing":
                (out.with_suffix(".nsight") / "trace.sqlite").unlink()
        elif (
            failure == "recheck" and raw["name"] == "vLLM tuned" and not out.name.startswith("00-")
        ):
            raw["runs"][0]["wall"] = 0.48
        out.write_text(json.dumps(raw), encoding="utf-8")
        return result

    monkeypatch.setattr(process, "run", corrupt)
    data = optimize_serving(**replay)
    assert data.get("selected") is None
    if failure == "recheck":
        assert data["status"] == "keep_baseline"
        assert data["diagnosis"]["comparison"]["failed_checks"] == ["recheck_throughput"]
    else:
        assert "error" in data
        assert not Path(replay["save"]).exists()


def test_guidance_uses_each_engine_trace(replay: Row, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(process, "run", _worker)
    replay["engines"] = ["vllm", "sglang"]
    data = optimize_serving(**replay)
    control, chunk = data["trials"][-2:]
    assert control["engine"] == chunk["engine"] == "sglang"
    assert "nsight" in control
    assert "nsight" not in chunk
    advice = suggest_optimizations(replay["save"], configuration=chunk["name"])
    kernel = next(a for a in advice["actions"] if a["kind"] == "cuda_kernels")
    assert kernel["profiled_configuration"] == control["name"]


def test_reject_inconsistent_saved_evidence(replay: Row, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(process, "run", _worker)
    result = optimize_serving(**replay)
    path = Path(replay["save"])
    profile = result["trials"][0]["nsight"]
    for field, value in [("output_sha256", "unrelated"), ("total_gpu_time_ns", 1), ("launches", 1)]:
        before = profile[field]
        profile[field] = value
        path.write_text(json.dumps(result), encoding="utf-8")
        assert "error" in explain_result(str(path))
        profile[field] = before


def test_no_nsight_no_worker(replay: Row, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(toolchain, "which_or_error", lambda _name: {"error": "missing nsys"})
    monkeypatch.setattr(process, "run", lambda *_a, **_kw: pytest.fail("unnecessary GPU work"))
    assert optimize_serving(**replay) == {"error": "missing nsys"}


def test_no_cross_stream_fusion_or_continuous_dense_trial(replay: Row, tmp_path: Path) -> None:
    path = tmp_path / "trace.sqlite"
    _trace(path, split=True)
    trace = read_profile(path, "digest")
    assert not trace["fusion_candidates"]
    search = Search(("vllm",), 16, 2, 1024, 0.3, 1.03, 60, experiment="nsight")
    workload = read_workload(replay["workload"], 1024, 2)
    control = search.trials(workload)[0]
    names = [c.name for c in search.guided_trials(control, workload, trace)]
    assert names == ["vLLM decode graphs", "vLLM budget 512"]
    with closing(sqlite3.connect(path)) as db:
        db.execute("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET deviceId=4 WHERE streamId=5")
        db.commit()
    with pytest.raises(ValueError, match="exactly one device"):
        read_profile(path, "digest")
