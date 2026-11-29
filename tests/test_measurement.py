"""bench(), verify() and the verdict rules on stub scripts, and record()'s leaderboard."""

from __future__ import annotations

import fcntl
import json
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

from hotkernel import __version__
from hotkernel.device import calibration, info
from hotkernel.measurement.leaderboard import record
from hotkernel.measurement.timing import bench, verify
from hotkernel.measurement.verdict import bandwidth, decide
from hotkernel.runtime import parsing, process

B = [0.330, 0.325, 0.328, 0.331, 0.327, 0.329, 0.326]  # baseline-like samples, ms


def test_decide_faster_when_gap_beats_noise() -> None:
    c = [0.110, 0.108, 0.112, 0.109, 0.111, 0.110, 0.108]
    d = decide(B, c, [True] * 7, [True] * 7, [], [])
    assert d["verdict"] == "faster"
    assert d["significant"]
    assert d["speedup"] == pytest.approx(0.328 / 0.1097, rel=1e-3)
    assert d["baseline"]["n"] == 7
    assert d["candidate"]["std_ms"] > 0


def test_decide_inconclusive_inside_noise() -> None:
    c = [0.329, 0.326, 0.327, 0.330, 0.328, 0.327, 0.329]
    d = decide(B, c, [True] * 7, [True] * 7, [], [])
    assert d["verdict"] == "inconclusive"
    assert not d["significant"]
    assert d["speedup"] is not None  # reported, but not a win


def test_decide_slower() -> None:
    c = [0.50, 0.51, 0.49, 0.50, 0.52, 0.50, 0.51]
    assert decide(B, c, [True] * 7, [True] * 7, [], [])["verdict"] == "slower"


def test_decide_incorrect_reports_no_speedup() -> None:
    c = [0.01] * 7  # absurdly fast, but one run failed the check
    d = decide(B, c, [True] * 7, [True] * 6 + [False], [], [])
    assert d["verdict"] == "incorrect"
    assert d["speedup"] is None
    assert "no speedup" in d["reason"]


def test_decide_invalid_on_contract_mismatch_or_bad_baseline() -> None:
    c = [0.01] * 7
    assert decide(B, c, [True] * 7, [True] * 7, ["shape"], [])["verdict"] == "invalid"
    assert decide(B, c, [False] + [True] * 6, [True] * 7, [], [])["verdict"] == "invalid"


def test_decide_invalid_when_a_side_ran_work_off_the_timed_stream() -> None:
    c = [0.01] * 7  # the x39 of a second stream: right answer, events that saw almost nothing
    d = decide(B, c, [True] * 7, [True] * 7, [], ["candidate"])
    assert (d["verdict"], d["speedup"], d["stream_escape"]) == ("invalid", None, ["candidate"])
    assert d["reason"].startswith("candidate printed stream_escape")
    assert "wait_stream" in d["reason"]
    both = decide(B, c, [True] * 7, [True] * 6 + [False], [], ["baseline", "candidate"])
    assert both["verdict"] == "invalid"
    assert both["reason"].startswith("baseline and candidate printed stream_escape")


_CONTRACT = ("shape", "dtype", "iters", "seed", "rtol", "atol", "protocol", "exact", "cases")


def _contract_script(path: Path, *, ok: bool = True, **line: object) -> str:
    line = {
        "ms": 1.0,
        "ok": ok,
        "shape": [4],
        "dtype": "bf16",
        "iters": 5,
        "seed": 0,
        "rtol": 0.02,
        "atol": 0.02,
        **line,
    }
    line["contract_fields"] = [k for k in _CONTRACT if k in line]
    path.write_text(f"import json, sys\nprint(json.dumps({line!r}))\nsys.exit({int(not ok)})\n")
    return str(path)


def test_verify_and_bench_on_stub_scripts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOTKERNEL_PYTHON", sys.executable)
    base = _contract_script(tmp_path / "base.py")
    loose = _contract_script(tmp_path / "loose.py", rtol=0.5)
    v = verify(loose, base, n=2, warmup=0)
    assert v["verdict"] == "invalid"
    assert v["contract_mismatch"] == ["rtol"]
    one = verify(base, base, n=1)
    assert "error" in one
    assert "verdict" not in one
    b = bench(_contract_script(tmp_path / "wrong.py", ok=False), n=2, warmup=0)
    assert "error" not in b, b
    assert b["all_ok"] is False
    assert b["mean_ms"] == 1.0
    assert len(b["samples"]) == 2
    assert "error" in bench(base, n=0)


def test_verify_rejects_an_older_protocol_and_work_off_the_timed_stream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOTKERNEL_PYTHON", sys.executable)
    base = _contract_script(tmp_path / "base.py", protocol=4)
    old = _contract_script(tmp_path / "old.py", protocol=3)
    v = verify(old, base, n=2, warmup=0)
    assert (v["verdict"], v["contract_mismatch"]) == ("invalid", ["protocol"])
    side = _contract_script(tmp_path / "side.py", ms=0.03, protocol=4, stream_escape=True)
    v = verify(side, base, n=2, warmup=0)
    assert (v["verdict"], v["stream_escape"]) == ("invalid", ["candidate"])
    tiny = _contract_script(tmp_path / "tiny.py", protocol=4, launch_bound=True)
    v = verify(tiny, base, n=2, warmup=0)
    assert (v["baseline"]["launch_bound"], v["candidate"]["launch_bound"]) == (False, True)


def test_verify_holds_exact_mode_and_cases_to_the_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOTKERNEL_PYTHON", sys.executable)
    base = _contract_script(
        tmp_path / "base.py", exact=True, cases="edge_cases", cases_failed_at=None
    )
    loose = _contract_script(tmp_path / "loose.py", cases="edge_cases", cases_failed_at=None)
    fewer = _contract_script(tmp_path / "fewer.py", exact=True)
    for candidate, dropped in ((loose, "exact"), (fewer, "cases")):
        v = verify(candidate, base, n=2, warmup=0)
        assert v["contract_mismatch"] == [dropped], v
    wrong = _contract_script(
        tmp_path / "wrong.py", ok=False, exact=True, cases="edge_cases", cases_failed_at=1
    )
    assert verify(wrong, base, n=2, warmup=0)["verdict"] == "incorrect"


def test_a_run_that_breaks_after_its_line_or_times_nothing_is_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOTKERNEL_PYTHON", sys.executable)
    base = _contract_script(tmp_path / "base.py", ms=2.0)
    crashed = tmp_path / "crashed.py"
    crashed.write_text('print(\'{"ms": 1.0, "ok": true}\')\nraise SystemExit(1)\n')
    v = verify(str(crashed), base, n=2, warmup=0)
    assert "exited 1 after printing ok=true" in v["error"]
    assert "verdict" not in v
    for name, line in (("negative", '{"ms": -1.0}'), ("nan", '{"ms": NaN}'), ("flag", '{"ms": 1}')):
        script = tmp_path / f"{name}.py"
        script.write_text(f"print('{line}')\n")
        assert ("error" in bench(str(script), n=1, warmup=0)) == (name != "flag")
    maybe = tmp_path / "maybe.py"
    maybe.write_text('print(\'{"ms": 1.0, "ok": "yes"}\')\n')
    assert "neither true nor false" in bench(str(maybe), n=1, warmup=0)["error"]
    assert "cannot read the candidate script" in verify("missing.py", base)["error"]


def test_verify_holds_every_timed_run_to_the_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOTKERNEL_PYTHON", sys.executable)
    base = _contract_script(tmp_path / "base.py", ms=2.0)
    line = {"ms": 1.0, "ok": True, "dtype": "bf16", "iters": 5, "seed": 0, "rtol": 0.02}
    drifting = tmp_path / "drifting.py"  # the first timed run keeps the shape, later ones do not
    drifting.write_text(
        "import json, pathlib\n"
        "seen = pathlib.Path(__file__).with_suffix('.runs')\n"
        "runs = int(seen.read_text()) if seen.exists() else 0\n"
        "seen.write_text(str(runs + 1))\n"
        f"print(json.dumps({{**{line!r}, 'atol': 0.02, 'shape': [4] if runs == 0 else [1]}}))\n"
    )
    v = verify(str(drifting), base, n=2, warmup=0)
    assert (v["verdict"], v["contract_mismatch"], v["speedup"]) == ("invalid", ["shape"], None)
    assert v["contract"] == {
        "shape": [4],
        "dtype": "bf16",
        "iters": 5,
        "seed": 0,
        "rtol": 0.02,
        "atol": 0.02,
    }
    old = tmp_path / "old.py"  # a contract copy from before contract_fields
    old.write_text('print(\'{"ms": 1.0, "ok": true, "protocol": 4, "shape": [4]}\')\n')
    stale = verify(base, str(old), n=2, warmup=0)
    assert "older hotkernel" in stale["error"]
    assert "contract.py" in stale["error"]


def test_gpu_runs_wait_for_the_shared_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lock = tmp_path / "gpu.lock"
    monkeypatch.setenv("HOTKERNEL_LOCK", str(lock))
    monkeypatch.setenv("HOTKERNEL_PYTHON", sys.executable)
    script = _contract_script(tmp_path / "t.py")
    done: list[dict[str, Any]] = []
    with lock.open("a") as held:
        fcntl.flock(held, fcntl.LOCK_EX)  # someone else is timing on this GPU
        waiting = threading.Thread(target=lambda: done.append(bench(script, n=1, warmup=0)))
        waiting.start()
        waiting.join(1.0)
        assert waiting.is_alive()
        assert not done
        assert process.run([sys.executable, "-c", "pass"])["returncode"] == 0  # not a GPU run
    waiting.join(60)
    assert done[0]["all_ok"] is True


def test_a_candidate_anywhere_imports_the_baseline_module(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOTKERNEL_PYTHON", sys.executable)
    for d in ("target", "cands", "userlib"):
        (tmp_path / d).mkdir()
    line = {"ms": 1.0, "ok": True, "shape": [4], "dtype": "bf16", "iters": 5, "seed": 0}
    (tmp_path / "target" / "gemm_baseline.py").write_text(
        "import json\n"
        "def run(extra):\n"
        f"    print(json.dumps({{**{line!r}, **extra}}))\n"
        "if __name__ == '__main__':\n"
        "    run({})\n"
    )
    (tmp_path / "cands" / "gemm_triton.py").write_text(
        "from gemm_baseline import run  # no sys.path insert\n"
        "from tags import TAG\n"
        "run({'tag': TAG})\n"
    )
    (tmp_path / "userlib" / "tags.py").write_text("TAG = 'from the user PYTHONPATH'\n")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "userlib"))
    v = verify("cands/gemm_triton.py", "target/gemm_baseline.py", n=2, warmup=0, cwd=str(tmp_path))
    assert "error" not in v, v
    assert v["candidate_extra"] == {"tag": "from the user PYTHONPATH"}


def test_tflops_follow_the_targets_flops_into_the_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOTKERNEL_PYTHON", sys.executable)
    flops = 2 * 8192**3
    base = _contract_script(tmp_path / "base.py", ms=3.1, flops=flops)
    cand = _contract_script(tmp_path / "cand.py", ms=2.99, flops=flops)
    v = verify(cand, base, n=2, warmup=0)
    assert (v["baseline"]["tflops"], v["candidate"]["tflops"]) == (354.68, 367.73)
    assert bench(base, n=2, warmup=0)["tflops"] == 354.68
    assert "tflops" not in bench(_contract_script(tmp_path / "plain.py"), n=2, warmup=0)
    r = record("nvfp4_gemm", v, who="tester", cwd=str(tmp_path))
    assert json.loads(Path(r["log"]).read_text())["verify"]["candidate"]["tflops"] == 367.73
    assert " | 3.1000 (2) | 2.9900 (2) | 354.7 / 367.7 |  | 1.04x | " in r["row"]


def test_effective_bandwidth_and_its_share_of_the_measured_rate() -> None:
    assert bandwidth(3e6, 0.005, 750.0) == {"effective_gbs": 600.0, "share_of_measured_gbs": 0.8}
    assert bandwidth(3e6, 0.005, None) == {"effective_gbs": 600.0}
    assert bandwidth(None, 0.005, 750.0) == {}


def _reading(sw_power_cap: float) -> dict[str, Any]:
    return {
        "uuid": "GPU-1",
        "gpu": "GPU",
        "driver": "1",
        "power_limit_w": 100.0,
        "sm_clock_mhz": 2000.0,
        "power_w": 100.0,
        "temperature_c": 50.0,
        "persistence_mode": "Enabled",
        "reasons": [],
        "counters_us": dict.fromkeys(info._COUNTERS, 0.0) | {"sw_power_cap": sw_power_cap},
        "processes": [],
    }


def test_bench_and_verify_report_bandwidth_and_gpu_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOTKERNEL_PYTHON", sys.executable)
    calls: list[int] = []

    def readings() -> list[dict[str, Any]]:
        calls.append(1)
        return [_reading(0.0 if len(calls) % 2 else 5e5)]  # before, then after, each tool call

    rates = {"read_gbs": 1000.0, "write_gbs": 500.0, "copy_gbs": 700.0}
    monkeypatch.setattr(info, "gpu_readings", readings)
    monkeypatch.setattr(
        calibration, "cached_calibration", lambda row: (rates, tmp_path) if row else (None, None)
    )
    split = {"min_bytes": 3_000_000, "read_bytes": 2_000_000, "write_bytes": 1_000_000}
    base, cand = (
        _contract_script(
            tmp_path / f"{name}.py",
            ms=ms,
            gpu_uuid="1",
            min_bytes=3_000_000,
            read_bytes=2_000_000,
            write_bytes=1_000_000,
        )
        for name, ms in (("base", 0.01), ("cand", 0.005))
    )
    b = bench(base, n=2, warmup=0)
    assert (b["effective_gbs"], b["measured_gbs"], b["share_of_measured_gbs"]) == (
        300.0,
        750.0,
        0.4,
    )
    assert b["roofline_inputs"] == split
    assert b["gpu_state"]["counter_growth_us"] == {"sw_power_cap": 500000}
    v = verify(cand, base, n=2, warmup=0)
    assert v["candidate"]["effective_gbs"] == 600.0
    assert v["candidate"]["share_of_measured_gbs"] == 0.8
    assert v["gpu_state"]["throttled"] is False
    r = record("copy", v, who="tester", cwd=str(tmp_path))
    assert " | 0.0100 (2) | 0.0050 (2) |  | 300 / 600 (80%) | 2.00x | " in r["row"]
    assert json.loads(Path(r["log"]).read_text())["verify"]["gpu_state"] == v["gpu_state"]
    copy_only = _contract_script(tmp_path / "copy.py", ms=0.01, gpu_uuid="1", min_bytes=3_000_000)
    assert bench(copy_only, n=2, warmup=0)["measured_gbs"] == 700.0


def _lock_is_free(lock: Path) -> bool:
    with lock.open("a") as probe:  # a second open file: its flock waits on any other holder
        try:
            fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        return True


def test_verify_and_bench_hold_the_lock_between_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lock = tmp_path / "gpu.lock"
    monkeypatch.setenv("HOTKERNEL_LOCK", str(lock))
    monkeypatch.setenv("HOTKERNEL_PYTHON", sys.executable)
    script = _contract_script(tmp_path / "t.py")
    free_after_each_run: list[bool] = []
    parse = parsing.last_json_line

    def parse_and_probe(text: str) -> dict[str, Any] | None:
        free_after_each_run.append(_lock_is_free(lock))
        return parse(text)

    monkeypatch.setattr(parsing, "last_json_line", parse_and_probe)
    monkeypatch.setattr(info, "nvidia_smi_state", lambda *_: {"lock_free": _lock_is_free(lock)})
    v = verify(script, script, n=2, warmup=1)
    assert v["verdict"] == "inconclusive"
    assert v["lock_free"] is False  # the card's clock and temperature are read under it too
    bench(script, n=2, warmup=1)
    assert free_after_each_run == [False] * 9
    assert _lock_is_free(lock)


def test_gpu_lock_nests_in_one_thread_and_excludes_others(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOTKERNEL_LOCK", str(tmp_path / "gpu.lock"))
    monkeypatch.setenv("HOTKERNEL_PYTHON", sys.executable)
    script = _contract_script(tmp_path / "t.py")
    nested: list[dict[str, Any]] = []

    def bench_inside_the_lock() -> None:
        with process.gpu_lock():  # bench takes it again, and so does each of its runs
            nested.append(bench(script, n=1, warmup=0))

    first = threading.Thread(target=bench_inside_the_lock, daemon=True)
    first.start()
    first.join(60)
    assert nested[0]["all_ok"] is True
    done: list[dict[str, Any]] = []
    with process.gpu_lock():
        other = threading.Thread(target=lambda: done.append(bench(script, n=1)), daemon=True)
        other.start()
        other.join(1.0)
        assert other.is_alive()  # another thread of the same server still waits its turn
        assert not done
    other.join(60)
    assert done[0]["all_ok"] is True


def test_gpu_lock_takes_an_existing_read_only_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lock = tmp_path / "gpu.lock"
    lock.touch(mode=0o444)  # like another user's lock file in a sticky /tmp
    monkeypatch.setenv("HOTKERNEL_LOCK", str(lock))
    with process.gpu_lock():
        assert lock.stat().st_size == 0


def _fake_verify(verdict: str, speedup: float | None = None) -> dict[str, Any]:
    return {
        "verdict": verdict,
        "speedup": speedup,
        "gpu": "NVIDIA GeForce RTX 5090",
        "power_limit_w": 575.0,
        "baseline": {"n": 7, "mean_ms": 0.3281, "std_ms": 0.002},
        "candidate": {"n": 7, "mean_ms": 0.1097, "std_ms": 0.001},
    }


def test_record_writes_log_and_regenerates_board(  # noqa: PLR0915 -- one scenario, end to end
    tmp_path: Path,
) -> None:
    out = record(
        "rmsnorm",
        _fake_verify("faster", 2.991),
        note="fused | one pass",
        who="tester",
        cwd=str(tmp_path),
    )
    assert "error" not in out, out
    log = Path(out["log"])
    assert log.exists()
    assert json.loads(log.read_text())["verify"]["verdict"] == "faster"
    board = (tmp_path / "LEADERBOARD.md").read_text()
    assert board.startswith("# Leaderboard")
    assert (
        "| rmsnorm | NVIDIA GeForce RTX 5090 | 575 W | 0.3281 (7) | 0.1097 (7) |  |  | 2.99x | "
        "fused / one pass ([log](results/rmsnorm/" in board
    )
    assert out["rows"] == 1
    assert out["superseded_rows"] == 0
    assert out["improved_on_best"] is True
    assert out["keep"] is True
    assert out["previous_best_candidate_ms"] is None
    # A later 'faster' row that is slower than the best so far is not a keep.
    slower = _fake_verify("faster", 2.0)
    slower["candidate"]["mean_ms"] = 0.1600
    r2 = record("rmsnorm", slower, who="tester", cwd=str(tmp_path))
    assert r2["verdict"] == "faster"
    assert r2["keep"] is False
    assert r2["previous_best_candidate_ms"] == 0.1097
    better = _fake_verify("faster", 3.5)
    better["candidate"]["mean_ms"] = 0.0900
    r3 = record("rmsnorm", better, who="tester", cwd=str(tmp_path))
    assert r3["keep"] is True
    assert r3["previous_best_candidate_ms"] == 0.1097
    # A re-run of the same code lands within noise of the best: not a keep, but nothing to revert.
    rerun = _fake_verify("faster", 3.5)
    rerun["candidate"]["mean_ms"] = 0.0905
    r3b = record("rmsnorm", rerun, who="tester", cwd=str(tmp_path))
    assert r3b["keep"] is False
    assert r3b["equivalent_to_best"] is True
    assert "nothing to revert" in r3b["advice"]
    Path(r3b["log"]).unlink()
    # `keep` is scoped to rows with the same who; the all-time best is reported separately.
    other = _fake_verify("faster", 2.5)
    other["candidate"]["mean_ms"] = 0.1300
    r4 = record("rmsnorm", other, who="agent:x, run 2", cwd=str(tmp_path))
    assert r4["keep"] is True
    assert r4["previous_best_candidate_ms"] is None
    assert r4["all_time_best_candidate_ms"] == 0.0900
    assert r4["all_time_best_log"].endswith(Path(r3["log"]).name)
    for p in (Path(r2["log"]), Path(r3["log"]), Path(r4["log"])):
        p.unlink()
    # Other JSON under results/ (bench output, profiles) must not become rows.
    (tmp_path / "results" / "rmsnorm" / "bench_baseline_n5.json").write_text(
        '{"n": 5, "mean_ms": 0.3}'
    )
    (tmp_path / "results" / "profiles").mkdir()
    (tmp_path / "results" / "profiles" / "torch_trace.json").write_text('{"kernels": []}')
    for verdict, cell in (
        ("inconclusive", "no gain"),
        ("slower", "no gain"),
        ("incorrect", "incorrect"),
        ("invalid", "invalid"),
    ):
        r = record("rmsnorm", _fake_verify(verdict, 1.1), cwd=str(tmp_path))
        assert r["speedup_cell"] == cell
    rows = [
        line
        for line in (tmp_path / "LEADERBOARD.md").read_text().splitlines()
        if line.startswith("| rmsnorm")
    ]
    assert len(rows) == 5
    # The table is a pure function of the logs: delete one, re-record, and it is gone.
    log.unlink()
    r = record("softmax", _fake_verify("faster", 1.5), who="tester", cwd=str(tmp_path))
    text = (tmp_path / "LEADERBOARD.md").read_text()
    assert r["rows"] == 5
    assert "2.99x" not in text
    assert "| softmax |" in text
    assert text.index("| rmsnorm |") < text.index("| softmax |")  # sorted by target


def test_record_lists_superseded_logs_separately(tmp_path: Path) -> None:
    record("rmsnorm", _fake_verify("faster", 1.5), who="tester", cwd=str(tmp_path))
    old = tmp_path / "results" / "rmsnorm" / "superseded-no-l2-flush"
    old.mkdir()
    (old / "20260101-000000.json").write_text(
        json.dumps(
            {
                "target": "rmsnorm",
                "note": "old timing",
                "who": "tester",
                "commit": "abc1234",
                "recorded_at": "20260101-000000",
                "verify": _fake_verify("faster", 3.9),
            }
        )
    )
    r = record("rmsnorm", _fake_verify("inconclusive", 1.0), who="tester", cwd=str(tmp_path))
    assert r["rows"] == 2
    assert r["superseded_rows"] == 1
    text = (tmp_path / "LEADERBOARD.md").read_text()
    main, sup = text.split("## Superseded, not counted")
    assert "3.90x" not in main
    assert "| no-l2-flush | rmsnorm |" in sup
    assert "3.90x" in sup
    assert "2026-01-01" in sup


def test_record_separates_models_with_the_same_architecture(tmp_path: Path) -> None:
    first: dict[str, Any] = _fake_verify("faster", 2) | {"gpu": "GPU A", "sm": "sm_89"}
    second = first | {"gpu": "GPU B"}
    for sample in (first, second):
        result = record("target", sample, who="runner", cwd=str(tmp_path))
        assert result["keep"]
        assert result["all_time_best_candidate_ms"] is None
    rerun = record("target", first, who="runner", cwd=str(tmp_path))
    assert not rerun["keep"]
    assert rerun["previous_best_candidate_ms"] == first["candidate"]["mean_ms"]


def test_record_rerun_of_best_that_does_not_reproduce(tmp_path: Path) -> None:
    record("t", _fake_verify("faster", 2.99), who="runner", cwd=str(tmp_path))
    rerun = record("t", _fake_verify("inconclusive"), who="runner", cwd=str(tmp_path))
    assert (rerun["keep"], rerun["equivalent_to_best"]) == (False, True)
    assert "did not reproduce" in rerun["advice"]
    wrong = record("t", _fake_verify("incorrect"), who="runner", cwd=str(tmp_path))
    assert (wrong["equivalent_to_best"], wrong["advice"]) == (
        False,
        "revert or fix the candidate; this row is not a win",
    )


def test_record_states_what_the_board_and_log_cannot_know_otherwise(tmp_path: Path) -> None:
    gb10 = _fake_verify("inconclusive", 1.0) | {"gpu": "NVIDIA GB10", "power_limit_w": None}
    r = record("nvfp4_gemm", gb10, cwd=str(tmp_path))  # not a git checkout: no commit
    assert "| NVIDIA GB10 | n/a | " in r["row"]
    log = json.loads(Path(r["log"]).read_text())
    assert (log["commit"], log["hotkernel"]) == ("", __version__)
    board = (tmp_path / "LEADERBOARD.md").read_text()
    assert "examples/" not in board
    assert "same\n`verify()` call" in board


def test_record_rejects_garbage(tmp_path: Path) -> None:
    assert "error" in record("x", "not json")
    assert "error" in record("x", {"verdict": "faster"})
    # A result without the means writes nothing, and a broken log on disk stops no later record.
    incomplete = {"verdict": "faster", "baseline": {}, "candidate": {"mean_ms": 1.0, "n": 2}}
    assert "error" in record("t", incomplete, cwd=str(tmp_path))
    assert not (tmp_path / "results" / "t").exists()
    (tmp_path / "results" / "t").mkdir(parents=True)
    broken = {"target": "t", "verify": incomplete}
    (tmp_path / "results" / "t" / "20260101-000000.json").write_text(json.dumps(broken))
    assert record("t", _fake_verify("faster", 2.99), cwd=str(tmp_path))["rows"] == 1


def test_parallel_records_each_keep_their_own_log(tmp_path: Path) -> None:
    logs: list[str] = []
    threads = [
        threading.Thread(
            target=lambda: logs.append(
                record("t", _fake_verify("faster", 2.99), cwd=str(tmp_path))["log"]
            )
        )
        for _ in range(8)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
    assert len(set(logs)) == len(list((tmp_path / "results" / "t").glob("*.json"))) == 8
    assert (tmp_path / "LEADERBOARD.md").read_text().count("| t |") == 8


def test_keep_needs_a_gain_beyond_the_noise_of_the_two_means(tmp_path: Path) -> None:
    noisy = _fake_verify("faster", 2.0)
    noisy["candidate"] = {"n": 7, "mean_ms": 1.0, "std_ms": 0.1}
    assert record("t", noisy, who="runner", cwd=str(tmp_path))["keep"]
    hair = _fake_verify("faster", 2.0)
    hair["candidate"] = {"n": 7, "mean_ms": 0.99999, "std_ms": 0.1}
    r = record("t", hair, who="runner", cwd=str(tmp_path))
    assert (r["keep"], r["equivalent_to_best"]) == (False, True)
    clear = _fake_verify("faster", 2.5)
    clear["candidate"] = {"n": 7, "mean_ms": 0.8, "std_ms": 0.1}  # noise 2*sqrt(2*0.01/7) = 0.107
    assert record("t", clear, who="runner", cwd=str(tmp_path))["keep"]
    # Another shape under the same target name starts its own best.
    other = _fake_verify("faster", 2.0) | {"contract": {"shape": [512]}}
    other["candidate"] = {"n": 7, "mean_ms": 5.0, "std_ms": 0.1}
    r = record("t", other, who="runner", cwd=str(tmp_path))
    assert (r["keep"], r["previous_best_candidate_ms"]) == (True, None)


def test_record_keeps_the_candidate_file_verify_ran(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOTKERNEL_PYTHON", sys.executable)
    base = _contract_script(tmp_path / "base.py", ms=2.0)
    cand = Path(_contract_script(tmp_path / "cand.py", ms=1.0))
    first_code = cand.read_text()
    v = verify(str(cand), base, n=2, warmup=0)
    assert Path(v["sources"]["candidate"]["path"]) == cand.resolve()
    first = record("t", v, who="runner", cwd=str(tmp_path))
    assert Path(first["candidate_copy"]).read_text() == first_code
    assert f"[code](results/t/{Path(first['candidate_copy']).name})" in first["row"]
    # A slower change: the advice names the file that brings the best back.
    _contract_script(cand, ms=1.5)
    second = record("t", verify(str(cand), base, n=2, warmup=0), who="runner", cwd=str(tmp_path))
    assert second["keep"] is False
    assert second["previous_best_candidate_copy"] == first["candidate_copy"]
    assert first["candidate_copy"] in second["advice"]
    # Edited between verify() and record(): the file is not the code that was timed.
    v = verify(str(cand), base, n=2, warmup=0)
    cand.write_text(cand.read_text() + "# edited\n")
    late = record("t", v, who="runner", cwd=str(tmp_path))
    assert late["candidate_copy"] is None
    assert "[code]" not in late["row"]
