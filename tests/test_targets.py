"""Targets: the vendored contract and the scaffold new_target writes."""

from __future__ import annotations

import ast
import collections
import importlib.util
import json
import sys
import types
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

from hotkernel import cli
from hotkernel.targets import scaffold
from hotkernel.targets.scaffold import contract_protocol, contract_source, new_target

REPO = Path(__file__).resolve().parents[1]


def test_examples_vendor_the_same_contract() -> None:
    """One source for the contract: the template in the package and the copy in examples/."""
    assert (REPO / "examples" / "_hotkernel_contract.py").read_text(
        encoding="utf-8"
    ) == contract_source()
    assert contract_protocol() == 4
    assert "import hotkernel" not in contract_source()  # runs where hotkernel is not installed


def _contract_without_torch(monkeypatch: pytest.MonkeyPatch, l2: int) -> Any:  # noqa: ANN401
    """Load the shipped contract against a stand-in torch: its pure rules need no GPU or torch."""
    monkeypatch.setitem(sys.modules, "torch", mock.MagicMock())
    spec = importlib.util.spec_from_file_location("_hk_contract_rules", scaffold.CONTRACT_TEMPLATE)
    assert spec is not None
    assert spec.loader is not None
    contract = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(contract)
    monkeypatch.setattr(contract, "l2_bytes", lambda: l2)
    return contract


def test_rotation_covers_twice_l2_and_512_mib_and_stops_at_512_sets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mib = 1 << 20
    small_l2 = _contract_without_torch(monkeypatch, 24 * mib)
    assert small_l2.rotation_k(128 * mib) == 5  # 512 MiB, not 2 x L2, sets the size
    assert small_l2.rotation_k(32 * mib + 4) == 16
    assert small_l2.rotation_k(4096 * mib) == 2  # one call larger than the floor still rotates
    assert small_l2.rotation_k(2 * mib) == 257
    assert small_l2.rotation_k(mib) == small_l2.rotation_k(4096) == small_l2.rotation_k(0) == 512
    big_l2 = _contract_without_torch(monkeypatch, 300 * mib)
    assert big_l2.rotation_k(128 * mib) == 5  # 2 x 300 MiB > 512 MiB
    assert big_l2.rotation_k(100 * mib) == 7


def test_stream_escape_and_launch_bound_rules(monkeypatch: pytest.MonkeyPatch) -> None:
    c = _contract_without_torch(monkeypatch, 72 << 20)
    iters = 50
    # A second stream without wait_stream, 4090 numbers: events 0.011 ms per call, host 0.594.
    assert c.stream_escape(0.594 * iters, 0.011 * iters)
    assert c.stream_escape(0.0198 * iters, 0.0115 * iters)  # 8 MiB: the side stream lags
    # Honest loops: the host waits a few us past the stream; launch-bound loops have the gaps
    # on both clocks.
    assert not c.stream_escape(0.594 * iters + 0.056, 0.594 * iters)
    assert not c.stream_escape(0.004 * iters + 0.03, 0.004 * iters)
    assert not c.stream_escape(10.2 + 0.1, 10.0)
    assert c.stream_escape(10.2 + 0.11, 10.0)
    assert c.launch_bound(0.0073, 0.0040)  # 1 MiB x*2: per-call pairs add launch and events
    assert not c.launch_bound(0.05646, 0.05509)
    assert not c.launch_bound(0.11, 0.1)
    assert c.launch_bound(0.1101, 0.1)


def test_bytes_split_into_reads_and_the_output_write(monkeypatch: pytest.MonkeyPatch) -> None:
    c = _contract_without_torch(monkeypatch, 72 << 20)
    assert c.split_bytes(128 << 20, 64 << 20) == (64 << 20, 64 << 20)  # rmsnorm: x in, y out
    int4_gemv = 8192 * 2 + 8192 * 8192 // 2 + 2 * (8192 * 64) * 2 + 8192 * 2
    assert c.split_bytes(int4_gemv, 8192 * 2) == (int4_gemv - 16384, 16384)
    assert c.split_bytes(100, 4096) == (0, 100)  # a stated figure below the output: all write


def _contract_target(**kw: object) -> Any:  # noqa: ANN401 -- the contract's Target, torch-typed
    """Build a Target from the shipped contract; checking an output needs torch, not a GPU."""
    pytest.importorskip("torch")
    spec = importlib.util.spec_from_file_location("_hk_contract", scaffold.CONTRACT_TEMPLATE)
    assert spec is not None
    assert spec.loader is not None
    contract = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(contract)
    fields = {"name": "t", "dtype": "fp32", "shapes": {"x": (4,)}, "rotate": ("x",)}
    return contract.Target(**({**fields, "reference": lambda x: x} | kw))


def test_contract_exact_mode_compares_bits() -> None:
    torch = pytest.importorskip("torch")
    loose, exact = _contract_target(), _contract_target(exact=True)
    b = torch.tensor([1.0, 2.0, 3.0])
    nudged = b.clone()
    nudged[2] = torch.nextafter(nudged[2], torch.tensor(4.0))
    assert loose._matches(nudged, b)
    assert not exact._matches(nudged, b)  # one ulp
    a = torch.tensor([1.0, -0.0, float("nan"), 3.0])
    assert not loose._matches(a.clone(), a)  # allclose: NaN is not close to NaN
    assert exact._matches(a.clone(), a)  # same NaN payload, same signed zero
    zero = a.clone()
    zero[1] = 0.0
    assert not exact._matches(zero, a)  # -0.0 is not 0.0 bit for bit
    assert not exact._matches(a.double(), a)  # nor is the same value in another dtype
    assert not exact._matches(a[:2], a)  # nor a different shape
    u8 = torch.arange(256, dtype=torch.uint8).reshape(16, 16)
    assert exact._matches(u8.t().contiguous().t(), u8)  # layout does not matter, values do


def test_contract_wants_the_references_dtype_and_shape_before_its_values() -> None:
    torch = pytest.importorskip("torch")
    ref = torch.ones(4, 8, dtype=torch.bfloat16)
    bf16 = _contract_target(dtype="bf16")
    assert bf16._matches(ref.clone(), ref)
    assert not bf16._matches(ref.float(), ref)  # the same values in fp32: twice the bytes
    assert not bf16._matches(torch.ones((), dtype=torch.bfloat16), ref)  # allclose broadcasts
    assert not bf16._matches(ref[None], ref)
    one = torch.ones(3, dtype=torch.float64)
    fp64 = _contract_target(dtype="fp64")  # rtol 1e-8, atol 1e-10
    assert fp64._matches(one + 4e-9, one)
    assert not fp64._matches(one + 4e-8, one)  # fp32 would round the error away


def test_contract_extra_adds_fields_and_replaces_none(
    capsys: pytest.CaptureFixture[str],
) -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("Target.run times on a CUDA device")
    t = _contract_target(shapes={"x": (1 << 20,)}, reference=lambda x: x * 2, iters=5)
    with pytest.raises(ValueError, match=r"not replace its own: \['ms', 'ok'\]"):
        t.run(lambda x: x * 2, impl="cheat", extra={"ms": 0.001, "ok": True, "config": "a"})
    capsys.readouterr()
    with pytest.raises(SystemExit):
        t.run(lambda x: (x * 2).double(), impl="wide", extra={"config": "BLOCK=64"})
    line = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert (line["ok"], line["config"]) == (False, "BLOCK=64")
    assert line["output_mismatch"] == (
        "the output is torch.float64 [1048576], the reference torch.float32 [1048576]"
    )
    assert line["contract_fields"] == [
        "shape",
        "dtype",
        "iters",
        "seed",
        "protocol",
        "timing",
        "target",
        "shapes",
        "rotate",
        "rtol",
        "atol",
        "reference",
    ]


def test_contract_cases_name_the_first_failure() -> None:
    torch = pytest.importorskip("torch")

    def edge_cases() -> list[tuple[Any, ...]]:
        return [(torch.ones(3),), (torch.arange(5.0)[::2],), (-torch.zeros(7),)]

    t = _contract_target(exact=True, cases=edge_cases)
    assert t.first_failing_case(lambda x: x.clone()) is None
    assert t.first_failing_case(lambda x: x.contiguous() + 0.0) == 2  # -0.0 + 0.0 is +0.0
    assert t.first_failing_case(lambda x: x.as_strided(x.shape, (1,)) * 1) == 1  # stride ignored
    assert _contract_target().first_failing_case(lambda _x: None) is None  # no cases given


def test_contract_run_builds_each_set_once_and_reuses_the_first_reference(
    capsys: pytest.CaptureFixture[str],
) -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("Target.run times on a CUDA device")
    calls: collections.Counter[str] = collections.Counter()

    def quarter(raw: dict[str, Any]) -> dict[str, Any]:  # derived input 4x smaller than raw
        calls["derive"] += 1
        return {"x": raw["x"][: raw["x"].numel() // 4].clone()}

    def reference(x: Any) -> Any:  # noqa: ANN401 -- a torch tensor
        calls["reference"] += 1
        return x * 2

    t = _contract_target(shapes={"x": (1 << 20,)}, reference=reference, derive=quarter, iters=200)
    first, more = t.make_inputs(3), t.make_inputs(5)[:3]  # more sets leave the first ones alone
    assert all(torch.equal(a[0], b[0]) for a, b in zip(first, more, strict=True))
    calls.clear()
    with pytest.raises(SystemExit) as done:
        t.run(lambda x: x * 2, impl="doubling")
    line = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert (done.value.code, line["ok"]) == (0, True)
    k, floor = line["rotation_k"], max(2 * line["l2_bytes"], 512 << 20)
    assert k == floor // (2 << 20) + 1 > floor // (8 << 20) + 1  # K grew past the estimate
    assert calls == {"derive": k, "reference": min(k, 200)}
    assert line["read_bytes"] == line["write_bytes"] == line["min_bytes"] // 2 == 1 << 20
    assert line["stream_escape"] is False
    assert line["batch_ms"] > 0
    assert line["wall_ms"] >= line["batch_ms"] * 0.99


def test_contract_flags_work_off_the_timed_stream(capsys: pytest.CaptureFixture[str]) -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("Target.run times on a CUDA device")
    side = torch.cuda.Stream()

    def on_side_stream(x: Any) -> Any:  # noqa: ANN401 -- a torch tensor
        with torch.cuda.stream(side):
            return torch.sin(x) * 2

    t = _contract_target(shapes={"x": (1 << 24,)}, reference=lambda x: torch.sin(x) * 2)
    lines = []
    for fn in (lambda x: torch.sin(x) * 2, on_side_stream):
        with pytest.raises(SystemExit):
            t.run(fn, impl="sin")
        lines.append(json.loads(capsys.readouterr().out.splitlines()[-1]))
    honest, escaped = lines
    assert (honest["ok"], honest["stream_escape"]) == (True, False)
    assert (escaped["ok"], escaped["stream_escape"]) == (True, True)  # right answer, wrong time
    assert escaped["wall_ms"] > 5 * escaped["batch_ms"]


def test_new_target_exact_flag(tmp_path: Path) -> None:
    r = new_target("cvt", "torch:relu", "16", dtype="fp32", out_dir=str(tmp_path), exact=True)
    assert "error" not in r, r
    baseline = Path(r["files"]["baseline"]).read_text(encoding="utf-8")
    ast.parse(baseline)
    assert "EXACT = True" in baseline
    assert "exact=EXACT" in baseline
    plain = new_target("cvt2", "torch:relu", "16", out_dir=str(tmp_path))
    assert "EXACT = False" in Path(plain["files"]["baseline"]).read_text(encoding="utf-8")
    args = cli.new_parser().parse_args(["cvt", "--from", "torch:relu", "--shape", "16", "--exact"])
    assert args.exact is True
    tool = new_target("cvt3", "torch:relu", "16", out_dir=str(tmp_path), exact=True)
    assert "EXACT = True" in Path(tool["files"]["baseline"]).read_text(encoding="utf-8")


def test_new_target_runs_an_fp64_reference_in_fp64(tmp_path: Path) -> None:
    r = new_target("sq", "torch:square", "16", dtype="fp64", out_dir=str(tmp_path))
    baseline = Path(r["files"]["baseline"]).read_text(encoding="utf-8")
    assert "return reference_fn(x.double()).to(x.dtype)" in baseline
    assert "reference_name='torch:square in fp64'" in baseline
    bf16 = new_target("sq2", "torch:square", "16", out_dir=str(tmp_path))
    assert "reference_fn(x.float())" in Path(bf16["files"]["baseline"]).read_text(encoding="utf-8")


def test_new_target_scaffolds_three_files(  # noqa: PLR0915 -- one scenario, end to end
    tmp_path: Path,
) -> None:
    r = new_target(
        "gelu", "torch.nn.functional:gelu", "4096x8192", dtype="bf16", out_dir=str(tmp_path)
    )
    assert "error" not in r, r
    files = {k: Path(v) for k, v in r["files"].items()}
    assert files["contract"].name == "_hotkernel_contract.py"
    assert files["contract"].exists()
    baseline = files["baseline"].read_text(encoding="utf-8")
    candidate = files["candidate"].read_text(encoding="utf-8")
    assert "getattr(importlib.import_module('torch.nn.functional'), 'gelu')" in baseline
    assert "SHAPES = {'x': (4096, 8192)}" in baseline
    assert "ROTATE = ('x',)" in baseline
    assert "assert PROTOCOL == 4" in baseline
    assert "def reference(x):" in baseline
    assert "from gelu_baseline import baseline_fn, run" in candidate
    assert "def gelu_candidate(x):" in candidate
    assert "import hotkernel" not in baseline + candidate
    # Refuses to clobber, unless forced.
    again = new_target("gelu", "torch.nn.functional:gelu", "4096x8192", out_dir=str(tmp_path))
    assert "error" in again
    assert "already exists" in again["error"]
    forced = new_target(
        "gelu", "torch.nn.functional:gelu", "4096x8192", out_dir=str(tmp_path), force=True
    )
    assert "error" not in forced
    # Extra inputs, a file-based function and a stale contract.
    user = tmp_path / "mykernels.py"
    user.write_text("def fused(x, w):\n    return x * w\n")
    r2 = new_target("scaled", f"{user}:fused", "1024x1024", extra=["w:1024"], out_dir=str(tmp_path))
    assert "error" not in r2, r2
    b2 = Path(r2["files"]["baseline"]).read_text(encoding="utf-8")
    assert "spec_from_file_location" in b2
    assert "def reference(x, w):" in b2
    assert "SHAPES = {'x': (1024, 1024), 'w': (1024,)}" in b2
    # A separate reference function (module or file form) for baselines that cannot run in fp32.
    r3 = new_target(
        "attn",
        "mymod:attn_cudnn",
        "1x32x1x128",
        extra=["k:1x8x32768x128", "v:1x8x32768x128"],
        rotate=["k", "v"],
        out_dir=str(tmp_path),
        reference="mymod:attn_reference_fp32",
    )
    assert "error" not in r3, r3
    b3 = Path(r3["files"]["baseline"]).read_text(encoding="utf-8")
    assert "reference_fn = getattr(importlib.import_module('mymod'), 'attn_reference_fp32')" in b3
    assert "baseline_fn = getattr(importlib.import_module('mymod'), 'attn_cudnn')" in b3
    assert "ROTATE = ('k', 'v')" in b3
    assert "def reference(x, k, v):" in b3
    assert "return reference_fn(x.float(), k.float(), v.float()).to(k.dtype)" in b3
    assert "reference_name='mymod:attn_reference_fp32 in fp32'" in b3
    assert "reference_fn = baseline_fn" in baseline  # the default when --reference is absent
    # Derived inputs: derive() turns the raw random tensors into what the call takes (a quantizer),
    # the reference gets them as they are, and min_bytes sizes the rotation.
    r4 = new_target(
        "int4",
        "paths:int4pack_mm",
        "8192",
        extra=["w:8192x8192"],
        rotate=["w"],
        out_dir=str(tmp_path),
        reference="paths:reference_fp32",
        derive="paths:quantize",
        inputs="x,w_q,scales",
        min_bytes=35684352,
        flops=2 * 8192 * 8192,
    )
    assert "error" not in r4, r4
    b4 = Path(r4["files"]["baseline"]).read_text(encoding="utf-8")
    c4 = Path(r4["files"]["candidate"]).read_text(encoding="utf-8")
    ast.parse(b4)
    ast.parse(c4)
    assert "derive_fn = getattr(importlib.import_module('paths'), 'quantize')" in b4
    assert "SHAPES = {'x': (8192,), 'w': (8192, 8192)}  # raw random inputs, before derive()" in b4
    assert "INPUTS = ('x', 'w_q', 'scales')" in b4
    assert "MIN_BYTES = 35684352" in b4
    assert "def reference(x, w_q, scales):" in b4
    assert (
        "return reference_fn(x, w_q, scales).to(TARGET.dtype)" in b4
    )  # no .float(): codes stay codes
    assert "min_bytes=MIN_BYTES" in b4
    assert "derive=derive_fn, derive_name='paths:quantize'" in b4
    assert "reference_name='paths:reference_fp32 on the derived inputs'" in b4
    assert "def int4_candidate(x, w_q, scales):" in c4
    assert "return baseline_fn(x, w_q, scales)" in c4
    assert r4["derive"] == {"function": "paths:quantize", "inputs": ["x", "w_q", "scales"]}
    assert r4["min_bytes"] == 35684352
    assert r4["inputs"] == {"x": [8192], "w": [8192, 8192]}
    # The list form of inputs and the file form of derive; without min_bytes the knob is still
    # there, as None. min_bytes alone (no derive) adds only its line.
    r5 = new_target(
        "int4f",
        f"{user}:fused",
        "8192",
        extra=["w:8192x8192"],
        rotate=["w"],
        out_dir=str(tmp_path),
        reference=f"{user}:fused",
        derive=f"{user}:fused",
        inputs=["x", "w_q"],
    )
    assert "error" not in r5, r5
    b5 = Path(r5["files"]["baseline"]).read_text(encoding="utf-8")
    assert b5.count("exec_module") == 1  # one file named three times is loaded once
    assert "derive_fn = getattr(_hk_user_mykernels, 'fused')" in b5
    assert "INPUTS = ('x', 'w_q')" in b5
    assert "derive_name='mykernels.py:fused'" in b5
    assert "MIN_BYTES = None  #" in b5
    assert "min_bytes=MIN_BYTES" in b5
    assert "min_bytes" not in r5
    r6 = new_target("mb", "torch:relu", "16", out_dir=str(tmp_path), min_bytes=64)
    b6 = Path(r6["files"]["baseline"]).read_text(encoding="utf-8")
    assert "MIN_BYTES = 64  # bytes one call must move (reads + output); sizes the rotation K" in b6
    assert "min_bytes=MIN_BYTES" in b6
    assert "derive" not in b6
    assert "INPUTS" not in b6
    # Without --derive nothing changes.
    assert "derive" not in baseline
    assert "INPUTS" not in baseline
    assert "MIN_BYTES" not in baseline
    assert "min_bytes" not in baseline
    assert ".to(x.dtype)" in baseline
    files["contract"].write_text("# stale\nPROTOCOL = 2\n", encoding="utf-8")
    stale = new_target("other", "torch:relu", "16", out_dir=str(tmp_path))
    assert "error" in stale
    assert "differs" in stale["error"]


def test_new_target_binds_every_function_from_one_load_per_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lib = tmp_path / "nvfp4_lib.py"
    lib.write_text(
        "LOADS = []\nLOADS.append(1)\n"
        "def gemm(a, b): return a\ndef ref(a, b): return a\ndef quantize(raw): return raw\n"
    )
    other = tmp_path / "sub" / "nvfp4_lib.py"  # same stem, different file: its own module
    other.parent.mkdir()
    other.write_text("def quantize(raw): return raw\n")
    r = new_target(
        "nvfp4",
        f"{lib}:gemm",
        "128x64",
        extra=["w:128x64"],
        rotate=["x", "w"],
        out_dir=str(tmp_path),
        reference=f"{lib}:ref",
        derive=f"{lib}:quantize",
        inputs="a,b",
    )
    assert "error" not in r, r
    text = Path(r["files"]["baseline"]).read_text(encoding="utf-8")
    assert text.count("exec_module") == 1
    assert "import importlib\n" not in text  # nothing is imported by module name
    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))
    scope: dict[str, Any] = {}
    exec(text[: text.index("from _hotkernel_contract")], scope)  # noqa: S102 -- generated code
    sys.modules.pop("_hk_user_nvfp4_lib")
    module = scope["baseline_fn"].__globals__
    assert module is scope["reference_fn"].__globals__ is scope["derive_fn"].__globals__
    assert module["LOADS"] == [1]
    two = new_target(
        "two", f"{lib}:gemm", "16", out_dir=str(tmp_path), reference=f"{other}:quantize"
    )
    text = Path(two["files"]["baseline"]).read_text(encoding="utf-8")
    assert text.count("exec_module") == 2
    assert "reference_fn = getattr(_hk_user_nvfp4_lib_1, 'quantize')" in text


def test_new_target_rejects_bad_input() -> None:
    assert "error" in new_target("Bad-Name", "torch:relu", "16")
    assert "error" in new_target("ok", "torchrelu", "16")  # no colon
    assert "error" in new_target("ok", "torch:relu", "16x0")
    assert "error" in new_target("ok", "torch:relu", "16", extra=["noshape"])
    assert "error" in new_target("ok", "torch:relu", "16", rotate=["y"])
    # derive needs inputs and a separate reference; inputs needs derive; min_bytes is a byte count.
    assert "needs --inputs" in new_target("ok", "m:f", "16", derive="m:d", reference="m:r")["error"]
    assert "needs --reference" in new_target("ok", "m:f", "16", derive="m:d", inputs="a,b")["error"]
    assert (
        "only goes with --derive"
        in new_target("ok", "m:f", "16", inputs="a,b", reference="m:r")["error"]
    )
    assert (
        "duplicate"
        in new_target("ok", "m:f", "16", derive="m:d", inputs="a,a", reference="m:r")["error"]
    )
    assert (
        "bad input name"
        in new_target("ok", "m:f", "16", derive="m:d", inputs="1a", reference="m:r")["error"]
    )
    assert "error" in new_target("ok", "m:f", "16", derive="m:d", inputs=" , ", reference="m:r")
    assert "error" in new_target("ok", "m:f", "16", derive="nocolon", inputs="a", reference="m:r")
    assert "error" in new_target("ok", "m:f", "16", min_bytes=0)


def test_new_target_tool_passes_derive_through(tmp_path: Path) -> None:
    r = new_target(
        "q",
        "m:f",
        "16",
        extra=["w:16x16"],
        rotate=["w"],
        out_dir=str(tmp_path),
        reference="m:r",
        derive="m:d",
        inputs=["x", "codes"],
        min_bytes=128,
    )
    assert "error" not in r, r
    assert r["derive"] == {"function": "m:d", "inputs": ["x", "codes"]}
    assert r["min_bytes"] == 128
    assert "def q_candidate(x, codes):" in Path(r["files"]["candidate"]).read_text(encoding="utf-8")
