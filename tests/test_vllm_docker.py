"""Check the opt-in image launcher without requiring a Docker daemon."""

from __future__ import annotations

import json
import runpy
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from collections.abc import Callable

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "vllm_docker.py"


@pytest.fixture
def launch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[[], list[str]]:
    """Create a local snapshot layout and a sandboxed trial plan."""
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    cache = tmp_path / "test model"
    model = cache / "snapshots" / "revision"
    model.mkdir(parents=True)
    (cache / "blobs").mkdir()
    weights = tmp_path / "blobs" / "ab" / "weights"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"weights")
    (cache / "blobs" / "shard").symlink_to("../../blobs/ab/weights")
    (model / "model.safetensors").symlink_to("../../blobs/shard")
    request = tmp_path / "trial.json"
    request.write_text(
        json.dumps(
            {
                "model": str(model),
                "workload": str(tmp_path / "workload.json"),
                "engine": "vllm",
                "timeout_s": 600,
            }
        ),
        encoding="utf-8",
    )
    command = runpy.run_path(str(_SCRIPT))["command"]
    return lambda: list(command(_SCRIPT, request, tmp_path / "response.json"))


def test_image_is_pinned_offline_and_restricts_writes(
    launch: Callable[[], list[str]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    monkeypatch.setenv("HF_TOKEN", "must-stay-on-host")
    argv = launch()
    assert "--network=none" in argv
    assert "--pull=never" in argv
    assert "--rm" in argv
    assert "--env=VLLM_BATCH_INVARIANT" in argv
    assert "HF_TOKEN" not in " ".join(argv)
    assert "must-stay-on-host" not in " ".join(argv)
    assert argv[argv.index("--gpus") + 1] == "device=2"
    assert argv[argv.index("--entrypoint=timeout") + 1].startswith("vllm/vllm-openai@sha256:")
    mounts = [argv[i + 1] for i, item in enumerate(argv) if item == "--mount"]
    assert len(mounts) == 6
    assert (
        f"type=bind,src={tmp_path}/blobs/ab/weights,dst={tmp_path}/test model/blobs/shard,readonly"
        in mounts
    )
    assert [m for m in mounts if not m.endswith(",readonly")] == [
        f"type=bind,src={tmp_path}/response.json,dst=/response.json"
    ]
    assert argv[-5:] == ["600", "python3", "/worker.py", "/request.json", "/response.json"]


@pytest.mark.parametrize("replay", ["invariant", "fixed", "continuous"])
@pytest.mark.parametrize("inherited", [None, "0", "1"])
def test_replay_plan_controls_invariance_inside_container(
    launch: Callable[[], list[str]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    replay: str,
    inherited: str | None,
) -> None:
    if inherited is None:
        monkeypatch.delenv("VLLM_BATCH_INVARIANT", raising=False)
    else:
        monkeypatch.setenv("VLLM_BATCH_INVARIANT", inherited)
    request = tmp_path / "trial.json"
    plan = json.loads(request.read_bytes())
    plan["replay"] = replay
    request.write_text(json.dumps(plan), encoding="utf-8")
    flags = [arg for arg in launch() if arg.startswith("--env=VLLM_BATCH_INVARIANT")]
    value = "1" if replay == "invariant" else "0"
    assert flags == [f"--env=VLLM_BATCH_INVARIANT={value}"]


@pytest.mark.parametrize("device", ["", "-1"])
def test_no_implicit_gpu_when_disabled(
    launch: Callable[[], list[str]], monkeypatch: pytest.MonkeyPatch, device: str
) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", device)
    with pytest.raises(ValueError, match="visible GPU"):
        launch()


def test_docker_mount_spec_rejects_path_separator(
    launch: Callable[[], list[str]], tmp_path: Path
) -> None:
    request = tmp_path / "trial.json"
    data = json.loads(request.read_bytes())
    data["workload"] = str(tmp_path / "workload,other.json")
    request.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="commas"):
        launch()


def test_worker_refuses_snapshot_links_outside_cache(
    launch: Callable[[], list[str]], tmp_path: Path
) -> None:
    blob = tmp_path / "test model" / "blobs" / "shard"
    blob.unlink()
    blob.symlink_to(tmp_path / "trial.json")
    with pytest.raises(ValueError, match="model cache"):
        launch()


@pytest.mark.parametrize(
    "worker", ["DenseWorker", "PrefillWorker", "HeadWorker", "DecodeWorker", "NVFP4Worker"]
)
def test_only_projection_trials_mount_the_fixed_worker_module(
    launch: Callable[[], list[str]], tmp_path: Path, worker: str
) -> None:
    request = tmp_path / "trial.json"
    plan = json.loads(request.read_bytes())
    plan["settings"] = {"worker_cls": f"hotkernel_dense.{worker}"}
    plan["replay"] = "invariant"
    request.write_text(json.dumps(plan), encoding="utf-8")
    argv = launch()
    source = _SCRIPT.parents[1] / "src/hotkernel/workers/hotkernel_dense.py"
    assert f"type=bind,src={source},dst=/opt/hotkernel/hotkernel_dense.py,readonly" in argv
    assert "--env=PYTHONPATH=/opt/hotkernel" in argv
    assert not any("hotkernel_packing" in entry for entry in argv)
    plan["settings"]["additional_config"] = {"hotkernel_pack_bf16": True}
    request.write_text(json.dumps(plan), encoding="utf-8")
    packed = source.with_name("hotkernel_packing.py")
    assert f"type=bind,src={packed},dst=/opt/hotkernel/hotkernel_packing.py,readonly" in launch()
    assert not any("hotkernel_lookahead" in entry for entry in launch())
    plan["settings"]["speculative_config"] = {"method": "suffix"}
    request.write_text(json.dumps(plan), encoding="utf-8")
    helper = source.with_name("hotkernel_lookahead.py")
    assert f"type=bind,src={helper},dst=/opt/hotkernel/hotkernel_lookahead.py,readonly" in launch()

    plan["settings"] = {"worker_cls": "hotkernel_dense.Unknown"}
    request.write_text(json.dumps(plan), encoding="utf-8")
    assert not any("hotkernel_dense" in item or "PYTHONPATH" in item for item in launch())


@pytest.mark.parametrize(
    ("target", "host"),
    [("target-linux-x64", "host-linux-x64"), ("target-linux-sbsa-armv8", "host-linux-armv8")],
)
def test_nsight_runs_inside_the_image_with_private_exports(
    launch: Callable[[], list[str]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    target: str,
    host: str,
) -> None:
    for part in (host, target):
        (tmp_path / part).mkdir()
    exe = tmp_path / target / "nsys"
    exe.touch()
    monkeypatch.setenv("HOTKERNEL_NSYS", str(exe))
    assert not any("nsight" in a for a in launch() if a.startswith("--env"))
    request = tmp_path / "trial.json"
    plan = json.loads(request.read_bytes())
    plan["nsight"] = True
    request.write_text(json.dumps(plan), encoding="utf-8")
    argv = launch()
    assert f"--env=HOTKERNEL_NSYS=/opt/hotkernel/nsight/{target}/nsys" in argv
    mounts = [argv[i + 1] for i, item in enumerate(argv) if item == "--mount"]
    for part in (host, target):
        mount = f"type=bind,src={tmp_path}/{part},dst=/opt/hotkernel/nsight/{part},readonly"
        assert mount in mounts
    assert f"type=bind,src={tmp_path}/response.nsight,dst=/response.nsight" in mounts
    assert "--network=none" in argv
    assert "--cap-drop=ALL" in argv
