#!/usr/bin/env -S uv run --offline --no-project --script
"""Run the HotKernel vLLM worker in a pinned local image, with no network or server."""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

# The multi-platform manifest of vllm/vllm-openai:v0.36.0.
IMAGE = "vllm/vllm-openai@sha256:690e6f539ad5745f0637f6eb0aff180733778e80c3a15fbed66952b131456aa2"
_ENV = (
    "PYTHONHASHSEED",
    "HF_HUB_OFFLINE",
    "TRANSFORMERS_OFFLINE",
    "VLLM_NO_USAGE_STATS",
    "VLLM_DO_NOT_TRACK",
    "DO_NOT_TRACK",
    "VLLM_WORKER_MULTIPROC_METHOD",
    "TOKENIZERS_PARALLELISM",
    "TORCHINDUCTOR_COMPILE_THREADS",
    "MAX_JOBS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
)


def _mount(source: Path, target: str, *, writable: bool = False) -> list[str]:
    if "," in str(source) or "," in target:
        msg = "Docker bind mounts require paths without commas."
        raise ValueError(msg)
    spec = f"type=bind,src={source},dst={target}"
    return ["--mount", spec if writable else spec + ",readonly"]


def _snapshot_files(model: Path) -> list[str]:
    """Bind each referenced blob at its first hop, including deduplicated weights."""
    if model.parent.name != "snapshots":
        return []
    repository = model.parent.parent
    blobs = repository / "blobs"
    shared = repository.parent / "blobs"
    files: dict[Path, Path] = {}
    for link in model.rglob("*"):
        if not link.is_symlink():
            continue
        target = Path(os.path.normpath(link.parent / link.readlink()))
        if target.is_relative_to(model):
            continue
        source = link.resolve(strict=True)
        if (
            not (target.is_relative_to(blobs) or target.is_relative_to(shared))
            or not (source.is_relative_to(blobs) or source.is_relative_to(shared))
            or not source.is_file()
        ):
            msg = "Snapshot links must point to files in the model cache."
            raise ValueError(msg)
        files[target] = source
    return [arg for target, source in sorted(files.items()) for arg in _mount(source, str(target))]


def _nsight(output: Path) -> list[str]:
    """Run nsys in the container namespace with its own private export directory."""
    exe = os.environ.get("HOTKERNEL_NSYS") or shutil.which("nsys")
    target = Path(exe).resolve().parent if exe is not None else None
    if target is None or not target.name.startswith("target-linux-"):
        msg = "Nsight Systems executable not found in a Linux target directory."
        raise RuntimeError(msg)
    host = target.with_name(target.name.replace("target-", "host-", 1))
    if target.name == "target-linux-sbsa-armv8" and not host.is_dir():
        host = target.with_name("host-linux-armv8")
    root = "/opt/hotkernel/nsight"
    return [
        *_mount(target, f"{root}/{target.name}"),
        *_mount(host.resolve(strict=True), f"{root}/{host.name}"),
        *_mount(output.absolute().with_suffix(".nsight"), "/response.nsight", writable=True),
        f"--env=HOTKERNEL_NSYS={root}/{target.name}/nsys",
    ]


def command(worker: Path, request: Path, output: Path) -> list[str]:
    """Keep the model identity and request paths identical across Python and Docker."""
    plan = json.loads(request.read_bytes())
    if plan["engine"] != "vllm":
        msg = "This launcher only supports vLLM."
        raise ValueError(msg)
    model = Path(plan["model"]).resolve(strict=True)
    workload = Path(plan["workload"]).absolute()
    device = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
    if not device or device == "-1":
        msg = "Select a visible GPU before starting the Docker worker."
        raise ValueError(msg)
    batch_mode = "--env=VLLM_BATCH_INVARIANT"
    if "replay" in plan:
        batch_mode += "=1" if plan["replay"] == "invariant" else "=0"
    plugin: list[str] = []
    if plan.get("settings", {}).get("worker_cls") in (
        "hotkernel_dense.DenseWorker",
        "hotkernel_dense.PrefillWorker",
        "hotkernel_dense.HeadWorker",
        "hotkernel_dense.DecodeWorker",
        "hotkernel_dense.NVFP4Worker",
    ):
        module = Path(__file__).resolve().parents[1] / "src/hotkernel/workers/hotkernel_dense.py"
        plugin = [
            *_mount(module.resolve(strict=True), "/opt/hotkernel/hotkernel_dense.py"),
            "--env=PYTHONPATH=/opt/hotkernel",
        ]
        if plan["settings"].get("additional_config", {}).get("hotkernel_pack_bf16"):
            packing = module.with_name("hotkernel_packing.py").resolve(strict=True)
            plugin.extend(_mount(packing, "/opt/hotkernel/hotkernel_packing.py"))
            if plan["settings"].get("speculative_config", {}).get("method") == "suffix":
                lookahead = module.with_name("hotkernel_lookahead.py").resolve(strict=True)
                plugin.extend(_mount(lookahead, "/opt/hotkernel/hotkernel_lookahead.py"))
                if head := plan["settings"]["additional_config"].get("hotkernel_draft_head"):
                    draft = Path(head).resolve(strict=True)
                    if draft.suffix != ".safetensors" or str(draft) != head or not draft.is_file():
                        msg = "Invalid draft head mount."
                        raise ValueError(msg)
                    plugin.extend(_mount(draft, head))
    args = [
        "run",
        "--rm",
        "--init",
        "--pull=never",
        "--network=none",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--shm-size=2g",
        "--gpus",
        f"device={device}",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "--workdir=/tmp",
        "--env=HOME=/tmp",
        "--env=VLLM_HOST_IP=127.0.0.1",
        "--env=HF_HOME=/tmp/huggingface",
        "--env=VLLM_CACHE_ROOT=/tmp/vllm-cache",
        "--env=GLOO_SOCKET_IFNAME=lo",
        "--env=NCCL_SOCKET_IFNAME=lo",
        batch_mode,
        *plugin,
        *(_nsight(output) if plan.get("nsight") else []),
        *(f"--env={key}" for key in _ENV if key in os.environ),
        *_mount(worker.resolve(strict=True), "/worker.py"),
        *_mount(request.absolute(), "/request.json"),
        *_mount(workload, str(workload)),
        *_mount(model, str(model)),
        *_snapshot_files(model),
        *_mount(output.absolute(), "/response.json", writable=True),
    ]
    return [
        *args,
        "--entrypoint=timeout",
        IMAGE,
        "--kill-after=5s",
        str(plan["timeout_s"]),
        "python3",
        "/worker.py",
        "/request.json",
        "/response.json",
    ]


def main() -> None:
    """Act as HOTKERNEL_VLLM_PYTHON for one isolated serving trial."""
    docker = shutil.which("docker")
    if docker is None:
        msg = "Docker is required on the GPU host."
        raise SystemExit(msg)
    worker, request, output = map(Path, sys.argv[1:])
    args = command(worker, request, output)
    output.touch(mode=0o600, exist_ok=False)
    os.execv(docker, [docker, *args])  # noqa: S606 -- fixed executable and image, no shell


if __name__ == "__main__":
    main()
