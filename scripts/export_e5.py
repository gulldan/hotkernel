"""Export a local multilingual E5 checkpoint to standard ONNX or a TensorRT plan."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import onnx
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from e5_export import build_onnx
from e5_model import load_model


def main() -> None:
    """Build the token-to-vector encoder without exporting the tokenizer or retrieval index."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Local checkpoint directory.")
    parser.add_argument("--output", type=Path, required=True, help="Unused .onnx or .plan path.")
    parser.add_argument("--precision", choices=("fp32", "fp16"), default="fp32")
    parser.add_argument("--max-batch", type=int, help="Maximum TensorRT batch size (default 16).")
    args = parser.parse_args()
    plan = args.output.suffix == ".plan"
    if not plan and args.output.suffix != ".onnx":
        parser.error("Use a .plan or .onnx file")
    if args.max_batch is not None and (not plan or args.max_batch < 1):
        parser.error("--max-batch requires .plan output and a positive integer")
    if args.output.exists():
        parser.error("Choose an unused output path")
    with torch.inference_mode():
        data = build_onnx(load_model(args.model), args.precision)
    onnx.checker.check_model(data)
    if plan:
        from e5_tensorrt import build_plan  # noqa: PLC0415 -- optional CUDA toolchain

        data = build_plan(data, args.max_batch or 16)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as output:
        output.write(data)
    print(f"Exported {args.precision.upper()} to {args.output} ({len(data):,} bytes)")


if __name__ == "__main__":
    main()
