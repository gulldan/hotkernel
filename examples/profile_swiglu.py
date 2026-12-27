"""Capture warmed SwiGLU calls with Nsight Systems or Nsight Compute."""

import torch
from swiglu_model import prepare_profile


def main() -> None:
    """Keep model setup and warmup outside the CUDA profiler capture range."""
    with torch.inference_mode():
        call = prepare_profile()
        for _ in range(5):
            call()
        torch.cuda.synchronize()

        runtime = torch.cuda.cudart()
        torch.cuda.check_error(runtime.cudaProfilerStart())
        try:
            with torch.cuda.nvtx.range("hotkernel:timed"):
                for _ in range(10):
                    call()
                torch.cuda.synchronize()
        finally:
            torch.cuda.check_error(runtime.cudaProfilerStop())


if __name__ == "__main__":
    main()
