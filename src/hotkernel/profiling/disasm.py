"""Disassemble a kernel to SASS or PTX: a binary, a .ptx file or the newest Triton-cache match."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from hotkernel.runtime import process, toolchain


def disasm(
    target: str, level: str = "sass", kernel: str = "", max_lines: int = 1500
) -> dict[str, Any]:
    """Disassemble a kernel.

    target is a .cubin/.ptx/.so/executable path, or 'triton-cache' to search ~/.triton/cache (and
    TRITON_CACHE_DIR) for the most recent kernel whose name contains `kernel`. level: 'sass'
    (via cuobjdump -sass) or 'ptx' (cuobjdump -ptx / the .ptx file). A real kernel is 500-3000
    SASS lines; max_lines<=0 returns all of them. A kernel named exactly `kernel` wins over
    longer names that contain it; the next newest matches, such as other specializations of the
    same kernel, come back in `other_matches`; pass one as target to read it.
    """
    others: list[str] = []
    if target == "triton-cache":
        roots = [Path(os.environ.get("TRITON_CACHE_DIR", Path.home() / ".triton" / "cache"))]
        cands: list[Path] = []
        for root in roots:
            if root.exists():
                ext = "*.cubin" if level == "sass" else "*.ptx"
                cands += [p for p in root.rglob(ext) if kernel in p.stem]
        cands = [p for p in cands if p.stem == kernel] or cands  # foo before foo_rows
        if not cands:
            return {
                "error": f"no cached Triton {level} found for kernel '{kernel}'",
                "searched": [str(r) for r in roots],
            }
        cands.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        path, others = cands[0], [str(p) for p in cands[1:11]]
    else:
        path = Path(target)
        if not path.exists():
            return {"error": f"no such file: {target}"}
    if level == "ptx" and path.suffix == ".ptx":
        text = path.read_text()
    else:
        exe = toolchain.which_or_error("cuobjdump")
        if isinstance(exe, dict):
            return exe
        flag = "-sass" if level == "sass" else "-ptx"
        # SASS for a real kernel is hundreds of KB; keep all of it, max_lines trims below.
        r = process.run([exe, flag, str(path)], max_out=50_000_000)
        if "error" in r or r["returncode"] != 0:
            return {"error": "cuobjdump failed", "detail": r}
        text = r["stdout"]
    lines = text.splitlines()
    keep = len(lines) if max_lines <= 0 else max_lines
    return {
        "path": str(path),
        "level": level,
        "n_lines": len(lines),
        "text": "\n".join(lines[:keep]),
        "truncated": len(lines) > keep,
        **(
            {"note": f"showing {keep} of {len(lines)} lines; pass max_lines=0 for all"}
            if len(lines) > keep
            else {}
        ),
        **(
            {
                "other_matches": others,
                "match_note": "several cached kernels match; this is the newest, "
                "other_matches lists the next newest",
            }
            if others
            else {}
        ),
    }
