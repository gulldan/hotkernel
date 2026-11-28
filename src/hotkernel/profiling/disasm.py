"""Disassemble a kernel to SASS or PTX: a binary, a .ptx file or the newest kernel-cache match."""

from __future__ import annotations

import collections
import contextlib
import json
import os
import re
import sqlite3
import struct
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from hotkernel.runtime import process, toolchain

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterator

    Entries = Iterator[tuple[str, list[str], float]]

_TRITON_META = ("num_warps", "num_stages", "num_ctas", "maxnreg", "shared")
_MAX_OTHERS = 20
_TOP_LINES = 10
_SHT_SYMTAB, _SHT_DYNSYM, _STT_FUNC = 2, 11, 2
# The guard predicate and opcode of a SASS line: /*0a30*/ [@!P0] HMMA.16816.F32.BF16 R24, ...
_OPCODE = re.compile(r"^\s*/\*[0-9a-f]+\*/\s+(?:@!?(U?P\w*)\s+)?([A-Z]\w*(?:\.\w+)*)")
# PT is always true: @PT runs always and @!PT never, so neither is a runtime condition.
_CONSTANT_PREDICATES = (None, "PT", "UPT")
# Opcode families of the per-architecture instruction tables (CUDA Binary Utilities 13.5,
# section 4), matched on the opcode's root, the part before the first dot. The first four are
# counted by root, the last two by the whole opcode, whose suffix names the function or types.
_ROOT_FAMILIES: dict[str, Callable[[str], bool]] = {
    "tma": lambda root: root.startswith(("UTMA", "UBLK")),
    "async_copies": lambda root: root in {"LDGSTS", "LDGDEPBAR", "DEPBAR"},
    "shared_matrix": lambda root: root in {"LDSM", "STSM"},
    "sync": lambda root: root in {"BAR", "WARPSYNC"} or "SYNCS" in root or "CGABAR" in root,
}
_OPCODE_FAMILIES: dict[str, Callable[[str], bool]] = {
    "special_functions": lambda root: root == "MUFU",
    "conversions": lambda root: re.fullmatch(r"[FI]2[FI]P?|FRND", root) is not None,
}
_WIDTH_CLASSES = ("LDG", "STG", "LDS", "STS", "LDGSTS")
# An access-width token of a load or store suffix: LDG.E.128, LDS.U8, STG.E.S16; none means 32.
_WIDTH = re.compile(r"[US]?(8|16|32|64|128|256)")
_RESOURCES = ("REG", "STACK", "SHARED", "LOCAL")
# nvdisasm -gi puts the innermost location first and the kernel's own line, which is not
# "inlined at" anything, last: //## File "/path/k.py", line 49
_LINE = re.compile(r'//## File "([^"]+)", line (\d+)')
# Element-type tokens of an MMA opcode suffix, named as hotkernel names types; a block-scale
# token prefixes the name (E2M1 with UE4M3 scales is nvfp4, with UE8M0 or E8 scales mxfp4).
_ELEMENT_TOKENS = {
    "E2M1": "fp4",
    "E2M3": "fp6",
    "E3M2": "fp6",
    "E4M3": "fp8",
    "E5M2": "fp8",
    "BF16": "bf16",
    "TF32": "tf32",
    "S8": "int8",
    "U8": "int8",
    "S4": "int4",
    "U4": "int4",
}
_SCALE_TOKENS = {"UE4M3": "nv", "UE8M0": "mx", "E8": "mx"}
# sm_100/103/110 tcgen05 opcodes keep their input types in the instruction descriptor
# (idesc[...]), not in the opcode, so the family names the kind (cuBLASDx Blackwell performance
# guide). UTCOMMA is nvfp4 with .4X (e4m3 scales per 16) and mxfp4 without.
_TCGEN05_KINDS = {"UTCHMMA": "fp16/bf16/tf32", "UTCQMMA": "fp8/fp6/fp4", "UTCIMMA": "int8"}
_NO_TENSOR_CORE = "no tensor-core instructions: the math runs on CUDA cores or is emulated"
_TCGEN05_NOTE = (
    "UTC*MMA opcodes keep their types in the instruction descriptor, so tensor_core_types "
    "names the family's kind; the type you intended inside that kind is a match"
)
_UNKNOWN_NOTE = (
    "unknown: an MMA opcode whose type this summary cannot read; it still runs on the tensor "
    "cores, so it is not emulation"
)
_WIDTH_NOTE = (
    "access_width_bits is the bits one thread moves per instruction: it shows vectorization, "
    "not coalescing, which depends on the warp's addresses at run time (ncu sectors per request)"
)


def disasm(
    target: str, level: str = "sass", kernel: str = "", max_lines: int = 1500
) -> dict[str, Any]:
    """Disassemble a kernel.

    target is a .cubin/.ptx/.so/executable path, or 'cache' to search every kernel cache for
    the newest kernel whose name contains `kernel`: Triton (TRITON_CACHE_DIR or ~/.triton/cache,
    which also holds Gluon and Helion kernels), CuTe DSL (CUTE_DSL_DUMP_DIR, written only with
    CUTE_DSL_KEEP=cubin), TileLang (TILELANG_CACHE_DIR or ~/.tilelang/cache), cuTile
    (CUDA_TILE_CACHE_DIR or ~/.cache/cutile-python, cubins inside cache.db) and torch C++
    extensions (TORCH_EXTENSIONS_DIR or ~/.cache/torch_extensions). level: 'sass' (via
    cuobjdump -sass) or 'ptx' (cuobjdump -ptx / the .ptx file; TileLang and cuTile keep no PTX).
    A real kernel is 500-3000 SASS lines; max_lines<=0 returns all of them. A kernel named
    exactly `kernel` wins over longer names that contain it. `match` names the cache, the path
    and the time it was written, plus for Triton num_warps, num_stages, shared bytes and the
    tensor-descriptor block sizes; `other_matches` lists the next newest the same way (every
    config of one Triton kernel shares its name). Pass one's path as target to read it.
    For SASS, `sass_summary` counts the instructions in the binary (static: a loop body counts
    once). `facts` says first whether TMA and cp.async are used and how much local memory.
    `tensor_core_ops` and `tensor_core_types` count the MMA-family opcodes and the input type
    their suffix names; with none, the math runs on CUDA cores or is emulated. On sm_100/103/110
    the UTC*MMA opcodes keep their types in the instruction descriptor, so the type is the
    family's kind (fp16/bf16/tf32, fp8/fp6/fp4, int8, nvfp4 or mxfp4). Then, by opcode root:
    `tma` (UTMA*/UBLK*: TMA loads, stores, bulk copies, prefetches), `async_copies` (LDGSTS is
    cp.async; LDGDEPBAR and DEPBAR are dependency barriers), `shared_matrix` (LDSM/STSM), `sync`
    (BAR, UCGABAR* cluster barriers, SYNCS* mbarriers, WARPSYNC); by whole opcode:
    `special_functions` (MUFU.EX2, .RSQ, ...) and `conversions` (F2F, F2I, I2F, I2I and the
    packed F2FP/I2FP forms, often the dequantization cost). `access_width_bits` counts
    LDG/STG/LDS/STS/LDGSTS by bits per thread: it shows vectorization, not coalescing, which ncu
    measures as sectors per request. `predicated` is the fraction of instructions under a
    predicate (@P0, @!UP1; not the constant @!PT). `local_memory_ops` counts STL/LDL: register
    spills or stack arrays (ptxas -v tells which). `resources` is cuobjdump -res-usage per
    kernel: REG registers per thread, STACK and LOCAL bytes per thread, static SHARED bytes per
    block (not dynamic shared memory, which Triton's match lists as `shared`), CONSTANT[bank]
    bytes. When the cubin has line info (Triton always; nvcc with -lineinfo), `source_lines`
    lists the 10 source lines with the most instructions, inlined code at the kernel's line.
    """
    match: dict[str, Any] = {}
    found: list[dict[str, Any]] = []
    if target == "cache":
        found, searched, errors = _find(kernel, level)
        if not found:
            return {
                "error": f"no cached {level} found for kernel '{kernel}'",
                "searched": searched,
                **({"cache_errors": errors} if errors else {}),
            }
        match = found[0]
        target = str(match["path"])
    summary: dict[str, Any] = {}
    with _readable(target) as path:
        if path is None:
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
            if level == "sass":
                nvdisasm = toolchain.which_or_error("nvdisasm")
                summary["sass_summary"] = sass_summary(
                    text,
                    _stdout([exe, "-res-usage", str(path)]),
                    _stdout([nvdisasm, "-gi", "-c", str(path)])
                    if isinstance(nvdisasm, str)
                    else "",
                )
    lines = text.splitlines()
    keep = len(lines) if max_lines <= 0 else max_lines
    return {
        "path": target,
        "level": level,
        **({"match": match} if match else {}),
        "n_lines": len(lines),
        **summary,
        "text": "\n".join(lines[:keep]),
        "truncated": len(lines) > keep,
        **(
            {"note": f"showing {keep} of {len(lines)} lines; pass max_lines=0 for all"}
            if len(lines) > keep
            else {}
        ),
        **(
            {
                "n_matches": len(found),
                "other_matches": found[1 : _MAX_OTHERS + 1],
                "match_note": "several cached kernels match; this is the newest, "
                "other_matches lists the next newest; pass one's path as target to read it",
            }
            if len(found) > 1
            else {}
        ),
    }


def sass_summary(sass: str, res_usage: str = "", line_info: str = "") -> dict[str, Any]:
    """Count SASS instructions by family; add `cuobjdump -res-usage` and `nvdisasm -gi` facts."""
    guarded = [
        (m[1] not in _CONSTANT_PREDICATES, m[2])
        for line in sass.splitlines()
        if (m := _OPCODE.match(line))
    ]
    opcodes = collections.Counter(op for _, op in guarded)
    roots: collections.Counter[str] = collections.Counter()
    widths: dict[str, collections.Counter[int]] = {}
    for op, n in opcodes.items():
        root, *tokens = op.split(".")
        roots[root] += n
        if root in _WIDTH_CLASSES:
            bits = next((int(w[1]) for t in tokens if (w := _WIDTH.fullmatch(t))), 32)
            widths.setdefault(root, collections.Counter())[bits] += n
    mma = {op: n for op, n in opcodes.most_common() if op.split(".")[0].endswith("MMA")}
    types: collections.Counter[str] = collections.Counter()
    for op, n in mma.items():
        types[_mma_type(op)] += n
    families = {
        name: {r: n for r, n in roots.most_common() if keep(r)}
        for name, keep in _ROOT_FAMILIES.items()
    } | {
        name: {op: n for op, n in opcodes.most_common() if keep(op.split(".")[0])}
        for name, keep in _OPCODE_FAMILIES.items()
    }
    local = {k: roots[k] for k in ("STL", "LDL")}
    resources = _resources(res_usage)
    stack = max((r.get("STACK", 0) for r in resources), default=None)
    lines = _source_lines(line_info)
    notes = [
        note
        for note, applies in (
            (_NO_TENSOR_CORE, not mma),
            (_TCGEN05_NOTE, any(op.startswith("UTC") for op in mma)),
            (_UNKNOWN_NOTE, "unknown" in types),
            (_WIDTH_NOTE, bool(widths)),
        )
        if applies
    ]
    return {
        "facts": [
            _used("TMA", families["tma"]),
            _used("cp.async", {k: n for k, n in families["async_copies"].items() if k == "LDGSTS"}),
            f"local memory: {sum(local.values())} ops"
            + ("" if stack is None else f" / stack {stack} bytes"),
        ],
        "tensor_core_ops": mma,
        "tensor_core_types": dict(types),
        "instructions": len(guarded),
        "predicated": round(sum(g for g, _ in guarded) / len(guarded), 3) if guarded else 0.0,
        **families,
        "access_width_bits": {
            k: dict(sorted(widths[k].items())) for k in _WIDTH_CLASSES if k in widths
        },
        "local_memory_ops": local,
        **({"resources": resources[:_TOP_LINES]} if resources else {}),
        **({"resources_total": len(resources)} if len(resources) > _TOP_LINES else {}),
        **({"source_lines": lines} if lines else {}),
        **({"note": "; ".join(notes)} if notes else {}),
    }


def _used(name: str, counts: dict[str, int]) -> str:
    """Say whether a family's instructions appear, and how many of each."""
    listed = ", ".join(f"{op} {n}" for op, n in counts.items())
    return f"{name} used: " + (f"yes ({listed})" if counts else "no")


def _resources(text: str) -> list[dict[str, Any]]:
    """Read each kernel's registers and memory from `cuobjdump -res-usage` output."""
    out: list[dict[str, Any]] = []
    arch, name = "", ""
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("arch = "):
            arch = s.removeprefix("arch = ")
        elif s.startswith("Function ") and s.endswith(":"):
            name = s.removeprefix("Function ").removesuffix(":")
        elif name and s.startswith("REG:"):
            counts = {
                k: int(v)
                for k, v in re.findall(r"([A-Z]+(?:\[\d+\])?):(\d+)", s)
                if k in _RESOURCES or k.startswith("CONSTANT")
            }
            out.append({"kernel": name[:160], **({"arch": arch} if arch else {}), **counts})
            name = ""
    return out


def _source_lines(text: str) -> dict[str, int]:
    """Count instructions per source line of `nvdisasm -gi`, inlined code at the kernel's line."""
    counts: collections.Counter[str] = collections.Counter()
    where = ""
    for line in text.splitlines():
        if m := _LINE.search(line):
            if "inlined at" not in line:
                where = f"{m[1]}:{m[2]}"
        elif where and (op := _OPCODE.match(line)) and op[2] != "NOP":
            counts[where] += 1
    return dict(counts.most_common(_TOP_LINES))


def _stdout(cmd: list[str]) -> str:
    """Return a tool's stdout, or '' when it fails (nvdisasm reads a cubin but not a .so)."""
    r = process.run(cmd, max_out=50_000_000)
    return str(r["stdout"]) if r.get("returncode") == 0 else ""


def _mma_type(opcode: str) -> str:
    """Name the input type an MMA opcode's suffix states (HMMA leaves fp16 unsaid, DMMA fp64)."""
    family, *tokens = opcode.split(".")
    if family == "UTCOMMA":
        return "nvfp4" if "4X" in tokens else "mxfp4"
    if family in _TCGEN05_KINDS:
        return _TCGEN05_KINDS[family]
    elements = "/".join(dict.fromkeys(_ELEMENT_TOKENS[t] for t in tokens if t in _ELEMENT_TOKENS))
    if elements:
        return next((_SCALE_TOKENS[t] for t in tokens if t in _SCALE_TOKENS), "") + elements
    if "F64" in tokens or family.startswith("D"):
        return "fp64"
    return "fp16" if family.startswith("H") else "unknown"


def _find(
    kernel: str, level: str
) -> tuple[list[dict[str, Any]], dict[str, str | None], dict[str, str]]:
    """Return the cache matches newest first (exact names only, if any), the roots, and errors."""
    roots = _cache_roots()
    found: list[dict[str, Any]] = []
    errors: dict[str, str] = {}
    for cache, root in roots.items():
        if root is None or not root.is_dir():
            continue
        try:
            for path, names, mtime in _SCANS[cache](root, level):
                hits = [n for n in names if kernel in n]
                if hits:
                    name = kernel if kernel in hits else min(hits, key=len)
                    found.append({"kernel": name, "cache": cache, "path": path, "mtime": mtime})
        except (OSError, sqlite3.Error, ValueError) as e:
            errors[cache] = str(e)
    exact = [m for m in found if m["kernel"] == kernel]
    found = sorted(exact or found, key=lambda m: m["mtime"], reverse=True)
    for m in found:
        m["mtime"] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(m["mtime"]))
        if m["cache"] == "triton":
            m.update(_triton_meta(Path(m["path"]).with_suffix(".json")))
    return found, {c: None if r is None else str(r) for c, r in roots.items()}, errors


def _cache_roots() -> dict[str, Path | None]:
    """Return where each kernel cache lives; None for the CuTe DSL dump when it is off."""
    env, home = os.environ.get, Path.home()
    dump = env("CUTE_DSL_DUMP_DIR", "")
    return {
        "triton": Path(env("TRITON_CACHE_DIR") or home / ".triton" / "cache"),
        "cute-dsl": Path(dump) if dump else None,
        "tilelang": Path(env("TILELANG_CACHE_DIR") or home / ".tilelang" / "cache"),
        "cutile": Path(env("CUDA_TILE_CACHE_DIR") or home / ".cache" / "cutile-python"),
        "torch-extensions": Path(
            env("TORCH_EXTENSIONS_DIR") or home / ".cache" / "torch_extensions"
        ),
    }


def _named_files(root: Path, level: str) -> Entries:
    """List the cubin/ptx files that Triton and CuTe DSL name after their kernel."""
    for p in root.rglob("*.cubin" if level == "sass" else "*.ptx"):
        yield str(p), [p.stem], p.stat().st_mtime


def _tilelang(root: Path, level: str) -> Entries:
    """List TileLang's cubins: each is kernel.cubin, so the names come from its symbol table."""
    if level == "sass":
        for p in root.rglob("cuda-binaries/*/kernel.cubin"):
            yield str(p), _elf_functions(p.read_bytes()), p.stat().st_mtime


def _cutile(root: Path, level: str) -> Entries:
    """List cuTile's cubins: BLOBs in cache.db, with the kernel names in each row's metadata."""
    db = root / "cache.db"
    if level != "sass" or not db.is_file():
        return
    with contextlib.closing(sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True)) as con:
        rows = con.execute("SELECT key, atime, metadata FROM cache").fetchall()
    for key, atime, metadata in rows:
        names = json.loads(metadata or "{}").get("kernel_names", [])
        yield f"{db}#{key}", [str(n) for n in names], float(atime)


def _torch_extensions(root: Path, _level: str) -> Entries:
    """Read kernel names from the host stubs of each torch extension .so, which embeds them."""
    for p in root.rglob("*.so"):
        yield str(p), _elf_functions(p.read_bytes()), p.stat().st_mtime


_SCANS: dict[str, Callable[[Path, str], Entries]] = {
    "triton": _named_files,
    "cute-dsl": _named_files,
    "tilelang": _tilelang,
    "cutile": _cutile,
    "torch-extensions": _torch_extensions,
}


def _triton_meta(path: Path) -> dict[str, Any]:
    """Return the compile settings Triton saves next to a cubin (it folds constexprs into code)."""
    try:
        meta = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    out = {k: meta[k] for k in _TRITON_META if meta.get(k) is not None}
    blocks = [d["block_size"] for d in meta.get("tensordesc_meta") or [] if "block_size" in d]
    return {**out, "tensordesc_blocks": blocks} if blocks else out


def _elf_functions(data: bytes) -> list[str]:
    """Return the function symbols of a 64-bit little-endian ELF, such as a cubin or a .so."""
    if not data.startswith(b"\x7fELF\x02\x01"):
        return []
    names: list[str] = []
    try:
        (shoff,) = struct.unpack_from("<Q", data, 0x28)
        shentsize, shnum = struct.unpack_from("<HH", data, 0x3A)
        sections = [
            struct.unpack_from("<IIQQQQIIQQ", data, shoff + i * shentsize) for i in range(shnum)
        ]
        for _, kind, _, _, offset, size, link, _, _, entsize in sections:
            if kind not in (_SHT_SYMTAB, _SHT_DYNSYM) or entsize == 0:
                continue
            strtab = sections[link][4]
            for pos in range(offset, offset + size, entsize):
                name, info = struct.unpack_from("<IB", data, pos)
                if info & 0xF == _STT_FUNC:
                    start = strtab + name
                    names.append(data[start : data.index(b"\0", start)].decode(errors="replace"))
    except (struct.error, IndexError, ValueError):
        return []
    return list(dict.fromkeys(names))


@contextlib.contextmanager
def _readable(target: str) -> Generator[Path | None]:
    """Yield a file cuobjdump can read: target itself, or a cuTile cache.db#key BLOB copied out."""
    path = Path(target)
    db, _, key = target.rpartition("#")
    if path.exists() or not db.endswith(".db"):
        yield path if path.exists() else None
        return
    try:
        uri = f"{Path(db).resolve().as_uri()}?mode=ro"
        with contextlib.closing(sqlite3.connect(uri, uri=True)) as con:
            row = con.execute("SELECT blob FROM cache WHERE key = ?", (key,)).fetchone()
    except sqlite3.Error:
        row = None
    if row is None:
        yield None
        return
    with tempfile.TemporaryDirectory(prefix="hotkernel-cutile-") as d:
        cubin = Path(d) / "kernel.cubin"
        cubin.write_bytes(row[0])
        yield cubin
