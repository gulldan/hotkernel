# Energy in overlapping audio frames

Run from the repository root on Linux x86-64 with AVX2 and GCC. The executable uses
the host's instruction set. Rebuild it when moving to a different CPU.

```sh
mkdir -p build
gcc -std=c11 -O3 -march=native examples/cpu/energy.c -o build/energy
build/energy portable 32 > build/reference.bin
for mode in avx2 reuse reuse-avx2; do
    build/energy "$mode" 32 > build/candidate.bin && cmp build/reference.bin build/candidate.bin || exit 1
done
```

Each round starts with a synthetic ten-second mono clip at 16 kHz and skips 0–31
samples at its start, cycling through alignments and tail lengths. The clip includes
silence, both full-scale extremes and deterministic noise. Each window starts
160 samples (10 ms) after the last one and covers up to 400 samples (25 ms).
The last two windows end at the clip boundary. Standard output holds all 1,000
sums of squares per round as little-endian unsigned 64-bit integers.

| Mode | Sum of squares | Overlap |
| --- | --- | --- |
| `portable` | C with compiler vectorization enabled | Sum each window independently |
| `avx2` | Explicit AVX2 pairwise multiply-add | Sum each window independently |
| `reuse` | Same C loop | Reuse three of five 80-sample blocks |
| `reuse-avx2` | Same AVX2 loop | Reuse three of five blocks |

Compare all three changes with the compiler-optimized baseline. Pick an allowed
logical CPU with an idle sibling. The example uses CPU 12.

```sh
uv run hotkernel cpu-info
for mode in avx2 reuse reuse-avx2; do
    uv run hotkernel cpu-verify 'build/energy portable 1024' "build/energy $mode 1024" --core 12 -n 16
done
uv run hotkernel cpu-profile 'build/energy portable 4096' --core 12
```

The command includes startup, input generation and writing 8,000 bytes per round.
The input buffer is reused across rounds. These timings cover the frame energy
example only. A speech recognizer would also run feature extraction and inference.

## Check arbitrary lengths

The shared library exposes the same four functions. Each takes a pointer to signed
16-bit samples, a sample count and a separate output buffer of at least
`ceil(count / 160)` unsigned 64-bit words. The checker compares against Python
integer arithmetic on 150 inputs, including short tails and the case where two
squared samples sum to 2³¹. It checks a sentinel just past the output.

```sh
gcc -std=c11 -O3 -march=native -DENERGY_LIBRARY -shared -fPIC examples/cpu/energy.c -o build/energy.so
uv run examples/cpu/check_energy.py
```

## Isolate handwritten assembly

The optional Linux x86-64 build adds two implementations for full windows. Both
expand the 25 AVX2 loads per window and use separate accumulators for the low and
high 32-bit pair sums. `unrolled` lets GCC schedule intrinsics. `asm` supplies the
instructions in [energy_asm.S](energy_asm.S). Both delegate the final two short
windows to `energy_avx2`. Neither shares work between windows.

```sh
gcc -std=c11 -O3 -march=native -DENERGY_ASM examples/cpu/energy.c examples/cpu/energy_asm.S -o build/energy
gcc -std=c11 -O3 -march=native -DENERGY_ASM -DENERGY_LIBRARY -shared -fPIC \
    examples/cpu/energy.c examples/cpu/energy_asm.S -o build/energy.so
uv run examples/cpu/check_energy.py
uv run hotkernel cpu-verify 'build/energy avx2 1024' 'build/energy asm 1024' --core 12 -n 16
uv run hotkernel cpu-verify 'build/energy unrolled 1024' 'build/energy asm 1024' --core 12 -n 16
```

The first comparison includes the change in loop structure. The second holds
that structure fixed. Check that GCC expanded the loop by inspecting
`objdump -d --disassemble=energy_unrolled build/energy` for 25 `vpmaddwd`
instructions in the full-window loop.
