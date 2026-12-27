// Frame energy for mono PCM16 at 16 kHz. Include every frame whose first sample exists.
#define _POSIX_C_SOURCE 200809L
#include <immintrin.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { WINDOW = 400, HOP = 160, BLOCK = 80, SLOTS = WINDOW / BLOCK };

static uint64_t portable(const int16_t *pcm, size_t n) {
    uint64_t sum = 0;
    for (size_t i = 0; i < n; ++i) {
        int32_t x = pcm[i];
        sum += (uint32_t)(x * x);
    }
    return sum;
}

static uint64_t avx2(const int16_t *pcm, size_t n) {
    __m256i acc = _mm256_setzero_si256();
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256i v = _mm256_loadu_si256((const __m256i_u *)(pcm + i));
        // Two INT16_MIN samples give 2^31. Zero-extend each pair before adding.
        __m256i pairs = _mm256_madd_epi16(v, v);
        __m256i lo = _mm256_and_si256(pairs, _mm256_set1_epi64x(UINT32_MAX));
        __m256i hi = _mm256_srli_epi64(pairs, 32);
        acc = _mm256_add_epi64(acc, _mm256_add_epi64(lo, hi));
    }
    __m128i halves = _mm_add_epi64(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
    return (uint64_t)_mm_cvtsi128_si64(halves) + (uint64_t)_mm_extract_epi64(halves, 1)
           + portable(pcm + i, n - i);
}

typedef uint64_t (*Squares)(const int16_t *, size_t);

static inline void frames(const int16_t *pcm, size_t n, uint64_t *out, Squares squares) {
    for (size_t i = 0; i < n; i += HOP)
        *out++ = squares(pcm + i, n - i < WINDOW ? n - i : WINDOW);
}

// The window spans five blocks and advances by two. Keep the three shared blocks.
static inline void reuse(const int16_t *pcm, size_t n, uint64_t *out, Squares squares) {
    uint64_t sums[SLOTS] = {0};
    size_t pos = 0;
    for (size_t i = 0; i < n; i += HOP) {
        for (; pos < i + WINDOW; pos += BLOCK) {
            size_t len = pos < n ? n - pos : 0;
            sums[pos / BLOCK % SLOTS] = len ? squares(pcm + pos, len < BLOCK ? len : BLOCK) : 0;
        }
        uint64_t energy = 0;
        for (size_t j = 0; j < SLOTS; ++j)
            energy += sums[j];
        *out++ = energy;
    }
}

void energy_portable(const int16_t *pcm, size_t n, uint64_t *out) {
    frames(pcm, n, out, portable);
}

void energy_avx2(const int16_t *pcm, size_t n, uint64_t *out) {
    frames(pcm, n, out, avx2);
}

void energy_reuse(const int16_t *pcm, size_t n, uint64_t *out) {
    reuse(pcm, n, out, portable);
}

void energy_reuse_avx2(const int16_t *pcm, size_t n, uint64_t *out) {
    reuse(pcm, n, out, avx2);
}

#ifdef ENERGY_ASM
void energy_asm(const int16_t *pcm, size_t n, uint64_t *out);

// Match the assembly's unrolling, two accumulation chains and handling of short frames.
void energy_unrolled(const int16_t *pcm, size_t n, uint64_t *out) {
    while (n >= WINDOW) {
        __m256i lo = _mm256_setzero_si256();
        __m256i hi = _mm256_setzero_si256();
        #pragma GCC unroll 25
        for (size_t i = 0; i < WINDOW; i += 16) {
            __m256i v = _mm256_loadu_si256((const __m256i_u *)(pcm + i));
            __m256i pairs = _mm256_madd_epi16(v, v);
            lo = _mm256_add_epi64(lo, _mm256_and_si256(pairs, _mm256_set1_epi64x(UINT32_MAX)));
            hi = _mm256_add_epi64(hi, _mm256_srli_epi64(pairs, 32));
        }
        __m256i acc = _mm256_add_epi64(lo, hi);
        __m128i halves = _mm_add_epi64(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
        *out++ = (uint64_t)_mm_cvtsi128_si64(halves) + (uint64_t)_mm_extract_epi64(halves, 1);
        pcm += HOP;
        n -= HOP;
    }
    energy_avx2(pcm, n, out);
}
#endif

#ifndef ENERGY_LIBRARY
typedef void (*Kernel)(const int16_t *, size_t, uint64_t *);

static double now_ms(void) {
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now) != 0) {
        perror("clock_gettime");
        exit(EXIT_FAILURE);
    }
    return now.tv_sec * 1000.0 + now.tv_nsec * 1e-6;
}

static double elapsed_ms(double *start) {
    double end = now_ms();
    double elapsed = end - *start;
    *start = end;
    return elapsed;
}

// Specialize both loops at compile time so the benchmark has no per-round timer checks.
static inline __attribute__((always_inline)) int run(Kernel kernel, long rounds, bool stages) {
    double tick = stages ? now_ms() : 0;
    enum { SAMPLES = 160000 };
    static int16_t pcm[SAMPLES];
    uint32_t state = 17;
    for (size_t i = 0; i < SAMPLES; ++i) {
        state = state * 1664525U + 1013904223U;
        pcm[i] = (int16_t)((int32_t)(state >> 16) - 32768);
    }
    for (size_t i = 0; i < WINDOW; ++i) {
        pcm[i] = INT16_MIN;
        pcm[WINDOW + i] = INT16_MAX;
        pcm[2 * WINDOW + i] = 0;
    }

    double generate_ms = stages ? elapsed_ms(&tick) : 0;
    double compute_ms = 0, write_ms = 0;
    uint64_t out[SAMPLES / HOP];
    for (long r = 0; r < rounds; ++r) {
        size_t offset = (size_t)r % 32;
        kernel(pcm + offset, SAMPLES - offset, out);
        if (stages) compute_ms += elapsed_ms(&tick);
        if (fwrite(out, 1, sizeof out, stdout) != sizeof out)
            return 1;
        if (stages) write_ms += elapsed_ms(&tick);
    }
    if (fflush(stdout) != 0) return 1;
    if (stages) {
        write_ms += elapsed_ms(&tick);
        fprintf(stderr, "{\"generate_ms\":%.6f,\"compute_ms\":%.6f,\"write_ms\":%.6f}\n",
                generate_ms, compute_ms, write_ms);
    }
    return 0;
}

int main(int argc, char **argv) {
    Kernel kernel = NULL;
    if (argc == 3) {
        if (!strcmp(argv[1], "portable")) kernel = energy_portable;
        if (!strcmp(argv[1], "avx2")) kernel = energy_avx2;
        if (!strcmp(argv[1], "reuse")) kernel = energy_reuse;
        if (!strcmp(argv[1], "reuse-avx2")) kernel = energy_reuse_avx2;
#ifdef ENERGY_ASM
        if (!strcmp(argv[1], "unrolled")) kernel = energy_unrolled;
        if (!strcmp(argv[1], "asm")) kernel = energy_asm;
#endif
    }
    char *end = NULL;
    long rounds = kernel ? strtol(argv[2], &end, 10) : 0;
    if (rounds < 1 || rounds > 100000 || *end) {
        fprintf(stderr, "usage: %s portable|avx2|reuse|reuse-avx2"
#ifdef ENERGY_ASM
                "|unrolled|asm"
#endif
                " ROUNDS (1..100000)\n", argv[0]);
        return 2;
    }

    const char *setting = getenv("HK_STAGES");
    if (setting && !strcmp(setting, "1")) return run(kernel, rounds, true);
    return run(kernel, rounds, false);
}
#endif
