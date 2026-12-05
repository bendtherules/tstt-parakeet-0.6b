/* Compute kernels: f32 GEMM, int8 GEMM, activation quantization and the elementwise loops of the forward pass.
 * Written once on top of simd.h, so the same code is the scalar / NEON / AVX2 / WASM-SIMD path. The Makefile
 * compiles this file once per instruction set with -DTSTT_KNAME=<table name>; dispatch.c picks a table at load.
 *
 * Bit-exactness notes (see tests/test_kernels.c): the f32 GEMM sums in the same order as the original scalar-
 * epilogue version; the integer part of the int8 GEMM is exact; quantize_rows equals lrintf; exp equals tstt_fexp.
 * Only layernorm and softmax reductions use a different (multi-accumulator) summation order than a scalar loop. */
#include <math.h>
#include <stdlib.h>
#include "internal.h"
#include "simd.h"

#ifndef TSTT_KNAME
#define TSTT_KNAME tstt_kernels_default
#endif

#if defined(__GNUC__) || defined(__clang__)
#define TSTT_AI static inline __attribute__((always_inline))
#else
#define TSTT_AI static inline
#endif
/* Register tiles are written as loops over constant MR / NR. They must be unrolled completely so the accumulator
 * arrays live in registers: clang does that at -O2, GCC (no loop unrolling at -O2) needs to be told. */
#if defined(__clang__)
#define UNROLL _Pragma("unroll")
#elif defined(__GNUC__) && __GNUC__ >= 8
#define UNROLL _Pragma("GCC unroll 32")
#else
#define UNROLL
#endif

/* Summation order (all f32 GEMM paths, every tile shape): one vector accumulator per output, k ascending in steps of
 * 4 with FMA, then (l0 + l1) + (l2 + l3), then + bias. So an output does not depend on the tile it falls in, on M,
 * or on how the columns are split between threads: a frame gets the same result alone or inside a batch. */
static float dot_f32(const float *a, const float *b, int n) {
    vf acc = vf_zero();
    for (int k = 0; k < n; k += 4) acc = vf_fma(acc, vf_load(a + k), vf_load(b + k));
    return vf_sum(acc);
}

/* MR x NR register tile (MR rows of X against NR rows of W), NR % 4 == 0, MR * NR <= 24. With constant MR / NR the
 * loops unroll and the accumulators live in registers. */
TSTT_AI void tile_f32(const float *x, int K, const float *w, const float *bias, float *y, int ldy, const int MR,
                      const int NR) {
    vf c[24];
    UNROLL
    for (int i = 0; i < MR * NR; i++) c[i] = vf_zero();
    for (int k = 0; k < K; k += 4) {
        vf a[4];
        UNROLL
        for (int i = 0; i < MR; i++) a[i] = vf_load(x + (size_t)i * K + k);
        UNROLL
        for (int j = 0; j < NR; j++) {
            const vf b = vf_load(w + (size_t)j * K + k);
            UNROLL
            for (int i = 0; i < MR; i++) c[i * NR + j] = vf_fma(c[i * NR + j], a[i], b);
        }
    }
    UNROLL
    for (int i = 0; i < MR; i++)
        UNROLL
        for (int j = 0; j < NR; j += 4) {
            const vf s = vf_hsum4(c[i * NR + j], c[i * NR + j + 1], c[i * NR + j + 2], c[i * NR + j + 3]);
            vf_store(y + (size_t)i * ldy + j, bias ? vf_add(s, vf_load(bias + j)) : vf_add(s, vf_zero()));
        }
}

#ifdef TSTT_X86_256
/* 256-bit f32 tile, MR rows x 8*NG columns, with the 4-lane summation order: every ymm accumulator holds two outputs,
 * columns j (low half) and j + 4 (high half) of a group of 8, each accumulating k = 4i .. 4i+3 in its four lanes as the
 * 4-lane tile does. Two rounds of hadd then give (l0 + l1) + (l2 + l3) per output with the 8 outputs in column order. */
TSTT_AI void tile_f32x8(const float *x, int K, const float *w, const float *bias, float *y, int ldy, const int MR, const int NG) {
    __m256 c[16];
    UNROLL
    for (int i = 0; i < MR * NG * 4; i++) c[i] = _mm256_setzero_ps();
    for (int k = 0; k < K; k += 4) {
        __m256 a[2];
        UNROLL
        for (int i = 0; i < MR; i++) a[i] = _mm256_broadcast_ps((const __m128 *)(x + (size_t)i * K + k));
        UNROLL
        for (int g = 0; g < NG; g++)
            UNROLL
            for (int p = 0; p < 4; p++) {
                const float *wl = w + (size_t)(8 * g + p) * K + k;
                const __m256 b = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(wl)), _mm_loadu_ps(wl + (size_t)4 * K), 1);
                UNROLL
                for (int i = 0; i < MR; i++) c[(i * NG + g) * 4 + p] = _mm256_fmadd_ps(a[i], b, c[(i * NG + g) * 4 + p]);
            }
    }
    UNROLL
    for (int i = 0; i < MR; i++)
        UNROLL
        for (int g = 0; g < NG; g++) {
            const __m256 *q = c + (i * NG + g) * 4;
            const __m256 s = _mm256_hadd_ps(_mm256_hadd_ps(q[0], q[1]), _mm256_hadd_ps(q[2], q[3]));
            _mm256_storeu_ps(y + (size_t)i * ldy + 8 * g, _mm256_add_ps(s, bias ? _mm256_loadu_ps(bias + 8 * g) : _mm256_setzero_ps()));
        }
}
#define F32_ROWS8(MR, NG)                                                                                            \
    do {                                                                                                               \
        const float *x = X + (size_t)m * K;                                                                            \
        float *y = Y + (size_t)m * N;                                                                                  \
        int n = n0;                                                                                                    \
        for (; n + 8 * (NG) <= n1; n += 8 * (NG)) tile_f32x8(x, K, W->f + (size_t)n * K, bias ? bias + n : NULL, y + n, N, MR, NG); \
        for (; n + 4 <= n1; n += 4) tile_f32(x, K, W->f + (size_t)n * K, bias ? bias + n : NULL, y + n, N, MR, 4);    \
        for (; n < n1; n++)                                                                                            \
            for (int i = 0; i < (MR); i++)                                                                             \
                y[(size_t)i * N + n] = dot_f32(x + (size_t)i * K, W->f + (size_t)n * K, K) + (bias ? bias[n] : 0.f);  \
    } while (0)
#endif

/* columns [n0, n1) of MR rows starting at row m: NR-wide tiles, then 4-wide, then single outputs */
#define F32_ROWS(MR, NR)                                                                                             \
    do {                                                                                                               \
        const float *x = X + (size_t)m * K;                                                                            \
        float *y = Y + (size_t)m * N;                                                                                  \
        int n = n0;                                                                                                    \
        for (; n + (NR) <= n1; n += (NR)) tile_f32(x, K, W->f + (size_t)n * K, bias ? bias + n : NULL, y + n, N, MR, NR); \
        for (; n + 4 <= n1; n += 4) tile_f32(x, K, W->f + (size_t)n * K, bias ? bias + n : NULL, y + n, N, MR, 4);    \
        for (; n < n1; n++)                                                                                            \
            for (int i = 0; i < (MR); i++)                                                                             \
                y[(size_t)i * N + n] = dot_f32(x + (size_t)i * K, W->f + (size_t)n * K, K) + (bias ? bias[n] : 0.f);  \
    } while (0)

/* Y[:, n0:n1] = X W[n0:n1]^T + bias. NEON: row blocks of 4 use a 4x4 tile; the 1-3 leftover rows (and streaming calls
 * with M < 4) use 3x8, 2x8 and 1x16 tiles, which keep 16-24 independent accumulators (a 1x4 tile is latency-bound).
 * x86 (16 registers): 3x4 blocks, then 2x4 / 1x8. The summation order is the same in all of them. */
static void gemm_f32(const mat_t *W, const float *bias, const float *X, int M, float *Y, int n0, int n1) {
    const int N = W->N, K = W->K;
    int m = 0;
#if defined(TSTT_X86_256) /* 2 x 8 row blocks (8 ymm accumulators), then 1 x 16 */
    for (; m + 2 <= M; m += 2) F32_ROWS8(2, 1);
    if (m < M) F32_ROWS8(1, 2);
#elif defined(__x86_64__) || defined(__i386__) /* 16 vector registers: 3x4 row blocks (12 accumulators), then 2x4 / 1x8 */
    for (; m + 3 <= M; m += 3) F32_ROWS(3, 4);
    if (M - m == 2) F32_ROWS(2, 4);
    else if (M - m == 1) F32_ROWS(1, 8);
#else /* 32 vector registers (NEON): 4x4 row blocks, then 3x8 / 2x8 / 1x16 (16-24 accumulators) */
    for (; m + 4 <= M; m += 4) F32_ROWS(4, 4);
    switch (M - m) {
    case 3: F32_ROWS(3, 8); break;
    case 2: F32_ROWS(2, 8); break;
    case 1: F32_ROWS(1, 16); break;
    default: break;
    }
#endif
}

/* ------------------------------------------------------------------ int8 GEMM */
/* u8: store x + 128 as unsigned bytes (q ^ 0x80, for gemm_q8u) in the same pass. The row maximum is order-independent,
 * so the 256-bit x86 version (8-lane max and stores) gives the same bytes as the 4-lane one. */
TSTT_AI void quantize_rows_x(const float *X, int M, int K, int8_t *xq, float *xs, const int u8) {
    for (int m = 0; m < M; m++) {
        const float *x = X + (size_t)m * K;
        int k = 0;
        float amax;
#ifdef TSTT_X86_256
        {
            const __m256 sm = _mm256_set1_ps(-0.f);
            __m256 b0 = _mm256_setzero_ps(), b1 = b0;
            for (; k + 16 <= K; k += 16) { /* max(|x|, acc): a NaN in x keeps acc, as vf_max */
                const __m256 v0 = _mm256_andnot_ps(sm, _mm256_loadu_ps(x + k)), v1 = _mm256_andnot_ps(sm, _mm256_loadu_ps(x + k + 8));
                b0 = _mm256_blendv_ps(b0, v0, _mm256_cmp_ps(v0, b0, _CMP_GT_OQ));
                b1 = _mm256_blendv_ps(b1, v1, _mm256_cmp_ps(v1, b1, _CMP_GT_OQ));
            }
            const __m256 b = _mm256_blendv_ps(b1, b0, _mm256_cmp_ps(b0, b1, _CMP_GT_OQ));
            amax = vf_hmax(vf_max(_mm256_castps256_ps128(b), _mm256_extractf128_ps(b, 1)));
        }
#else
        vf a0 = vf_zero(), a1 = vf_zero(), a2 = vf_zero(), a3 = vf_zero();
        for (; k + 16 <= K; k += 16) {
            a0 = vf_max(vf_abs(vf_load(x + k)), a0);
            a1 = vf_max(vf_abs(vf_load(x + k + 4)), a1);
            a2 = vf_max(vf_abs(vf_load(x + k + 8)), a2);
            a3 = vf_max(vf_abs(vf_load(x + k + 12)), a3);
        }
        amax = vf_hmax(vf_max(vf_max(a0, a1), vf_max(a2, a3)));
#endif
        for (int j = k; j < K; j++) { const float v = fabsf(x[j]); amax = v > amax ? v : amax; }
        const float s = amax / 127.f, inv = amax > 0 ? 127.f / amax : 0.f;
        xs[m] = s;
        int8_t *q = xq + (size_t)m * K;
        k = 0;
#ifdef TSTT_X86_256
        {
            const __m256 iv = _mm256_set1_ps(inv);
            const __m256i xm = _mm256_set1_epi8(u8 ? (char)0x80 : 0);
            for (; k + 32 <= K; k += 32)
                vf8_qstore32(q + k, _mm256_mul_ps(_mm256_loadu_ps(x + k), iv), _mm256_mul_ps(_mm256_loadu_ps(x + k + 8), iv),
                             _mm256_mul_ps(_mm256_loadu_ps(x + k + 16), iv), _mm256_mul_ps(_mm256_loadu_ps(x + k + 24), iv), xm);
        }
#endif
        for (; k + 16 <= K; k += 16) {
            vf_qstore16(q + k, vf_mul_s(vf_load(x + k), inv), vf_mul_s(vf_load(x + k + 4), inv),
                        vf_mul_s(vf_load(x + k + 8), inv), vf_mul_s(vf_load(x + k + 12), inv));
            if (u8)
                for (int i = 0; i < 16; i++) ((uint8_t *)q)[k + i] ^= 0x80;
        }
        for (; k < K; k++) {
            const long v = lrintf(x[k] * inv);
            q[k] = (int8_t)(v > 127 ? 127 : v < -127 ? -127 : v); /* never -128 (x86 sign trick) */
            if (u8) ((uint8_t *)q)[k] ^= 0x80;
        }
    }
}
static void quantize_rows(const float *X, int M, int K, int8_t *xq, float *xs) { quantize_rows_x(X, M, K, xq, xs, 0); }
static void quantize_rows_u8(const float *X, int M, int K, int8_t *xq, float *xs) { quantize_rows_x(X, M, K, xq, xs, 1); }

/* one output: sum over groups of (int dot of group) * w_scale */
static float dot_q(const int8_t *x, const int8_t *w, const float *ws, int K, int G) {
    float acc = 0.f;
    for (int g = 0; g < K / G; g++) {
        vi a = vi_zero();
        for (int k = g * G; k < (g + 1) * G; k += 16) a = vi_dota(a, va_load(x + k), vb_load(w + k));
        acc += (float)vi_sum(a) * ws[g];
    }
    return acc;
}

#if !(defined(__AVX2__) && !defined(TSTT_SCALAR_PATH))
/* Per-channel int8 MR x NR tile. Output = (int sum * w_scale) * x_scale + bias (FMA), the same expression in every
 * tile and in the single-output tail, so the result is independent of tiling (the integer part is exact anyway). */
TSTT_AI void tile_q8(const int8_t *x, int K, const int8_t *w, const float *ws, const float *xs, const float *bias,
                     float *y, int ldy, const int MR, const int NR) {
    vi c[24];
    UNROLL
    for (int i = 0; i < MR * NR; i++) c[i] = vi_zero();
    for (int k = 0; k < K; k += 16) {
        va a[4];
        UNROLL
        for (int i = 0; i < MR; i++) a[i] = va_load(x + (size_t)i * K + k);
        UNROLL
        for (int j = 0; j < NR; j++) {
            const vb b = vb_load(w + (size_t)j * K + k);
            UNROLL
            for (int i = 0; i < MR; i++) c[i * NR + j] = vi_dota(c[i * NR + j], a[i], b);
        }
    }
    UNROLL
    for (int j = 0; j < NR; j += 4) {
        const vf wsv = vf_load(ws + j), bv = bias ? vf_load(bias + j) : vf_zero();
        UNROLL
        for (int i = 0; i < MR; i++) {
            const vf t = vf_mul(vi_to_vf(vi_hsum4(c[i * NR + j], c[i * NR + j + 1], c[i * NR + j + 2], c[i * NR + j + 3])), wsv);
            vf_store(y + (size_t)i * ldy + j, vf_fma_s(bv, t, xs[i]));
        }
    }
}

#endif

#if defined(__AVX2__) && !defined(TSTT_SCALAR_PATH)
/* x86 int8 tile on 256-bit registers without widening in the inner loop ("sign trick"): for activations a and
 * weights b, sum a*b = sum |a| * (b * sign(a)), and |a| <= 127 fits the unsigned operand of vpmaddubsw / vpdpbusd.
 * Pair sums are at most 2 * 127 * 127 = 32258, so vpmaddubsw never saturates: the integer result is exact and equal
 * to every other table's (precondition: no operand is -128; the quantizers and tools/convert.py clamp to +-127).
 *   AVX2:      vpsignb + vpmaddubsw + vpmaddwd(ones) + vpaddd  per 32 MACs
 *   AVX-VNNI:  vpsignb + vpdpbusd                              per 32 MACs (table "avx2+vnni", -mavxvnni)
 * 16 ymm registers: tiles are 2x4 (8 accumulators) and 1x8. K % 32 == 16 tails load 16 bytes into a zeroed ymm. */
#if defined(__AVXVNNI__)
#define X86_DOT(c, ua, sb) _mm256_dpbusd_avx_epi32((c), (ua), (sb))
#else
#define X86_DOT(c, ua, sb) _mm256_add_epi32((c), _mm256_madd_epi16(_mm256_maddubs_epi16((ua), (sb)), _mm256_set1_epi16(1)))
#endif
TSTT_AI __m128i x86_hsum4(__m256i a, __m256i b, __m256i c, __m256i d) { /* lane j = total of j-th argument */
    const __m256i t = _mm256_hadd_epi32(_mm256_hadd_epi32(a, b), _mm256_hadd_epi32(c, d));
    return _mm_add_epi32(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1));
}
TSTT_AI __m256i x86_load(const int8_t *p, int full) {
    return full ? _mm256_loadu_si256((const __m256i *)p) : _mm256_zextsi128_si256(_mm_loadu_si128((const __m128i *)p));
}
TSTT_AI void tile_q8(const int8_t *x, int K, const int8_t *w, const float *ws, const float *xs, const float *bias,
                     float *y, int ldy, const int MR, const int NR) {
    __m256i c[8];
    UNROLL
    for (int i = 0; i < MR * NR; i++) c[i] = _mm256_setzero_si256();
    for (int k = 0; k < K; k += 32) {
        const int full = k + 32 <= K;
        __m256i a[2], ua[2];
        UNROLL
        for (int i = 0; i < MR; i++) a[i] = x86_load(x + (size_t)i * K + k, full), ua[i] = _mm256_abs_epi8(a[i]);
        UNROLL
        for (int j = 0; j < NR; j++) {
            const __m256i b = x86_load(w + (size_t)j * K + k, full);
            UNROLL
            for (int i = 0; i < MR; i++) c[i * NR + j] = X86_DOT(c[i * NR + j], ua[i], _mm256_sign_epi8(b, a[i]));
        }
    }
    UNROLL
    for (int j = 0; j < NR; j += 4) { /* same float epilogue as the generic tile */
        const vf wsv = vf_load(ws + j), bv = bias ? vf_load(bias + j) : vf_zero();
        UNROLL
        for (int i = 0; i < MR; i++) {
            const vf t = vf_mul(vi_to_vf(x86_hsum4(c[i * NR + j], c[i * NR + j + 1], c[i * NR + j + 2], c[i * NR + j + 3])), wsv);
            vf_store(y + (size_t)i * ldy + j, vf_fma_s(bv, t, xs[i]));
        }
    }
}
#define Q8_TILING() /* 2x4 row pairs, 1x8 for an odd last row */                                                   \
    for (; m + 2 <= M; m += 2) Q8_ROWS(2, 4);                                                                          \
    if (m < M) Q8_ROWS(1, 8)
#else
#define Q8_TILING() /* 4x4 row blocks; 3x8 / 2x8 / 1x16 for the leftover (streaming) rows */                       \
    for (; m + 4 <= M; m += 4) Q8_ROWS(4, 4);                                                                          \
    switch (M - m) {                                                                                                   \
    case 3: Q8_ROWS(3, 8); break;                                                                                      \
    case 2: Q8_ROWS(2, 8); break;                                                                                      \
    case 1: Q8_ROWS(1, 16); break;                                                                                     \
    default: break;                                                                                                    \
    }
#endif

#define Q8_ROWS(MR, NR)                                                                                              \
    do {                                                                                                               \
        const int8_t *x = X + (size_t)m * K;                                                                           \
        float *y = Y + (size_t)m * N;                                                                                  \
        int n = n0;                                                                                                    \
        for (; n + (NR) <= n1; n += (NR))                                                                              \
            tile_q8(x, K, W->q + (size_t)n * K, W->s + n, xs + m, bias ? bias + n : NULL, y + n, N, MR, NR);         \
        for (; n + 4 <= n1; n += 4)                                                                                    \
            tile_q8(x, K, W->q + (size_t)n * K, W->s + n, xs + m, bias ? bias + n : NULL, y + n, N, MR, 4);          \
        for (; n < n1; n++)                                                                                            \
            for (int i = 0; i < (MR); i++)                                                                             \
                y[(size_t)i * N + n] = TSTT_FMAF(dot_q(x + (size_t)i * K, W->q + (size_t)n * K, W->s + n, K, K),      \
                                                 xs[m + i], bias ? bias[n] : 0.f);                                     \
    } while (0)

#if defined(__AVXVNNI__) && !defined(TSTT_SCALAR_PATH)
/* AVX-VNNI with unsigned activations ("offset trick"): vpdpbusd multiplies unsigned bytes by signed bytes, so the
 * activation goes in as u = x + 128 (0..254; the quantizer never makes -128) and the weight as stored. Then
 *   sum_k x w = sum_k u w - 128 * wsum[n],   wsum[n] = sum_k w[n][k] (computed once at load, mat_t.wsum).
 * One instruction per 32 MACs (the sign trick needs vpsignb + vpdpbusd, and vpabsb per row), weights still read
 * in place from the mapped file. vpdpbusd does not saturate and the identity holds modulo 2^32, so the integer
 * result is exact and equal to every other table's; the float epilogue is gemm_q8's.
 * Tiles: MR x NR accumulators (one per output, 8 int32 lanes of partial sums, reduced at the end) in 16 ymm
 * registers: 3x4 row blocks (12 accumulators: vpdpbusd has latency 5 and 2 per cycle, so 10+ are needed), 2x4 and
 * 1x8 for the 1-2 leftover rows (streaming and decoding calls are mostly M = 1). NR is a multiple of 4 (epilogue). */
#ifndef Q8U_MR
#define Q8U_MR 3
#endif
#ifndef Q8U_NR
#define Q8U_NR 4
#endif
#ifndef Q8U_NR2
#define Q8U_NR2 4
#endif
#ifndef Q8U_NR1
#define Q8U_NR1 8
#endif
#if Q8U_NR % 4 || Q8U_NR2 % 4 || Q8U_NR1 % 4 || Q8U_MR * Q8U_NR > 16 || Q8U_MR > 4
#error "gemm_q8u tiles: NR a multiple of 4 (4-column epilogue), at most 16 accumulators, MR <= 4"
#endif
TSTT_AI void q8u_step(__m256i *c, const uint8_t *x, int K, const int8_t *w, int k, int full, const int MR, const int NR) {
    __m256i a[4];
    UNROLL
    for (int i = 0; i < MR; i++)
        a[i] = full ? _mm256_loadu_si256((const __m256i *)(x + (size_t)i * K + k))
                    : _mm256_zextsi128_si256(_mm_loadu_si128((const __m128i *)(x + (size_t)i * K + k)));
    UNROLL
    for (int j = 0; j < NR; j++) {
        const __m256i b = full ? _mm256_loadu_si256((const __m256i *)(w + (size_t)j * K + k))
                               : _mm256_zextsi128_si256(_mm_loadu_si128((const __m128i *)(w + (size_t)j * K + k)));
        UNROLL
        for (int i = 0; i < MR; i++) c[i * NR + j] = _mm256_dpbusd_avx_epi32(c[i * NR + j], a[i], b);
    }
}
TSTT_AI void tile_q8u(const uint8_t *x, int K, const int8_t *w, const int32_t *wsum, const float *ws, const float *xs,
                      const float *bias, float *y, int ldy, const int MR, const int NR) {
    __m256i c[16];
    UNROLL
    for (int i = 0; i < MR * NR; i++) c[i] = _mm256_setzero_si256();
    int k = 0;
    for (; k + 32 <= K; k += 32) q8u_step(c, x, K, w, k, 1, MR, NR);
    if (k < K) q8u_step(c, x, K, w, k, 0, MR, NR); /* K % 32 == 16: zero-extended (0 * w and u * 0 add nothing) */
    UNROLL
    for (int j = 0; j < NR; j += 4) {
        const vf wsv = vf_load(ws + j), bv = bias ? vf_load(bias + j) : vf_zero();
        const __m128i off = _mm_slli_epi32(_mm_loadu_si128((const __m128i *)(wsum + j)), 7);
        UNROLL
        for (int i = 0; i < MR; i++) {
            const __m128i s = _mm_sub_epi32(x86_hsum4(c[i * NR + j], c[i * NR + j + 1], c[i * NR + j + 2], c[i * NR + j + 3]), off);
            vf_store(y + (size_t)i * ldy + j, vf_fma_s(bv, vf_mul(vi_to_vf(s), wsv), xs[i]));
        }
    }
}
/* The 3x4 main tile written out with named accumulators: GCC 13 keeps the generic tile's 12-entry array partly on
 * the stack (a store and reload per accumulator per k-step), which caps it at the old kernel's speed. */
#define Q8U_LD32(p) _mm256_loadu_si256((const __m256i *)(p))
#define Q8U_LD16(p) _mm256_zextsi128_si256(_mm_loadu_si128((const __m128i *)(p)))
#define Q8U_STEP34(LD, k)                                                                                            \
    do {                                                                                                               \
        const __m256i a0 = LD(x0 + (k)), a1 = LD(x1 + (k)), a2 = LD(x2 + (k));                                       \
        __m256i b = LD(w0 + (k));                                                                                      \
        c00 = _mm256_dpbusd_avx_epi32(c00, a0, b); c10 = _mm256_dpbusd_avx_epi32(c10, a1, b);                         \
        c20 = _mm256_dpbusd_avx_epi32(c20, a2, b);                                                                     \
        b = LD(w1 + (k));                                                                                              \
        c01 = _mm256_dpbusd_avx_epi32(c01, a0, b); c11 = _mm256_dpbusd_avx_epi32(c11, a1, b);                         \
        c21 = _mm256_dpbusd_avx_epi32(c21, a2, b);                                                                     \
        b = LD(w2 + (k));                                                                                              \
        c02 = _mm256_dpbusd_avx_epi32(c02, a0, b); c12 = _mm256_dpbusd_avx_epi32(c12, a1, b);                         \
        c22 = _mm256_dpbusd_avx_epi32(c22, a2, b);                                                                     \
        b = LD(w3 + (k));                                                                                              \
        c03 = _mm256_dpbusd_avx_epi32(c03, a0, b); c13 = _mm256_dpbusd_avx_epi32(c13, a1, b);                         \
        c23 = _mm256_dpbusd_avx_epi32(c23, a2, b);                                                                     \
    } while (0)
static void tile_q8u_3x4(const uint8_t *x, int K, const int8_t *w, const int32_t *wsum, const float *ws, const float *xs,
                         const float *bias, float *y, int ldy) {
    const uint8_t *x0 = x, *x1 = x + K, *x2 = x1 + K;
    const int8_t *w0 = w, *w1 = w + K, *w2 = w1 + K, *w3 = w2 + K;
    __m256i c00 = _mm256_setzero_si256(), c01 = c00, c02 = c00, c03 = c00, c10 = c00, c11 = c00, c12 = c00, c13 = c00;
    __m256i c20 = c00, c21 = c00, c22 = c00, c23 = c00;
    int k = 0;
#if defined(__GNUC__) && defined(__x86_64__) && !defined(TSTT_NO_ASM)
    /* The k loop in asm: 12 accumulators + 3 activation rows + 1 weight row are all 16 ymm registers, which GCC 13's
     * allocator does not manage without spilling to the stack every step (the intrinsic loop below is the reference
     * and the fallback). Accumulators ymm0-11 (c[i][j] = ymm(3j + i)), x rows ymm12-14, weight row ymm15; zeroed here,
     * stored to acc[] at the end. A K % 32 == 16 tail uses 16-byte loads (a VEX load into xmm zeroes the upper half).
     * AT&T operand order: vpdpbusd s8 (weight), u8 (activation), accumulator; {vex} selects the AVX-VNNI encoding. */
    __m256i acc[12];
    {
        const long K32 = (long)(K & ~31);
        long kk = 0;
#define Q8U_ASM_STEP(LD, R)                                                                                          \
    LD " (%[x0],%[k]), %%" R "12\n\t" LD " (%[x1],%[k]), %%" R "13\n\t" LD " (%[x2],%[k]), %%" R "14\n\t"             \
    LD " (%[w0],%[k]), %%" R "15\n\t"                                                                                  \
    "%{vex%} vpdpbusd %%ymm15, %%ymm12, %%ymm0\n\t%{vex%} vpdpbusd %%ymm15, %%ymm13, %%ymm1\n\t"                       \
    "%{vex%} vpdpbusd %%ymm15, %%ymm14, %%ymm2\n\t"                                                                    \
    LD " (%[w1],%[k]), %%" R "15\n\t"                                                                                  \
    "%{vex%} vpdpbusd %%ymm15, %%ymm12, %%ymm3\n\t%{vex%} vpdpbusd %%ymm15, %%ymm13, %%ymm4\n\t"                       \
    "%{vex%} vpdpbusd %%ymm15, %%ymm14, %%ymm5\n\t"                                                                    \
    LD " (%[w2],%[k]), %%" R "15\n\t"                                                                                  \
    "%{vex%} vpdpbusd %%ymm15, %%ymm12, %%ymm6\n\t%{vex%} vpdpbusd %%ymm15, %%ymm13, %%ymm7\n\t"                       \
    "%{vex%} vpdpbusd %%ymm15, %%ymm14, %%ymm8\n\t"                                                                    \
    LD " (%[w3],%[k]), %%" R "15\n\t"                                                                                  \
    "%{vex%} vpdpbusd %%ymm15, %%ymm12, %%ymm9\n\t%{vex%} vpdpbusd %%ymm15, %%ymm13, %%ymm10\n\t"                      \
    "%{vex%} vpdpbusd %%ymm15, %%ymm14, %%ymm11\n\t"
        __asm__ volatile(
            "vpxor %%xmm0, %%xmm0, %%xmm0\n\tvpxor %%xmm1, %%xmm1, %%xmm1\n\tvpxor %%xmm2, %%xmm2, %%xmm2\n\t"
            "vpxor %%xmm3, %%xmm3, %%xmm3\n\tvpxor %%xmm4, %%xmm4, %%xmm4\n\tvpxor %%xmm5, %%xmm5, %%xmm5\n\t"
            "vpxor %%xmm6, %%xmm6, %%xmm6\n\tvpxor %%xmm7, %%xmm7, %%xmm7\n\tvpxor %%xmm8, %%xmm8, %%xmm8\n\t"
            "vpxor %%xmm9, %%xmm9, %%xmm9\n\tvpxor %%xmm10, %%xmm10, %%xmm10\n\tvpxor %%xmm11, %%xmm11, %%xmm11\n\t"
            "cmp %[kend], %[k]\n\t"
            "jae 2f\n\t"
            "1:\n\t"
            Q8U_ASM_STEP("vmovdqu", "ymm")
            "add $32, %[k]\n\t"
            "cmp %[kend], %[k]\n\t"
            "jb 1b\n\t"
            "2:\n\t"
            "cmp %[K], %[k]\n\t"
            "jae 3f\n\t"
            Q8U_ASM_STEP("vmovdqu", "xmm")
            "3:\n\t"
            "vmovdqu %%ymm0, 0(%[acc])\n\tvmovdqu %%ymm1, 32(%[acc])\n\tvmovdqu %%ymm2, 64(%[acc])\n\t"
            "vmovdqu %%ymm3, 96(%[acc])\n\tvmovdqu %%ymm4, 128(%[acc])\n\tvmovdqu %%ymm5, 160(%[acc])\n\t"
            "vmovdqu %%ymm6, 192(%[acc])\n\tvmovdqu %%ymm7, 224(%[acc])\n\tvmovdqu %%ymm8, 256(%[acc])\n\t"
            "vmovdqu %%ymm9, 288(%[acc])\n\tvmovdqu %%ymm10, 320(%[acc])\n\tvmovdqu %%ymm11, 352(%[acc])\n\t"
            : [k] "+r"(kk)
            : [x0] "r"(x0), [x1] "r"(x1), [x2] "r"(x2), [w0] "r"(w0), [w1] "r"(w1), [w2] "r"(w2), [w3] "r"(w3),
              [kend] "r"(K32), [K] "r"((long)K), [acc] "r"(acc)
            : "cc", "memory", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10",
              "xmm11", "xmm12", "xmm13", "xmm14", "xmm15");
#undef Q8U_ASM_STEP
    }
    c00 = acc[0], c10 = acc[1], c20 = acc[2], c01 = acc[3], c11 = acc[4], c21 = acc[5];
    c02 = acc[6], c12 = acc[7], c22 = acc[8], c03 = acc[9], c13 = acc[10], c23 = acc[11];
    k = K;
#else
    for (; k + 32 <= K; k += 32) Q8U_STEP34(Q8U_LD32, k);
#endif
    if (k < K) Q8U_STEP34(Q8U_LD16, k);
    const vf wsv = vf_load(ws), bv = bias ? vf_load(bias) : vf_zero();
    const __m128i off = _mm_slli_epi32(_mm_loadu_si128((const __m128i *)wsum), 7);
    vf_store(y, vf_fma_s(bv, vf_mul(vi_to_vf(_mm_sub_epi32(x86_hsum4(c00, c01, c02, c03), off)), wsv), xs[0]));
    vf_store(y + ldy, vf_fma_s(bv, vf_mul(vi_to_vf(_mm_sub_epi32(x86_hsum4(c10, c11, c12, c13), off)), wsv), xs[1]));
    vf_store(y + 2 * (size_t)ldy, vf_fma_s(bv, vf_mul(vi_to_vf(_mm_sub_epi32(x86_hsum4(c20, c21, c22, c23), off)), wsv), xs[2]));
}
static int32_t dot_q8u(const uint8_t *x, const int8_t *w, int K) {
    __m256i c = _mm256_setzero_si256();
    int k = 0;
    for (; k + 32 <= K; k += 32) q8u_step(&c, x, K, w, k, 1, 1, 1);
    if (k < K) q8u_step(&c, x, K, w, k, 0, 1, 1);
    const __m128i h = _mm_add_epi32(_mm256_castsi256_si128(c), _mm256_extracti128_si256(c, 1));
    return vi_sum(h);
}
#define Q8U_ROWS(MR, NR)                                                                                             \
    do {                                                                                                               \
        const uint8_t *x = X + (size_t)m * K;                                                                          \
        float *y = Y + (size_t)m * N;                                                                                  \
        int n = n0;                                                                                                    \
        if ((MR) == 3 && (NR) == 4)                                                                                    \
            for (; n + 4 <= n1; n += 4)                                                                                \
                tile_q8u_3x4(x, K, W->q + (size_t)n * K, W->wsum + n, W->s + n, xs + m, bias ? bias + n : NULL, y + n, N); \
        for (; n + (NR) <= n1; n += (NR))                                                                              \
            tile_q8u(x, K, W->q + (size_t)n * K, W->wsum + n, W->s + n, xs + m, bias ? bias + n : NULL, y + n, N, MR, NR); \
        for (; n + 4 <= n1; n += 4)                                                                                    \
            tile_q8u(x, K, W->q + (size_t)n * K, W->wsum + n, W->s + n, xs + m, bias ? bias + n : NULL, y + n, N, MR, 4); \
        for (; n < n1; n++)                                                                                            \
            for (int i = 0; i < (MR); i++) {                                                                           \
                const int32_t s = dot_q8u(x + (size_t)i * K, W->q + (size_t)n * K, K) - 128 * W->wsum[n];             \
                y[(size_t)i * N + n] = TSTT_FMAF((float)s * W->s[n], xs[m + i], bias ? bias[n] : 0.f);                \
            }                                                                                                          \
    } while (0)
/* N-outer cache blocking: with several row strips, the columns go in panels of Q8U_NB, so a panel's
 * weights (Q8U_NB x K bytes, 32 KiB at K = 512) stay in L1 across all the strips instead of streaming from L2 once
 * per 3-row strip. 84x2048x512 on an AVX-VNNI core: 247 -> 317 GMAC/s, about what a packed outer-product
 * weight layout reached, with no change to the file format. The integer sums are exact, so any panel
 * order gives the same output. */
#define Q8U_NB 64
static void gemm_q8u(const mat_t *W, const float *bias, const uint8_t *X, const float *xs, int M, float *Y, int n0, int n1) {
    const int N = W->N, K = W->K;
    if (M >= 2 * Q8U_MR && n1 - n0 > Q8U_NB) {
        for (int p = n0; p < n1; p += Q8U_NB) gemm_q8u(W, bias, X, xs, M, Y, p, p + Q8U_NB < n1 ? p + Q8U_NB : n1);
        return;
    }
    int m = 0;
    for (; m + Q8U_MR <= M; m += Q8U_MR) Q8U_ROWS(Q8U_MR, Q8U_NR);
    for (; m + 2 <= M; m += 2) Q8U_ROWS(2, Q8U_NR2);
    if (m < M) Q8U_ROWS(1, Q8U_NR1);
}
#define GEMM_Q8U gemm_q8u
#else
#define GEMM_Q8U NULL
#endif

/* Per-channel int8 (G == K). The integer sums are exact, so the tiling (which differs by ISA) never changes results. */
static void gemm_q8_pc(const mat_t *W, const float *bias, const int8_t *X, const float *xs, int M, float *Y, int n0, int n1) {
    const int N = W->N, K = W->K;
    int m = 0;
    Q8_TILING();
}

/* Grouped int8 (G < K, e.g. unpacked 4-bit kept grouped; only with --q4-grouped): 4x4 tile; int32 per group folded
 * into f32 accumulators. Leftover rows use dot_q, which folds the groups in a different order (not tuned). */
static void gemm_q8_grouped(const mat_t *W, const float *bias, const int8_t *X, const float *xs, int M, float *Y, int n0, int n1) {
    const int N = W->N, K = W->K, G = W->G, NG = K / G;
    int m = 0;
    for (; m + 4 <= M; m += 4) {
        const int8_t *x0 = X + (size_t)m * K, *x1 = x0 + K, *x2 = x1 + K, *x3 = x2 + K;
        int n = n0;
        for (; n + 4 <= n1; n += 4) {
            const int8_t *w0 = W->q + (size_t)n * K, *w1 = w0 + K, *w2 = w1 + K, *w3 = w2 + K;
            const float *s0 = W->s + (size_t)n * NG, *s1 = s0 + NG, *s2 = s1 + NG, *s3 = s2 + NG;
            vf f[4][4];
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++) f[i][j] = vf_zero();
            for (int g = 0; g < NG; g++) {
                vi c[4][4];
                for (int i = 0; i < 4; i++)
                    for (int j = 0; j < 4; j++) c[i][j] = vi_zero();
                for (int k = g * G; k < (g + 1) * G; k += 16) {
                    vb a0 = vb_load(x0 + k), a1 = vb_load(x1 + k), a2 = vb_load(x2 + k), a3 = vb_load(x3 + k);
                    vb b0 = vb_load(w0 + k), b1 = vb_load(w1 + k), b2 = vb_load(w2 + k), b3 = vb_load(w3 + k);
                    c[0][0] = vi_dot(c[0][0], a0, b0); c[0][1] = vi_dot(c[0][1], a0, b1);
                    c[0][2] = vi_dot(c[0][2], a0, b2); c[0][3] = vi_dot(c[0][3], a0, b3);
                    c[1][0] = vi_dot(c[1][0], a1, b0); c[1][1] = vi_dot(c[1][1], a1, b1);
                    c[1][2] = vi_dot(c[1][2], a1, b2); c[1][3] = vi_dot(c[1][3], a1, b3);
                    c[2][0] = vi_dot(c[2][0], a2, b0); c[2][1] = vi_dot(c[2][1], a2, b1);
                    c[2][2] = vi_dot(c[2][2], a2, b2); c[2][3] = vi_dot(c[2][3], a2, b3);
                    c[3][0] = vi_dot(c[3][0], a3, b0); c[3][1] = vi_dot(c[3][1], a3, b1);
                    c[3][2] = vi_dot(c[3][2], a3, b2); c[3][3] = vi_dot(c[3][3], a3, b3);
                }
                const float sc[4] = {s0[g], s1[g], s2[g], s3[g]};
                for (int i = 0; i < 4; i++)
                    for (int j = 0; j < 4; j++) f[i][j] = vf_fma_s(f[i][j], vi_to_vf(c[i][j]), sc[j]);
            }
            const vf bv = bias ? vf_load(bias + n) : vf_zero();
            for (int i = 0; i < 4; i++)
                vf_store(Y + (size_t)(m + i) * N + n, vf_fma_s(bv, vf_hsum4(f[i][0], f[i][1], f[i][2], f[i][3]), xs[m + i]));
        }
        for (; n < n1; n++)
            for (int i = 0; i < 4; i++)
                Y[(size_t)(m + i) * N + n] = dot_q(X + (size_t)(m + i) * K, W->q + (size_t)n * K, W->s + (size_t)n * NG, K, G) *
                                                 xs[m + i] + (bias ? bias[n] : 0.f);
    }
    for (; m < M; m++)
        for (int n = n0; n < n1; n++)
            Y[(size_t)m * N + n] =
                dot_q(X + (size_t)m * K, W->q + (size_t)n * K, W->s + (size_t)n * NG, K, G) * xs[m] + (bias ? bias[n] : 0.f);
}

static void gemm_q8(const mat_t *W, const float *bias, const int8_t *X, const float *xs, int M, float *Y, int n0, int n1) {
    if (W->G == W->K) gemm_q8_pc(W, bias, X, xs, M, Y, n0, n1);
    else gemm_q8_grouped(W, bias, X, xs, M, Y, n0, n1);
}

/* ------------------------------------------------------------------ elementwise */
static void layernorm(const float *x, int M, int D, const float *g, const float *b, float *out) {
    for (int m = 0; m < M; m++) {
        const float *r = x + (size_t)m * D;
        float *o = out + (size_t)m * D;
        float mean, var;
        if (D % 4 == 0) { /* four vector accumulators: reductions are latency-bound otherwise */
            vf s0 = vf_zero(), s1 = vf_zero(), s2 = vf_zero(), s3 = vf_zero();
            int k = 0;
#ifdef TSTT_X86_256 /* ymm lanes [s0 | s1] and [s2 | s3]: the same four partial sums, so the same result */
            __m256 y01 = _mm256_setzero_ps(), y23 = y01;
            for (; k + 16 <= D; k += 16) {
                y01 = _mm256_add_ps(y01, _mm256_loadu_ps(r + k));
                y23 = _mm256_add_ps(y23, _mm256_loadu_ps(r + k + 8));
            }
            s0 = _mm256_castps256_ps128(y01), s1 = _mm256_extractf128_ps(y01, 1);
            s2 = _mm256_castps256_ps128(y23), s3 = _mm256_extractf128_ps(y23, 1);
#else
            for (; k + 16 <= D; k += 16) {
                s0 = vf_add(s0, vf_load(r + k)); s1 = vf_add(s1, vf_load(r + k + 4));
                s2 = vf_add(s2, vf_load(r + k + 8)); s3 = vf_add(s3, vf_load(r + k + 12));
            }
#endif
            for (; k < D; k += 4) s0 = vf_add(s0, vf_load(r + k));
            mean = vf_sum(vf_add(vf_add(s0, s1), vf_add(s2, s3))) / D;
            const vf vm = vf_set1(mean);
            s0 = s1 = s2 = s3 = vf_zero();
            k = 0;
#ifdef TSTT_X86_256
            const __m256 ym = _mm256_set1_ps(mean);
            y01 = y23 = _mm256_setzero_ps();
            for (; k + 16 <= D; k += 16) {
                const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(r + k), ym), d1 = _mm256_sub_ps(_mm256_loadu_ps(r + k + 8), ym);
                y01 = _mm256_fmadd_ps(d0, d0, y01);
                y23 = _mm256_fmadd_ps(d1, d1, y23);
            }
            s0 = _mm256_castps256_ps128(y01), s1 = _mm256_extractf128_ps(y01, 1);
            s2 = _mm256_castps256_ps128(y23), s3 = _mm256_extractf128_ps(y23, 1);
#else
            for (; k + 16 <= D; k += 16) {
                const vf d0 = vf_sub(vf_load(r + k), vm), d1 = vf_sub(vf_load(r + k + 4), vm);
                const vf d2 = vf_sub(vf_load(r + k + 8), vm), d3 = vf_sub(vf_load(r + k + 12), vm);
                s0 = vf_fma(s0, d0, d0); s1 = vf_fma(s1, d1, d1); s2 = vf_fma(s2, d2, d2); s3 = vf_fma(s3, d3, d3);
            }
#endif
            for (; k < D; k += 4) { const vf d0 = vf_sub(vf_load(r + k), vm); s0 = vf_fma(s0, d0, d0); }
            var = vf_sum(vf_add(vf_add(s0, s1), vf_add(s2, s3)));
            const float inv = 1.f / sqrtf(var / D + 1e-5f);
            k = 0;
#ifdef TSTT_X86_256
            {
                const __m256 yi = _mm256_set1_ps(inv);
                if (g)
                    for (; k + 8 <= D; k += 8)
                        _mm256_storeu_ps(o + k, _mm256_fmadd_ps(_mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(r + k), ym), yi),
                                                                _mm256_loadu_ps(g + k), _mm256_loadu_ps(b + k)));
                else
                    for (; k + 8 <= D; k += 8) _mm256_storeu_ps(o + k, _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(r + k), ym), yi));
            }
#endif
            if (g)
                for (; k < D; k += 4)
                    vf_store(o + k, vf_fma(vf_load(b + k), vf_mul_s(vf_sub(vf_load(r + k), vm), inv), vf_load(g + k)));
            else
                for (; k < D; k += 4) vf_store(o + k, vf_mul_s(vf_sub(vf_load(r + k), vm), inv));
            continue;
        }
        mean = 0.f, var = 0.f;
        for (int k = 0; k < D; k++) mean += r[k];
        mean /= D;
        for (int k = 0; k < D; k++) var += (r[k] - mean) * (r[k] - mean);
        const float inv = 1.f / sqrtf(var / D + 1e-5f);
        if (g)
            for (int k = 0; k < D; k++) o[k] = (r[k] - mean) * inv * g[k] + b[k];
        else
            for (int k = 0; k < D; k++) o[k] = (r[k] - mean) * inv;
    }
}

static void silu(float *x, int n) {
    const vf one = vf_set1(1.f), zero = vf_zero();
    int i = 0;
#ifdef TSTT_X86_256 /* elementwise: the same operations per element as the 4-lane loop (vf8_exp == vf_exp) */
    {
        const __m256 one8 = _mm256_set1_ps(1.f), zero8 = _mm256_setzero_ps();
        for (; i + 16 <= n; i += 16) {
            const __m256 a = _mm256_loadu_ps(x + i), b = _mm256_loadu_ps(x + i + 8);
            _mm256_storeu_ps(x + i, _mm256_div_ps(a, _mm256_add_ps(one8, vf8_exp(_mm256_sub_ps(zero8, a)))));
            _mm256_storeu_ps(x + i + 8, _mm256_div_ps(b, _mm256_add_ps(one8, vf8_exp(_mm256_sub_ps(zero8, b)))));
        }
    }
#endif
    for (; i + 8 <= n; i += 8) {
        const vf a = vf_load(x + i), b = vf_load(x + i + 4);
        vf_store(x + i, vf_div(a, vf_add(one, vf_exp(vf_sub(zero, a)))));
        vf_store(x + i + 4, vf_div(b, vf_add(one, vf_exp(vf_sub(zero, b)))));
    }
    for (; i < n; i++) x[i] = x[i] / (1.f + tstt_fexp(-x[i]));
}

static void glu(const float *x, int T, int d, float *out) {
    const vf one = vf_set1(1.f), zero = vf_zero();
    for (int t = 0; t < T; t++) {
        const float *r = x + (size_t)t * 2 * d;
        float *o = out + (size_t)t * d;
        int c = 0;
#ifdef TSTT_X86_256
        {
            const __m256 one8 = _mm256_set1_ps(1.f), zero8 = _mm256_setzero_ps();
            for (; c + 8 <= d; c += 8)
                _mm256_storeu_ps(o + c, _mm256_div_ps(_mm256_loadu_ps(r + c), _mm256_add_ps(one8, vf8_exp(_mm256_sub_ps(zero8, _mm256_loadu_ps(r + d + c))))));
        }
#endif
        for (; c + 4 <= d; c += 4) vf_store(o + c, vf_div(vf_load(r + c), vf_add(one, vf_exp(vf_sub(zero, vf_load(r + d + c))))));
        for (; c < d; c++) o[c] = r[c] / (1.f + tstt_fexp(-r[d + c]));
    }
}

#ifdef TSTT_X86_256
/* 8 lanes; the exp sum keeps the 4-lane version's two accumulators as the ymm halves [s0 | s1], and the maximum is
 * order-independent, so the result is the 4-lane version's bit for bit */
static void softmax_add(const float *s, const float *b, float *a, int T) {
    float mx, sum;
    int j = 0;
    __m256 ym = _mm256_set1_ps(-INFINITY);
    for (; j + 8 <= T; j += 8) {
        const __m256 v = _mm256_add_ps(_mm256_loadu_ps(s + j), _mm256_loadu_ps(b + j));
        _mm256_storeu_ps(a + j, v);
        ym = _mm256_blendv_ps(ym, v, _mm256_cmp_ps(v, ym, _CMP_GT_OQ));
    }
    vf vm = vf_max(_mm256_castps256_ps128(ym), _mm256_extractf128_ps(ym, 1));
    for (; j + 4 <= T; j += 4) {
        const vf v = vf_add(vf_load(s + j), vf_load(b + j));
        vf_store(a + j, v);
        vm = vf_max(v, vm);
    }
    mx = vf_hmax(vm);
    for (; j < T; j++) { a[j] = s[j] + b[j]; mx = a[j] > mx ? a[j] : mx; }
    const __m256 ymx = _mm256_set1_ps(mx);
    __m256 y01 = _mm256_setzero_ps();
    for (j = 0; j + 8 <= T; j += 8) {
        const __m256 e = vf8_exp(_mm256_sub_ps(_mm256_loadu_ps(a + j), ymx));
        _mm256_storeu_ps(a + j, e);
        y01 = _mm256_add_ps(y01, e);
    }
    sum = vf_sum(vf_add(_mm256_castps256_ps128(y01), _mm256_extractf128_ps(y01, 1)));
    for (; j < T; j++) { a[j] = tstt_fexp(a[j] - mx); sum += a[j]; }
    const float inv = 1.f / sum;
    const __m256 yi = _mm256_set1_ps(inv);
    for (j = 0; j + 8 <= T; j += 8) _mm256_storeu_ps(a + j, _mm256_mul_ps(_mm256_loadu_ps(a + j), yi));
    for (; j + 4 <= T; j += 4) vf_store(a + j, vf_mul_s(vf_load(a + j), inv));
    for (; j < T; j++) a[j] *= inv;
}
#else
static void softmax_add(const float *s, const float *b, float *a, int T) {
    float mx = -INFINITY, sum = 0.f;
    int j = 0;
    vf vm = vf_set1(-INFINITY);
    for (; j + 4 <= T; j += 4) {
        const vf v = vf_add(vf_load(s + j), vf_load(b + j));
        vf_store(a + j, v);
        vm = vf_max(v, vm);
    }
    mx = vf_hmax(vm);
    for (; j < T; j++) { a[j] = s[j] + b[j]; mx = a[j] > mx ? a[j] : mx; }
    const vf vmx = vf_set1(mx);
    vf s0 = vf_zero(), s1 = vf_zero();
    for (j = 0; j + 8 <= T; j += 8) {
        const vf e0 = vf_exp(vf_sub(vf_load(a + j), vmx)), e1 = vf_exp(vf_sub(vf_load(a + j + 4), vmx));
        vf_store(a + j, e0);
        vf_store(a + j + 4, e1);
        s0 = vf_add(s0, e0);
        s1 = vf_add(s1, e1);
    }
    sum = vf_sum(vf_add(s0, s1));
    for (; j < T; j++) { a[j] = tstt_fexp(a[j] - mx); sum += a[j]; }
    const float inv = 1.f / sum;
    for (j = 0; j + 4 <= T; j += 4) vf_store(a + j, vf_mul_s(vf_load(a + j), inv));
    for (; j < T; j++) a[j] *= inv;
}
#endif

static void dwconv(const float *x, int T, int C, int K, const float *w, const float *b, float *out, int t0, int t1) {
    const int pad = (K - 1) / 2;
    for (int t = t0; t < t1; t++) {
        const int j0 = t < pad ? pad - t : 0, j1 = t + K - pad > T ? T - t + pad : K; /* taps inside [0, T) */
        float *o = out + (size_t)t * C;
        int c = 0;
#ifdef TSTT_X86_256 /* per channel the same FMA chain (b, then taps in order) on 8 lanes */
        for (; c + 64 <= C; c += 64) {
            __m256 a[8];
            for (int i = 0; i < 8; i++) a[i] = _mm256_loadu_ps(b + c + 8 * i);
            for (int j = j0; j < j1; j++) {
                const float *xj = x + (size_t)(t + j - pad) * C + c, *wj = w + (size_t)j * C + c;
                for (int i = 0; i < 8; i++) a[i] = _mm256_fmadd_ps(_mm256_loadu_ps(xj + 8 * i), _mm256_loadu_ps(wj + 8 * i), a[i]);
            }
            for (int i = 0; i < 8; i++) _mm256_storeu_ps(o + c + 8 * i, a[i]);
        }
        for (; c + 8 <= C; c += 8) {
            __m256 a = _mm256_loadu_ps(b + c);
            for (int j = j0; j < j1; j++)
                a = _mm256_fmadd_ps(_mm256_loadu_ps(x + (size_t)(t + j - pad) * C + c), _mm256_loadu_ps(w + (size_t)j * C + c), a);
            _mm256_storeu_ps(o + c, a);
        }
#endif
        for (; c + 32 <= C; c += 32) { /* 8 accumulators stay in registers across the taps */
            vf a[8];
            for (int i = 0; i < 8; i++) a[i] = vf_load(b + c + 4 * i);
            for (int j = j0; j < j1; j++) {
                const float *xj = x + (size_t)(t + j - pad) * C + c, *wj = w + (size_t)j * C + c;
                for (int i = 0; i < 8; i++) a[i] = vf_fma(a[i], vf_load(xj + 4 * i), vf_load(wj + 4 * i));
            }
            for (int i = 0; i < 8; i++) vf_store(o + c + 4 * i, a[i]);
        }
        for (; c < C; c += 4) {
            vf a = vf_load(b + c);
            for (int j = j0; j < j1; j++) a = vf_fma(a, vf_load(x + (size_t)(t + j - pad) * C + c), vf_load(w + (size_t)j * C + c));
            vf_store(o + c, a);
        }
    }
}

/* ------------------------------------------------------------------ subsampling convolutions */
/* Generic versions: the loops model.c had, unchanged (same expressions, so the same contraction as before). In the
 * AVX2 tables (built with -mfma) they only do the C % 8 tail, which must stay unfused like the vector part: the
 * product and the sum are separate statements there (no compiler contracts across statements). */
#if defined(__AVX2__) && !defined(TSTT_SCALAR_PATH)
static inline float sub_mac_unfused(float acc, float w, float x) {
    const float p = w * x;
    return acc + p;
}
#define CONV0_MAC(o, w, v) (o) = sub_mac_unfused((o), (w), (v))
#define DW_MAC(o, w, x) (o) = sub_mac_unfused((o), (w), (x))
#else
#define CONV0_MAC(o, w, v) (o) += (w) * (v)
#define DW_MAC(o, w, x) (o) = TSTT_FMAF((w), (x), (o))
#endif
static void conv0_c(const float *mel, int T, int F0, int t, int C, const float *w, const float *b, float *o, int c0) {
    const int F1 = (F0 - 1) / 2 + 1;
    for (int f = 0; f < F1; f++, o += C) {
        for (int c = c0; c < C; c++) o[c] = b[c];
        for (int kh = 0; kh < 3; kh++) {
            const int ti = 2 * t - 1 + kh;
            if (ti < 0 || ti >= T) continue;
            for (int kw = 0; kw < 3; kw++) {
                const int fi = 2 * f - 1 + kw;
                if (fi < 0 || fi >= F0) continue;
                const float v = mel[(size_t)ti * F0 + fi];
                for (int c = c0; c < C; c++) CONV0_MAC(o[c], w[(kh * 3 + kw) * C + c], v);
            }
        }
        for (int c = c0; c < C; c++) o[c] = o[c] > 0.f ? o[c] : 0.f;
    }
}
static void dw3x3s2_c(const float *in, int Fi, int Fo, int C, const float *w, const float *b, float *orow, int c0) {
    for (int f = 0; f < Fo; f++) {
        float *o = orow + (size_t)f * C;
        for (int c = c0; c < C; c++) o[c] = b[c];
        for (int kh = 0; kh < 3; kh++) {
            const float *irow = in + (size_t)kh * Fi * C;
            for (int kw = 0; kw < 3; kw++) {
                const int fi = 2 * f - 1 + kw;
                if (fi < 0 || fi >= Fi) continue;
                const float *x = irow + (size_t)fi * C, *wk = w + (size_t)(kh * 3 + kw) * C;
                for (int c = c0; c < C; c++) DW_MAC(o[c], wk[c], x[c]);
            }
        }
    }
}

#if defined(__AVX2__) && !defined(TSTT_SCALAR_PATH)
/* AVX2: 8 channels per register, up to 4 registers held across the taps. The arithmetic per output is the generic
 * one on x86 (the library has no FMA there): b, then + (w * x) per valid tap, unfused (mul, then add), so the result
 * is bit-identical to the baseline table and to every earlier x86 build. (Relies on no FP contraction of intrinsics:
 * -std=c99 means -ffp-contract=off for GCC; clang does not fuse across separate intrinsics.) */
#define SUB_MAC(acc, wv, xv) _mm256_add_ps((acc), _mm256_mul_ps((wv), (xv)))
static void conv0(const float *mel, int T, int F0, int t, int C, const float *w, const float *b, float *out) {
    const int F1 = (F0 - 1) / 2 + 1, C8 = C / 8 * 8;
    const __m256 zero = _mm256_setzero_ps();
    float *o = out;
    for (int f = 0; f < F1; f++, o += C) {
        int tap[9], nt = 0; /* valid taps in (kh, kw) order, and their input values */
        float v[9];
        for (int kh = 0; kh < 3; kh++) {
            const int ti = 2 * t - 1 + kh;
            if (ti < 0 || ti >= T) continue;
            for (int kw = 0; kw < 3; kw++) {
                const int fi = 2 * f - 1 + kw;
                if (fi < 0 || fi >= F0) continue;
                tap[nt] = kh * 3 + kw, v[nt++] = mel[(size_t)ti * F0 + fi];
            }
        }
        int c = 0;
        for (; c + 32 <= C; c += 32) {
            __m256 a0 = _mm256_loadu_ps(b + c), a1 = _mm256_loadu_ps(b + c + 8), a2 = _mm256_loadu_ps(b + c + 16), a3 = _mm256_loadu_ps(b + c + 24);
            for (int i = 0; i < nt; i++) {
                const float *wk = w + (size_t)tap[i] * C + c;
                const __m256 vv = _mm256_set1_ps(v[i]);
                a0 = SUB_MAC(a0, _mm256_loadu_ps(wk), vv); a1 = SUB_MAC(a1, _mm256_loadu_ps(wk + 8), vv);
                a2 = SUB_MAC(a2, _mm256_loadu_ps(wk + 16), vv); a3 = SUB_MAC(a3, _mm256_loadu_ps(wk + 24), vv);
            }
            /* ReLU as o > 0 ? o : 0: max(o, 0) returns the second operand for NaN and for -0, as the C expression */
            _mm256_storeu_ps(o + c, _mm256_max_ps(a0, zero)); _mm256_storeu_ps(o + c + 8, _mm256_max_ps(a1, zero));
            _mm256_storeu_ps(o + c + 16, _mm256_max_ps(a2, zero)); _mm256_storeu_ps(o + c + 24, _mm256_max_ps(a3, zero));
        }
        for (; c < C8; c += 8) {
            __m256 a = _mm256_loadu_ps(b + c);
            for (int i = 0; i < nt; i++) a = SUB_MAC(a, _mm256_loadu_ps(w + (size_t)tap[i] * C + c), _mm256_set1_ps(v[i]));
            _mm256_storeu_ps(o + c, _mm256_max_ps(a, zero));
        }
    }
    if (C8 < C) conv0_c(mel, T, F0, t, C, w, b, out, C8); /* channels [C8, C) of every f (C % 8 != 0 only) */
}
static void dw3x3s2(const float *in, int Fi, int Fo, int C, const float *w, const float *b, float *orow) {
    const int C8 = C / 8 * 8;
    for (int f = 0; f < Fo; f++) {
        float *o = orow + (size_t)f * C;
        const float *x[9], *wt[9];
        int nt = 0;
        for (int kh = 0; kh < 3; kh++)
            for (int kw = 0; kw < 3; kw++) {
                const int fi = 2 * f - 1 + kw;
                if (fi < 0 || fi >= Fi) continue;
                x[nt] = in + ((size_t)kh * Fi + fi) * C, wt[nt++] = w + (size_t)(kh * 3 + kw) * C;
            }
        int c = 0;
        for (; c + 32 <= C; c += 32) {
            __m256 a0 = _mm256_loadu_ps(b + c), a1 = _mm256_loadu_ps(b + c + 8), a2 = _mm256_loadu_ps(b + c + 16), a3 = _mm256_loadu_ps(b + c + 24);
            for (int i = 0; i < nt; i++) {
                const float *xi = x[i] + c, *wi = wt[i] + c;
                a0 = SUB_MAC(a0, _mm256_loadu_ps(wi), _mm256_loadu_ps(xi));
                a1 = SUB_MAC(a1, _mm256_loadu_ps(wi + 8), _mm256_loadu_ps(xi + 8));
                a2 = SUB_MAC(a2, _mm256_loadu_ps(wi + 16), _mm256_loadu_ps(xi + 16));
                a3 = SUB_MAC(a3, _mm256_loadu_ps(wi + 24), _mm256_loadu_ps(xi + 24));
            }
            _mm256_storeu_ps(o + c, a0); _mm256_storeu_ps(o + c + 8, a1);
            _mm256_storeu_ps(o + c + 16, a2); _mm256_storeu_ps(o + c + 24, a3);
        }
        for (; c < C8; c += 8) {
            __m256 a = _mm256_loadu_ps(b + c);
            for (int i = 0; i < nt; i++) a = SUB_MAC(a, _mm256_loadu_ps(wt[i] + c), _mm256_loadu_ps(x[i] + c));
            _mm256_storeu_ps(o + c, a);
        }
    }
    if (C8 < C) dw3x3s2_c(in, Fi, Fo, C, w, b, orow, C8);
}
#else
static void conv0(const float *mel, int T, int F0, int t, int C, const float *w, const float *b, float *o) {
    conv0_c(mel, T, F0, t, C, w, b, o, 0);
}
static void dw3x3s2(const float *in, int Fi, int Fo, int C, const float *w, const float *b, float *o) {
    dw3x3s2_c(in, Fi, Fo, C, w, b, o, 0);
}
#endif
static void add(float *x, const float *y, int n) {
    int i = 0;
#ifdef TSTT_X86_256
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(x + i, _mm256_add_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
#endif
    for (; i < n; i += 4) vf_store(x + i, vf_add(vf_load(x + i), vf_load(y + i)));
}

/* ------------------------------------------------------------------ TDT prediction network */
/* LSTM cell from the gate pre-activations (PyTorch order i, f, g, o): c = sig(f) c + sig(i) tanh(g), h = sig(o) tanh(c),
 * with sig(x) = 1 / (1 + exp(-x)) and tanh(x) = 2 / (1 + exp(-2x)) - 1 on the table's exp (tstt_fexp / vf_exp, ~1e-7
 * relative error). Not bit-identical to libm expf / tanhf (the default path in model.c). */
static inline float lstm_sig(float x) { return 1.f / (1.f + tstt_fexp(-x)); }
static inline float lstm_tanh(float x) { return 2.f / (1.f + tstt_fexp(-2.f * x)) - 1.f; }
static void lstm_cell(const float *g, float *c, float *h, int H) {
    int j = 0;
#ifdef TSTT_X86_256
    {
        const __m256 one = _mm256_set1_ps(1.f), two = _mm256_set1_ps(2.f), zero = _mm256_setzero_ps(), m2 = _mm256_set1_ps(-2.f);
#define SIG8(x) _mm256_div_ps(one, _mm256_add_ps(one, vf8_exp(_mm256_sub_ps(zero, (x)))))
#define TANH8(x) _mm256_sub_ps(_mm256_div_ps(two, _mm256_add_ps(one, vf8_exp(_mm256_mul_ps(m2, (x))))), one)
        for (; j + 8 <= H; j += 8) {
            const __m256 ig = SIG8(_mm256_loadu_ps(g + j)), fg = SIG8(_mm256_loadu_ps(g + H + j));
            const __m256 gg = TANH8(_mm256_loadu_ps(g + 2 * H + j)), og = SIG8(_mm256_loadu_ps(g + 3 * H + j));
            const __m256 cn = _mm256_add_ps(_mm256_mul_ps(fg, _mm256_loadu_ps(c + j)), _mm256_mul_ps(ig, gg));
            _mm256_storeu_ps(c + j, cn);
            _mm256_storeu_ps(h + j, _mm256_mul_ps(og, TANH8(cn)));
        }
#undef SIG8
#undef TANH8
    }
#endif
    {
        const vf one = vf_set1(1.f), two = vf_set1(2.f), zero = vf_zero();
#define SIG4(x) vf_div(one, vf_add(one, vf_exp(vf_sub(zero, (x)))))
#define TANH4(x) vf_sub(vf_div(two, vf_add(one, vf_exp(vf_mul_s((x), -2.f)))), one)
        for (; j + 4 <= H; j += 4) {
            const vf ig = SIG4(vf_load(g + j)), fg = SIG4(vf_load(g + H + j));
            const vf gg = TANH4(vf_load(g + 2 * H + j)), og = SIG4(vf_load(g + 3 * H + j));
            const vf cn = vf_add(vf_mul(fg, vf_load(c + j)), vf_mul(ig, gg));
            vf_store(c + j, cn);
            vf_store(h + j, vf_mul(og, TANH4(cn)));
        }
#undef SIG4
#undef TANH4
    }
    for (; j < H; j++) {
        const float ig = lstm_sig(g[j]), fg = lstm_sig(g[H + j]), gg = lstm_tanh(g[2 * H + j]), og = lstm_sig(g[3 * H + j]);
        const float p = fg * c[j], q = ig * gg; /* separate statements: no contraction, as the vector paths */
        c[j] = p + q;
        h[j] = og * lstm_tanh(c[j]);
    }
}

/* ------------------------------------------------------------------ int4 -> int8 (load time) */
/* Per group the 16 possible results round((q * s) * inv) are tabulated and every weight is a table lookup, which equals
 * evaluating (q * s) * inv per weight; max|q * s| over a group = max|q| * |s| exactly (rounding is monotone). */
static int nib4(unsigned v) { return v < 8 ? (int)v : (int)v - 16; } /* signed value of a nibble */
#if defined(__ARM_NEON) && !defined(TSTT_SCALAR_PATH)
static float q4_row(const uint8_t *pr, const float *sg, int K, int G, int8_t *qr) {
    static const uint8_t absn[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 7, 6, 5, 4, 3, 2, 1};
    static const float nv[16] = {0, 1, 2, 3, 4, 5, 6, 7, -8, -7, -6, -5, -4, -3, -2, -1};
    const uint8x16_t tabs = vld1q_u8(absn), lo4 = vdupq_n_u8(15);
    const int NG = K / G;
    float amax = 0.f;
    for (int g = 0; g < NG; g++) {
        uint8x8_t mx = vdup_n_u8(0);
        for (int i = g * G / 2; i < (g + 1) * G / 2; i += 8) {
            const uint8x8_t b = vld1_u8(pr + i);
            mx = vmax_u8(mx, vmax_u8(vqtbl1_u8(tabs, vand_u8(b, vget_low_u8(lo4))), vqtbl1_u8(tabs, vshr_n_u8(b, 4))));
        }
        const float v = fabsf((float)vmaxv_u8(mx) * sg[g]);
        amax = v > amax ? v : amax;
    }
    const float inv = amax > 0 ? 127.f / amax : 0.f;
    for (int g = 0; g < NG; g++) {
        /* same arithmetic as the scalar table: (q * s) * inv, round to nearest even, clamp to +-127 */
        const float32x4_t sv = vdupq_n_f32(sg[g]), iv = vdupq_n_f32(inv);
        int32x4_t r[4];
        for (int j = 0; j < 4; j++) {
            r[j] = vcvtnq_s32_f32(vmulq_f32(vmulq_f32(vld1q_f32(nv + 4 * j), sv), iv));
            r[j] = vmaxq_s32(vminq_s32(r[j], vdupq_n_s32(127)), vdupq_n_s32(-127));
        }
        const int8x16_t lut = vcombine_s8(vmovn_s16(vcombine_s16(vmovn_s32(r[0]), vmovn_s32(r[1]))),
                                          vmovn_s16(vcombine_s16(vmovn_s32(r[2]), vmovn_s32(r[3]))));
        for (int i = g * G / 2; i < (g + 1) * G / 2; i += 8) {
            const uint8x8_t b = vld1_u8(pr + i);
            int8x8x2_t o;
            o.val[0] = vqtbl1_s8(lut, vand_u8(b, vget_low_u8(lo4)));
            o.val[1] = vqtbl1_s8(lut, vshr_n_u8(b, 4));
            vst2_s8(qr + 2 * i, o); /* interleaved: low nibble first */
        }
    }
    return amax;
}
#elif defined(__AVX2__) && !defined(TSTT_SCALAR_PATH)
/* AVX2 (SSSE3 pshufb on 8 packed bytes = 16 weights at a time). The table is computed with the scalar arithmetic:
 * two separate multiplies (no FMA), cvtps rounds half to even (default MXCSR, as lrintf), clamp to +-127. */
static float q4_row(const uint8_t *pr, const float *sg, int K, int G, int8_t *qr) {
    const __m128i absn = _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 7, 6, 5, 4, 3, 2, 1), lo4 = _mm_set1_epi8(15);
    const __m128 nv0 = _mm_setr_ps(0, 1, 2, 3), nv1 = _mm_setr_ps(4, 5, 6, 7), nv2 = _mm_setr_ps(-8, -7, -6, -5),
                 nv3 = _mm_setr_ps(-4, -3, -2, -1);
    const int NG = K / G;
    float amax = 0.f;
    for (int g = 0; g < NG; g++) {
        __m128i mx = _mm_setzero_si128();
        for (int i = g * G / 2; i < (g + 1) * G / 2; i += 8) {
            const __m128i b = _mm_loadl_epi64((const __m128i *)(pr + i));
            mx = _mm_max_epu8(mx, _mm_max_epu8(_mm_shuffle_epi8(absn, _mm_and_si128(b, lo4)),
                                               _mm_shuffle_epi8(absn, _mm_and_si128(_mm_srli_epi16(b, 4), lo4))));
        }
        mx = _mm_max_epu8(mx, _mm_srli_epi64(mx, 32));
        mx = _mm_max_epu8(mx, _mm_srli_epi64(mx, 16));
        mx = _mm_max_epu8(mx, _mm_srli_epi64(mx, 8));
        const float v = fabsf((float)(_mm_cvtsi128_si32(mx) & 0xff) * sg[g]);
        amax = v > amax ? v : amax;
    }
    const float inv = amax > 0 ? 127.f / amax : 0.f;
    const __m128 iv = _mm_set1_ps(inv);
    for (int g = 0; g < NG; g++) {
        const __m128 sv = _mm_set1_ps(sg[g]);
        const __m128i r0 = _mm_cvtps_epi32(_mm_mul_ps(_mm_mul_ps(nv0, sv), iv)), r1 = _mm_cvtps_epi32(_mm_mul_ps(_mm_mul_ps(nv1, sv), iv));
        const __m128i r2 = _mm_cvtps_epi32(_mm_mul_ps(_mm_mul_ps(nv2, sv), iv)), r3 = _mm_cvtps_epi32(_mm_mul_ps(_mm_mul_ps(nv3, sv), iv));
        /* saturating packs to int8 then max with -127: the scalar clamp to [-127, 127] */
        const __m128i lut = _mm_max_epi8(_mm_packs_epi16(_mm_packs_epi32(r0, r1), _mm_packs_epi32(r2, r3)), _mm_set1_epi8(-127));
        for (int i = g * G / 2; i < (g + 1) * G / 2; i += 8) {
            const __m128i b = _mm_loadl_epi64((const __m128i *)(pr + i));
            const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(b, lo4));
            const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(b, 4), lo4));
            _mm_storeu_si128((__m128i *)(qr + 2 * i), _mm_unpacklo_epi8(lo, hi)); /* low nibble first */
        }
    }
    return amax;
}
#else
static float q4_row(const uint8_t *pr, const float *sg, int K, int G, int8_t *qr) {
    const int NG = K / G;
    float amax = 0.f;
    for (int g = 0; g < NG; g++) {
        int qm = 0;
        for (int i = g * G / 2; i < (g + 1) * G / 2; i++) {
            const int lo = abs(nib4(pr[i] & 15u)), hi = abs(nib4(pr[i] >> 4));
            qm = lo > qm ? lo : qm;
            qm = hi > qm ? hi : qm;
        }
        const float v = fabsf((float)qm * sg[g]);
        amax = v > amax ? v : amax;
    }
    const float inv = amax > 0 ? 127.f / amax : 0.f;
    for (int g = 0; g < NG; g++) {
        int8_t lut[16];
        for (unsigned u = 0; u < 16; u++) {
            const long v = lrintf((float)nib4(u) * sg[g] * inv);
            lut[u] = (int8_t)(v > 127 ? 127 : v < -127 ? -127 : v);
        }
        for (int i = g * G / 2; i < (g + 1) * G / 2; i++) {
            qr[2 * i] = lut[pr[i] & 15u];
            qr[2 * i + 1] = lut[pr[i] >> 4];
        }
    }
    return amax;
}
#endif

/* ------------------------------------------------------------------ f16 GEMM (ARMv8.2 FP16 vector arithmetic) */
#ifdef TSTT_USE_FP16
/* Summation order (every tile shape): per output, 8 f16 lanes accumulate x*w for k ascending in steps of 8 (f16 FMA),
 * restarting every F16_KB values of k; after each block the lanes are added into 4 f32 lanes (low half, then high
 * half); at the end (l0 + l1) + (l2 + l3), then + bias. f16 accumulation over at most F16_KB / 8 = 16 products per
 * lane bounds the rounding error (relative RMS ~6e-4 on random data, measured), and the f32 lanes carry the rest. */
#define F16_KB 128
typedef float16x8_t vh;

static float dot_f16(const __fp16 *a, const __fp16 *b, int K) {
    float32x4_t s = vdupq_n_f32(0.f);
    for (int k0 = 0; k0 < K; k0 += F16_KB) {
        const int k1 = k0 + F16_KB < K ? k0 + F16_KB : K;
        vh c = vdupq_n_f16(0);
        for (int k = k0; k < k1; k += 8) c = vfmaq_f16(c, vld1q_f16(a + k), vld1q_f16(b + k));
        s = vaddq_f32(vaddq_f32(s, vcvt_f32_f16(vget_low_f16(c))), vcvt_high_f32_f16(c));
    }
    return vaddvq_f32(s);
}

TSTT_AI void tile_f16(const __fp16 *x, int K, const __fp16 *w, const float *bias, float *y, int ldy, const int MR,
                      const int NR) {
    float32x4_t s[24];
    UNROLL
    for (int i = 0; i < MR * NR; i++) s[i] = vdupq_n_f32(0.f);
    for (int k0 = 0; k0 < K; k0 += F16_KB) {
        const int k1 = k0 + F16_KB < K ? k0 + F16_KB : K;
        vh c[24];
        UNROLL
        for (int i = 0; i < MR * NR; i++) c[i] = vdupq_n_f16(0);
        for (int k = k0; k < k1; k += 8) {
            vh a[4];
            UNROLL
            for (int i = 0; i < MR; i++) a[i] = vld1q_f16(x + (size_t)i * K + k);
            UNROLL
            for (int j = 0; j < NR; j++) {
                const vh b = vld1q_f16(w + (size_t)j * K + k);
                UNROLL
                for (int i = 0; i < MR; i++) c[i * NR + j] = vfmaq_f16(c[i * NR + j], a[i], b);
            }
        }
        UNROLL
        for (int i = 0; i < MR * NR; i++) s[i] = vaddq_f32(vaddq_f32(s[i], vcvt_f32_f16(vget_low_f16(c[i]))), vcvt_high_f32_f16(c[i]));
    }
    UNROLL
    for (int i = 0; i < MR; i++)
        UNROLL
        for (int j = 0; j < NR; j += 4) { /* pairwise: ((l0 + l1) + (l2 + l3)) per output, 4 outputs at once */
            const float32x4_t *c = s + i * NR + j;
            float32x4_t r = vpaddq_f32(vpaddq_f32(c[0], c[1]), vpaddq_f32(c[2], c[3]));
            if (bias) r = vaddq_f32(r, vld1q_f32(bias + j));
            vst1q_f32(y + (size_t)i * ldy + j, r);
        }
}

#define F16_ROWS(MR, NR)                                                                                             \
    do {                                                                                                               \
        const __fp16 *x = X + (size_t)m * K;                                                                           \
        float *y = Y + (size_t)m * N;                                                                                  \
        int n = n0;                                                                                                    \
        for (; n + (NR) <= n1; n += (NR)) tile_f16(x, K, Wh + (size_t)n * K, bias ? bias + n : NULL, y + n, N, MR, NR);  \
        for (; n + 4 <= n1; n += 4) tile_f16(x, K, Wh + (size_t)n * K, bias ? bias + n : NULL, y + n, N, MR, 4);     \
        for (; n < n1; n++)                                                                                            \
            for (int i = 0; i < (MR); i++)                                                                             \
                y[(size_t)i * N + n] = dot_f16(x + (size_t)i * K, Wh + (size_t)n * K, K) + (bias ? bias[n] : 0.f);   \
    } while (0)

/* Y[:, n0:n1] = X W[n0:n1]^T + bias with f16 W and X: 4x4 row blocks, then 3x8 / 2x8 / 1x16 (as gemm_f32) */
static void gemm_f16(const mat_t *W, const float *bias, const uint16_t *Xh, int M, float *Y, int n0, int n1) {
    const int N = W->N, K = W->K;
    const __fp16 *X = (const __fp16 *)Xh, *Wh = (const __fp16 *)W->h;
    int m = 0;
    for (; m + 4 <= M; m += 4) F16_ROWS(4, 4);
    switch (M - m) {
    case 3: F16_ROWS(3, 8); break;
    case 2: F16_ROWS(2, 8); break;
    case 1: F16_ROWS(1, 16); break;
    default: break;
    }
}

static void to_f16(const float *x, int n, uint16_t *out) {
    const float32x4_t hi = vdupq_n_f32(65504.f), lo = vdupq_n_f32(-65504.f);
    for (int i = 0; i < n; i += 8) {
        const float32x4_t a = vmaxq_f32(vminq_f32(vld1q_f32(x + i), hi), lo), b = vmaxq_f32(vminq_f32(vld1q_f32(x + i + 4), hi), lo);
        vst1q_f16((__fp16 *)(out + i), vcvt_high_f16_f32(vcvt_f16_f32(a), b));
    }
}
#define GEMM_F16 gemm_f16
#define TO_F16 to_f16
#else
#define GEMM_F16 NULL
#define TO_F16 NULL
#endif

const tstt_kernels TSTT_KNAME = {TSTT_SIMD_NAME, gemm_f32, gemm_q8, quantize_rows, layernorm, silu,
                                 glu, softmax_add, dwconv, add, GEMM_F16, TO_F16, conv0, dw3x3s2, GEMM_Q8U, q4_row,
                                 quantize_rows_u8, lstm_cell};
