/* Model loading (mmap of the .tstt file), validation, and the Conformer forward pass (Conformer with 'striding' x4
 * subsampling, or FastConformer with 'dw_striding' x8 subsampling), then greedy CTC or greedy TDT decoding. */
#if !defined(_POSIX_C_SOURCE) && (defined(__unix__) || defined(__APPLE__))
#define _POSIX_C_SOURCE 200809L /* pread */
#endif
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "internal.h"
#include "tstt.h"

#if defined(__unix__) || defined(__APPLE__)
#define TSTT_HAVE_MMAP 1
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#define MAXL 32      /* max layers */
#define MAX_KSZ 255  /* max depthwise kernel size */
#define MAX_DUR 16   /* TDT: max number of duration outputs */
#define NMEL 80      /* front-end constants the engine implements (frontend.c) */
#define NFFT 512
#define HOP 160
#define WIN 400
#define HDR_SIZE 76  /* 'TSTT' + version + n_tensors + 16 hparams */
enum { SUB_STRIDING = 0, SUB_DW_STRIDING = 1 }; /* hparams[13] */

#ifdef TSTT_PROFILE /* coarse per-stage timers, printed at exit */
#include <time.h>
#define NPROF 10
static double prof[NPROF];
static const char *prof_name[NPROF] = {"frontend", "subsample", "ffn1", "ffn2", "attention", "conv", "ln-a", "ln-b", "ctc-head", "tdt"};
static double pnow(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static void prof_dump(void) { double s = 0; for (int i = 0; i < NPROF; i++) s += prof[i];
    for (int i = 0; i < NPROF; i++) fprintf(stderr, "[prof] %-10s %7.3f s %5.1f%%\n", prof_name[i], prof[i], 100 * prof[i] / s); }
#define PB(i) double _pt##i = pnow()
#define PE(i) prof[i] += pnow() - _pt##i
#else
#define PB(i)
#define PE(i)
#endif
enum { DT_F32 = 0, DT_I8 = 1, DT_Q4 = 2, DT_BYTES = 3, DT_F16 = 4 };

#pragma pack(push, 1)
typedef struct {
    char name[64];
    uint32_t dtype, ndim, shape[4], group, pad;
    uint64_t offset, nbytes, scale_offset, scale_nbytes;
} tdir_t;
#pragma pack(pop)
typedef char tdir_size_check[sizeof(tdir_t) == 128 ? 1 : -1];

typedef struct { const float *g, *b; } ln_t;
typedef struct { mat_t w; const float *b; } lin_t;
typedef struct {
    ln_t ffn_ln[2], att_ln, conv_ln, out_ln;
    lin_t ffn1[2], ffn2[2], q, k, v, o, pw1, pw2;
    mat_t pos;
    const float *u, *vb, *dw_w, *dw_b;
} layer_t;

struct tstt_model {
    /* hparams */
    int n_layers, d, H, dff, ksz, n_vocab;
    int sub_type, C; /* subsampling: SUB_STRIDING (C == d) or SUB_DW_STRIDING; C = subsampling conv channels */
    /* options and derived state */
    int flags;
    int no_wsum;     /* loading a head this run will not use: no row sums (they would page in its weights at load) */
    const tstt_kernels *k;
    int n_f32, n_f16, n_i8, n_q4, n_q4g16, n_q4g32, n_q4other; /* weight matrices by storage type */
    int n_file_wsum; /* int8 matrices whose row sums (mat_t.wsum) come from the file */
    int file_wsum;   /* the file has at least one "<matrix>.ws" tensor (only then is one looked up per matrix) */
    int quantized;   /* any GEMM weights run in int8 */
    int attn_q8;     /* int8 attention products */
    int ffn_fused;   /* FFN weights int8: linear1 -> SiLU -> quantize in row strips (tstt_gemm_silu_quant) */
    int err;         /* sticky error flag (load: validation; transcribe: allocation) */
    /* storage */
    const uint8_t *base;
    size_t size;
    int mapped;
    int fd;       /* the mapped file during tstt_load (int4 data is read with pread, never mapped in), else -1 */
    void **owned; /* heap blocks to free (unpacked int4 weights etc.) */
    int n_owned;
    const tdir_t *dir;
    int n_tensors;
    /* weights */
    const float *window, *fb, *c0_w, *c0_b;
    lin_t c2, sub_out, dec;
    const float *dw_w[2], *dw_b[2]; /* dw_striding: depthwise 3x3 stride-2 stages, [kh*3+kw][c] */
    lin_t pw[2];                    /* dw_striding: pointwise 1x1 C->C after each depthwise stage */
    layer_t L[MAXL];
    const char **vocab;
    /* TDT head (format version 2): prediction LSTM with hidden size tH, joint with hidden size tJ. tdt = decode with it */
    int tdt, tH, tJ, max_sym, n_dur, dur[MAX_DUR];
    mat_t t_gx, t_whh;        /* [V+1][4H] input-gate table (embedding @ W_ih^T + biases), [4H][H] recurrent weights */
    lin_t t_pred, t_enc, t_out; /* joint: [J][H], [J][d], [V+1+n_dur][J] */
    /* execution: main context (pool when threads > 1) and one pool-less context per thread for attention tasks */
    tstt_ctx ctx;
    tstt_ctx *tctx;
    int nthreads;
    /* Position-row cache (int8 attention). linear_pos(pe) row r of a T-frame utterance depends only on the offset
     * T-1-r, and every later step (per-head split, per-row quantization, row sums) is per row: so the quantized rows
     * for offsets pc_T-1 .. -(pc_T-1) serve every utterance with T <= pc_T, bit for bit. [layer][head][2 pc_T - 1]
     * rows of kw bytes, scales, row sums (gemm_q8u tables). Built by the first utterance longer than pc_T (up to
     * POS_CACHE_BYTES); longer utterances compute their rows as before. */
    int pc_T;
    size_t pc_bytes; /* heap held by the position cache */
    int8_t *pc_q;
    float *pc_s;
    int32_t *pc_sum;
    uint8_t *arena; /* per-utterance work memory, kept between calls (grown to the largest utterance so far) */
    size_t arena_cap;
    char dump_dir[512];
    char info[384];
};

static void fail(tstt_model *m, const char *fmt, ...) {
    if (!m->err) { /* first error only: later ones are usually consequences */
        va_list ap;
        va_start(ap, fmt);
        fputs("tstt: ", stderr);
        vfprintf(stderr, fmt, ap);
        fputc('\n', stderr);
        va_end(ap);
    }
    m->err = 1;
}

static void *own(tstt_model *m, size_t n) {
    void *p = malloc(n ? n : 1);
    void **o = p ? (void **)realloc(m->owned, sizeof(void *) * (m->n_owned + 1)) : NULL;
    if (!o) { free(p); fail(m, "out of memory"); return NULL; }
    m->owned = o;
    m->owned[m->n_owned++] = p;
    return p;
}

/* ------------------------------------------------------------------ validation */
static uint64_t n_elems(const tdir_t *t) { /* valid after check_entry */
    uint64_t e = 1;
    for (uint32_t i = 0; i < t->ndim; i++) e *= t->shape[i];
    return e;
}

static int in_file(const tstt_model *m, uint64_t off, uint64_t n) { return off <= m->size && n <= m->size - off; }

/* Structural checks of one directory entry, independent of what the tensor is used for. */
static void check_entry(tstt_model *m, const tdir_t *t) {
    char nm[65];
    memcpy(nm, t->name, 64);
    nm[64] = 0;
    if (!memchr(t->name, 0, 64)) { fail(m, "tensor name not NUL-terminated"); return; }
    if (t->dtype > DT_F16 || t->ndim < 1 || t->ndim > 4) { fail(m, "%s: bad dtype/ndim %u/%u", nm, t->dtype, t->ndim); return; }
    uint64_t e = 1;
    for (uint32_t i = 0; i < t->ndim; i++) {
        if (t->shape[i] < 1 || t->shape[i] > (1u << 24)) { fail(m, "%s: bad shape", nm); return; }
        e *= t->shape[i];
        if (e > (1ull << 32)) { fail(m, "%s: too many elements", nm); return; }
    }
    uint64_t want;
    switch (t->dtype) {
    case DT_F32: want = 4 * e; break;
    case DT_F16: want = 2 * e; break;
    case DT_I8: want = e; break;
    case DT_Q4: want = e / 2; if (e % 2) { fail(m, "%s: odd int4 element count", nm); return; } break;
    default: want = e; break;
    }
    if (t->nbytes != want) { fail(m, "%s: nbytes %llu != %llu implied by dtype and shape", nm, (unsigned long long)t->nbytes, (unsigned long long)want); return; }
    if (t->offset % 64) { fail(m, "%s: data offset not 64-byte aligned", nm); return; }
    if (!in_file(m, t->offset, t->nbytes)) { fail(m, "%s: data outside the file", nm); return; }
    if (t->dtype == DT_I8 || t->dtype == DT_Q4) {
        const uint32_t N = t->shape[0], K = t->shape[1], G = t->group;
        if (t->ndim != 2 || G < 16 || G % 16 || K % G) { fail(m, "%s: bad quantized shape/group (K=%u G=%u)", nm, K, G); return; }
        const uint64_t ws = (uint64_t)N * (K / G) * (t->dtype == DT_I8 ? 4 : 2);
        if (t->scale_nbytes != ws || t->scale_offset % 64 || !in_file(m, t->scale_offset, t->scale_nbytes)) {
            fail(m, "%s: bad scale block", nm);
            return;
        }
    }
}

static const tdir_t *find(tstt_model *m, const char *name) {
    for (int i = 0; i < m->n_tensors; i++)
        if (strncmp(m->dir[i].name, name, 64) == 0) return &m->dir[i];
    return NULL;
}

/* f32 tensor with exactly `count` values */
static const float *F32(tstt_model *m, const char *name, uint64_t count, int optional) {
    const tdir_t *t = find(m, name);
    if (!t) {
        if (!optional) fail(m, "missing tensor %s", name);
        return NULL;
    }
    if (t->dtype != DT_F32 || n_elems(t) != count) { fail(m, "%s: expected %llu f32 values", name, (unsigned long long)count); return NULL; }
    return (const float *)(m->base + t->offset);
}

static float f16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 0x1f, f = h & 0x3ff, u;
    if (e == 0) {
        if (f == 0) u = s;
        else { /* subnormal */
            e = 127 - 15 + 1;
            while (!(f & 0x400)) { f <<= 1; e--; }
            u = s | (e << 23) | ((f & 0x3ff) << 13);
        }
    } else if (e == 31) u = s | 0x7f800000 | (f << 13);
    else u = s | ((e + 127 - 15) << 23) | (f << 13);
    float r;
    memcpy(&r, &u, 4);
    return r;
}

static int nib(unsigned v) { return v < 8 ? (int)v : (int)v - 16; } /* signed 4-bit value of a nibble */

/* int4 (two per byte, low nibble first; f16 scale per group of G) -> per-channel int8 in one pass per row:
 * w = q * s_group -> q8 = round(w / s_row), s_row = max|w| / 127. The int4 file then runs on the per-channel kernel
 * (about 2x faster than the grouped one). Per group, max|q * s| = max|q| * |s| exactly (rounding is monotone), and the
 * 16 possible values of round(q * s * inv) are tabulated, so every weight costs a table lookup; the result is the
 * same as evaluating (q * s) * inv per weight. */
static void q4_to_per_channel(tstt_model *m, mat_t *w, const uint8_t *p, const uint8_t *hs, int8_t *q8, float *sg) {
    const int K = w->K, G = w->G, NG = K / G; /* G % 16 == 0: a group is a multiple of 8 bytes */
    float *rs = (float *)own(m, sizeof(float) * w->N);
    if (!rs) return;
    for (int n = 0; n < w->N; n++) { /* per row: kernel table (scalar, NEON, AVX2 versions; bit-identical) */
        const uint8_t *hr = hs + (size_t)n * NG * 2;
        for (int g = 0; g < NG; g++) sg[g] = f16_to_f32((uint16_t)(hr[2 * g] | (hr[2 * g + 1] << 8)));
        rs[n] = m->k->q4_row(p + (size_t)n * K / 2, sg, K, G, q8 + (size_t)n * K) / 127.f;
    }
    w->q = q8;
    w->s = rs;
    w->G = K;
}

/* The int4 payload and scales of tensor t: from the file with pread when it is open (so the packed bytes never become
 * part of the process's resident memory: only the int8 result is kept), else from the image. *tmp is freed by the
 * caller. NULL on a read error. */
static const uint8_t *q4_source(tstt_model *m, const tdir_t *t, uint8_t **tmp, const uint8_t **scales) {
    *tmp = NULL;
    *scales = m->base + t->scale_offset;
#ifdef TSTT_HAVE_MMAP
    if (m->fd >= 0) {
        uint8_t *b = (uint8_t *)malloc((size_t)(t->nbytes + t->scale_nbytes));
        if (!b || pread(m->fd, b, (size_t)t->nbytes, (off_t)t->offset) != (ssize_t)t->nbytes ||
            pread(m->fd, b + t->nbytes, (size_t)t->scale_nbytes, (off_t)t->scale_offset) != (ssize_t)t->scale_nbytes) {
            free(b);
            return NULL;
        }
        *tmp = b;
        *scales = b + t->nbytes;
        return b;
    }
#endif
    return m->base + t->offset;
}

/* Matrix [N][K]: f32, int8 per-channel / grouped, or int4 (unpacked to int8 at load). */
static mat_t MAT(tstt_model *m, const char *name, int N, int K) {
    mat_t w;
    memset(&w, 0, sizeof w);
    const tdir_t *t = find(m, name);
    if (!t) { fail(m, "missing matrix %s", name); return w; }
    if (t->ndim != 2 || (int)t->shape[0] != N || (int)t->shape[1] != K) {
        fail(m, "%s: shape %ux%u, expected %dx%d", name, t->shape[0], t->ndim > 1 ? t->shape[1] : 1, N, K);
        return w;
    }
    w.N = N;
    w.K = K;
    if (t->dtype == DT_F32) {
        if (K % 4) { fail(m, "%s: K=%d not a multiple of 4", name, K); return w; }
        w.f = (const float *)(m->base + t->offset);
        m->n_f32++;
        return w;
    }
    if (t->dtype == DT_F16) { /* f16 GEMM where the kernel table has one (and not --dequant), else widened to f32 */
        if (K % 8) { fail(m, "%s: K=%d not a multiple of 8", name, K); return w; }
        const uint16_t *h = (const uint16_t *)(m->base + t->offset);
        m->n_f16++;
        if (m->k->gemm_f16 && !(m->flags & TSTT_FLAG_DEQUANT)) { w.h = h; return w; }
        float *f = (float *)own(m, sizeof(float) * (size_t)N * K);
        if (!f) return w;
        for (size_t i = 0; i < (size_t)N * K; i++) f[i] = f16_to_f32(h[i]);
        w.f = f;
        return w;
    }
    if (t->dtype != DT_I8 && t->dtype != DT_Q4) { fail(m, "%s: unsupported dtype %u", name, t->dtype); return w; }
    w.G = (int)t->group;
    if (K % 16) { fail(m, "%s: K=%d not a multiple of 16", name, K); return w; }
    const size_t ns = (size_t)N * (K / w.G);
    int8_t *q8 = NULL; /* heap copy of the int8 weights, if any */
    float *s32 = NULL;
    if (t->dtype == DT_I8) {
        w.q = (const int8_t *)(m->base + t->offset);
        w.s = (const float *)(m->base + t->scale_offset);
        m->n_i8++;
    } else { /* int4: to per-channel int8 (default), or unpacked to grouped int8 with f32 scales */
        const int grouped = (m->flags & TSTT_FLAG_Q4_GROUPED) || w.G == K;
        uint8_t *tmp;
        const uint8_t *hs, *p = q4_source(m, t, &tmp, &hs);
        q8 = p ? (int8_t *)own(m, (size_t)N * K) : NULL;
        s32 = q8 ? (float *)(grouped ? own(m, sizeof(float) * ns) : malloc(sizeof(float) * (K / w.G))) : NULL;
        if (!p) fail(m, "%s: cannot read int4 data", name);
        if (!s32) { free(tmp); return w; }
        if (grouped) {
            for (size_t i = 0; i < (size_t)N * K / 2; i++) {
                q8[2 * i] = (int8_t)nib(p[i] & 15u);
                q8[2 * i + 1] = (int8_t)nib(p[i] >> 4);
            }
            for (size_t i = 0; i < ns; i++) s32[i] = f16_to_f32((uint16_t)(hs[2 * i] | (hs[2 * i + 1] << 8)));
            w.q = q8;
            w.s = s32;
        } else {
            q4_to_per_channel(m, &w, p, hs, q8, s32);
            free(s32);
        }
        free(tmp);
        m->n_q4++;
        if ((int)t->group == 16) m->n_q4g16++; else if ((int)t->group == 32) m->n_q4g32++; else m->n_q4other++;
    }
    if (m->flags & TSTT_FLAG_DEQUANT) {
        float *f = (float *)own(m, sizeof(float) * (size_t)N * K);
        if (!f) return w;
        const int NG = K / w.G;
        for (int n = 0; n < N; n++)
            for (int k = 0; k < K; k++) f[(size_t)n * K + k] = w.q[(size_t)n * K + k] * w.s[(size_t)n * NG + k / w.G];
        w.f = f;
        w.q = NULL;
        w.s = NULL;
        return w;
    }
    if (w.q && w.G == K && m->k->gemm_q8u && !m->no_wsum) { /* AVX-VNNI: per-row weight sums for the unsigned-activation GEMM */
        /* stored in the file (tools/add_rowsums.py: optional raw-bytes tensor "<name>.ws", N little-endian int32, int8
         * per-channel matrices only): used in place, so loading does not read (page in) every weight */
        char wn[80];
        snprintf(wn, sizeof wn, "%s.ws", name);
        const tdir_t *st = t->dtype == DT_I8 && m->file_wsum ? find(m, wn) : NULL;
        if (st && st->dtype == DT_BYTES && st->nbytes == 4ull * (uint64_t)N && !(m->flags & TSTT_FLAG_NO_FILE_ROWSUMS)) {
            const int32_t *fs = (const int32_t *)(m->base + st->offset); /* offset 64-byte aligned (check_entry) */
            /* untrusted: a sum of K int8 values lies in [-128 K, 127 K]; outside it the kernels' 128 * wsum could
             * overflow. Reads only the 4N bytes of sums, not the weights. (Values inside the range but not equal to
             * the true sums decode wrongly, like wrong weights would, but safely.) */
            for (int n = 0; n < N; n++)
                if (fs[n] < -128 * (int64_t)K || fs[n] > 127 * (int64_t)K) { fail(m, "%s: row sum %d out of range", wn, (int)fs[n]); return w; }
            w.wsum = fs;
            m->n_file_wsum++;
            m->quantized = 1;
            return w;
        }
        int32_t *ws = (int32_t *)own(m, sizeof(int32_t) * (size_t)N);
        if (!ws) return w;
        tstt_row_sums(w.q, N, K, ws);
        w.wsum = ws;
    }
    m->quantized = 1;
    return w;
}

static lin_t LIN(tstt_model *m, const char *prefix, int N, int K) {
    char a[128], b[128]; /* prefix (< 96 chars) + ".w" */
    snprintf(a, sizeof a, "%s.w", prefix);
    snprintf(b, sizeof b, "%s.b", prefix);
    lin_t l;
    l.w = MAT(m, a, N, K);
    l.b = F32(m, b, (uint64_t)N, 0);
    return l;
}
static ln_t LN(tstt_model *m, const char *prefix, int d, int required) {
    char a[128], b[128]; /* prefix (< 96 chars) + ".w" */
    snprintf(a, sizeof a, "%s.g", prefix);
    snprintf(b, sizeof b, "%s.b", prefix);
    ln_t l = {F32(m, a, (uint64_t)d, !required), F32(m, b, (uint64_t)d, !required)}; /* absent when folded */
    if (!l.g != !l.b) fail(m, "%s: gamma and beta must both be present or both absent", prefix);
    return l;
}

/* TDT head: shapes from the hyper-parameters; tdt.cfg = bytes [max_symbols, n_durations, durations...] */
static void load_tdt(tstt_model *m) {
    const int H = m->tH, J = m->tJ, V1 = m->n_vocab + 1;
    const tdir_t *c = find(m, "tdt.cfg");
    if (!c || c->dtype != DT_BYTES || c->ndim != 1 || c->nbytes < 3) { fail(m, "missing or bad tdt.cfg"); return; }
    const uint8_t *cb = m->base + c->offset;
    m->max_sym = cb[0];
    m->n_dur = cb[1];
    if (m->max_sym < 1 || m->n_dur < 1 || m->n_dur > MAX_DUR || c->nbytes != (uint64_t)m->n_dur + 2) {
        fail(m, "tdt.cfg: bad max_symbols / durations");
        return;
    }
    for (int i = 0; i < m->n_dur; i++) m->dur[i] = cb[2 + i]; /* 0..255 frames */
    m->t_gx = MAT(m, "tdt.gx", V1, 4 * H);
    m->t_whh = MAT(m, "tdt.whh.w", 4 * H, H);
    m->t_pred = LIN(m, "tdt.pred", J, H);
    m->t_enc = LIN(m, "tdt.enc", J, m->d);
    m->t_out = LIN(m, "tdt.out", V1 + m->n_dur, J);
}

static tstt_model *init(tstt_model *m, int flags) {
    const uint8_t *b = m->base;
    m->flags = flags;
    m->k = tstt_pick_kernels(flags);
    m->ctx.k = m->k;
    m->nthreads = 1;
    if (m->size < HDR_SIZE || memcmp(b, "TSTT", 4) != 0) { fprintf(stderr, "tstt: bad magic or truncated header\n"); tstt_free(m); return NULL; }
    uint32_t hdr[18];
    memcpy(hdr, b + 4, sizeof hdr);
    if (hdr[0] != 1 && hdr[0] != 2) { fprintf(stderr, "tstt: unsupported version %u\n", hdr[0]); tstt_free(m); return NULL; }
    if (hdr[1] < 1 || hdr[1] > (m->size - HDR_SIZE) / sizeof(tdir_t)) { fprintf(stderr, "tstt: bad tensor count %u\n", hdr[1]); tstt_free(m); return NULL; }
    m->n_tensors = (int)hdr[1];
    const uint32_t *hp = hdr + 2;
    m->n_layers = (int)hp[0]; m->d = (int)hp[1]; m->H = (int)hp[2]; m->dff = (int)hp[3]; m->ksz = (int)hp[4];
    m->n_vocab = (int)hp[9];
    m->sub_type = (int)hp[13]; m->C = (int)hp[11];
    m->tH = (int)hp[14]; m->tJ = (int)hp[15];
    /* version 1: CTC head only (hp[14] = hp[15] = 0); version 2: also a TDT head with hidden sizes hp[14], hp[15] */
    const int tdt_ok = hdr[0] == 1 ? hp[14] == 0 && hp[15] == 0
                     : hp[14] >= 16 && hp[14] <= 4096 && hp[14] % 16 == 0 && hp[15] >= 16 && hp[15] <= 4096 && hp[15] % 16 == 0;
    const int sub_ok = hp[13] == SUB_STRIDING ? hp[11] == hp[1]
                     : hp[13] == SUB_DW_STRIDING && hp[11] >= 16 && hp[11] <= 4096 && hp[11] % 16 == 0;
    if (!sub_ok || !tdt_ok || hp[0] < 1 || hp[0] > MAXL || hp[1] < 4 || hp[1] > 4096 || hp[1] % 4 || hp[2] < 1 || hp[2] > hp[1] ||
        hp[1] % hp[2] || (hp[1] / hp[2]) % 4 || hp[3] < 4 || hp[3] > 65536 || hp[3] % 4 || hp[4] < 1 ||
        hp[4] > MAX_KSZ || hp[4] % 2 == 0 || hp[9] < 1 || hp[9] > 65535 || hp[5] != NMEL || hp[6] != NFFT ||
        hp[7] != HOP || hp[8] != WIN) {
        fprintf(stderr, "tstt: unsupported hparams\n");
        tstt_free(m);
        return NULL;
    }
    m->dir = (const tdir_t *)(b + HDR_SIZE);
    for (int i = 0; i < m->n_tensors && !m->err; i++) {
        check_entry(m, &m->dir[i]);
        if (m->err) break;
        const size_t nl = strlen(m->dir[i].name); /* NUL-terminated within 64 bytes (check_entry) */
        if (m->k->gemm_q8u && !(flags & TSTT_FLAG_NO_FILE_ROWSUMS) && nl > 3 && !memcmp(m->dir[i].name + nl - 3, ".ws", 3))
            m->file_wsum = 1;
    }
    if (m->err) { tstt_free(m); return NULL; }

    const int d = m->d, dff = m->dff, V = m->n_vocab + 1, C = m->C;
    m->window = F32(m, "fe.window", WIN, 0);
    m->fb = F32(m, "fe.fb", (uint64_t)NMEL * (NFFT / 2 + 1), 0);
    m->c0_w = F32(m, "sub.conv0.w", 9ull * C, 0);
    m->c0_b = F32(m, "sub.conv0.b", (uint64_t)C, 0);
    if (m->sub_type == SUB_STRIDING) {
        m->c2 = LIN(m, "sub.conv2", d, 9 * d);
        m->sub_out = LIN(m, "sub.out", d, NMEL / 4 * d);
    } else {
        for (int i = 0; i < 2; i++) {
            char a[32], b[32], c[32];
            snprintf(a, sizeof a, "sub.dw%d.w", i + 2); snprintf(b, sizeof b, "sub.dw%d.b", i + 2);
            snprintf(c, sizeof c, "sub.pw%d", i + 2);
            m->dw_w[i] = F32(m, a, 9ull * C, 0);
            m->dw_b[i] = F32(m, b, (uint64_t)C, 0);
            m->pw[i] = LIN(m, c, C, C);
        }
        m->sub_out = LIN(m, "sub.out", d, NMEL / 8 * C);
    }
    m->no_wsum = m->tH && !(flags & TSTT_FLAG_CTC); /* TDT decoding: the CTC head is not used */
    m->dec = LIN(m, "dec", V, d);
    m->no_wsum = 0;
    for (int i = 0; i < m->n_layers && !m->err; i++) {
        layer_t *l = &m->L[i];
        char p[96];
#define P(s) (snprintf(p, sizeof p, "l%d.%s", i, s), p)
        l->ffn_ln[0] = LN(m, P("ffn1.ln"), d, 0); l->ffn1[0] = LIN(m, P("ffn1.l1"), dff, d); l->ffn2[0] = LIN(m, P("ffn1.l2"), d, dff);
        l->ffn_ln[1] = LN(m, P("ffn2.ln"), d, 0); l->ffn1[1] = LIN(m, P("ffn2.l1"), dff, d); l->ffn2[1] = LIN(m, P("ffn2.l2"), d, dff);
        l->att_ln = LN(m, P("att.ln"), d, 0);
        l->q = LIN(m, P("att.q"), d, d); l->k = LIN(m, P("att.k"), d, d);
        l->v = LIN(m, P("att.v"), d, d); l->o = LIN(m, P("att.o"), d, d);
        l->pos = MAT(m, P("att.pos.w"), d, d);
        l->u = F32(m, P("att.u"), (uint64_t)d, 0); l->vb = F32(m, P("att.v_bias"), (uint64_t)d, 0);
        l->conv_ln = LN(m, P("conv.ln"), d, 0);
        l->pw1 = LIN(m, P("conv.pw1"), 2 * d, d); l->pw2 = LIN(m, P("conv.pw2"), d, d);
        l->dw_w = F32(m, P("conv.dw.w"), (uint64_t)m->ksz * d, 0); l->dw_b = F32(m, P("conv.dw.b"), (uint64_t)d, 0);
        l->out_ln = LN(m, P("out.ln"), d, 1);
#undef P
    }
    m->no_wsum = (flags & TSTT_FLAG_CTC) != 0; /* CTC decoding: the TDT head is not used */
    if (m->tH) load_tdt(m);
    m->no_wsum = 0;
    const tdir_t *vt = find(m, "vocab");
    if (!vt || vt->dtype != DT_BYTES || vt->ndim != 1) fail(m, "missing vocab");
    if (m->err) { tstt_free(m); return NULL; }
    m->tdt = m->tH && !(flags & TSTT_FLAG_CTC);
    m->vocab = (const char **)own(m, sizeof(char *) * m->n_vocab);
    if (!m->vocab) { tstt_free(m); return NULL; }
    const char *s = (const char *)(m->base + vt->offset), *end = s + vt->nbytes;
    for (int i = 0; i < m->n_vocab; i++) { /* bounded walk over NUL-separated pieces */
        const char *z = (const char *)memchr(s, 0, (size_t)(end - s));
        if (!z) { fprintf(stderr, "tstt: vocab has fewer than %d pieces\n", m->n_vocab); tstt_free(m); return NULL; }
        m->vocab[i] = s;
        s = z + 1;
    }
    m->attn_q8 = m->quantized && !(flags & TSTT_FLAG_F32_ATTENTION);
    m->ffn_fused = 1;
    for (int i = 0; i < m->n_layers; i++)
        for (int j = 0; j < 2; j++) m->ffn_fused &= tstt_gemm_q8(&m->L[i].ffn1[j].w) && tstt_gemm_q8(&m->L[i].ffn2[j].w);
    tstt_frontend_init();

    char wdesc[160];
    if (m->n_q4)
        snprintf(wdesc, sizeof wdesc, "int4 (%d matrices: %d g16, %d g32, %d other%s)%s", m->n_q4, m->n_q4g16, m->n_q4g32,
                 m->n_q4other, (flags & TSTT_FLAG_Q4_GROUPED) ? ", grouped kernel" : " -> per-channel int8 at load",
                 m->n_i8 ? " + int8" : "");
    else if (m->n_f16)
        snprintf(wdesc, sizeof wdesc, "f16 (%d matrices%s)%s", m->n_f16,
                 m->k->gemm_f16 && !(flags & TSTT_FLAG_DEQUANT) ? ", f16 GEMM" : " -> f32 at load", m->n_i8 ? " + int8" : "");
    else snprintf(wdesc, sizeof wdesc, "%s", m->n_i8 ? "int8 per-channel" : "f32");
    if (m->n_file_wsum) snprintf(wdesc + strlen(wdesc), sizeof wdesc - strlen(wdesc), " (row sums from file: %d)", m->n_file_wsum);
    char head[64];
    if (m->tdt) snprintf(head, sizeof head, "tdt(pred=%d,joint=%d,durations=%d)", m->tH, m->tJ, m->n_dur);
    else snprintf(head, sizeof head, "ctc%s", m->tH ? " (file also has tdt)" : "");
    snprintf(m->info, sizeof m->info, "%s L=%d d=%d H=%d ff=%d k=%d vocab=%d head=%s weights=%s%s attention=%s kernels=%s%s",
             m->sub_type == SUB_STRIDING ? "conformer" : "fastconformer", m->n_layers, m->d, m->H, m->dff, m->ksz, m->n_vocab, head, wdesc, (flags & TSTT_FLAG_DEQUANT) ? " (dequantized to f32)" : "",
             m->attn_q8 ? "int8" : "f32", m->k->name, tstt_gemm_backend());
    return m;
}

tstt_model *tstt_load_from_memory_ex(const void *buf, size_t size, int flags) {
    if (!buf || ((uintptr_t)buf & 63)) { fprintf(stderr, "tstt: model buffer must be non-NULL and 64-byte aligned\n"); return NULL; }
    tstt_model *m = (tstt_model *)calloc(1, sizeof *m);
    if (!m) return NULL;
    m->base = (const uint8_t *)buf;
    m->size = size;
    m->fd = -1;
    return init(m, flags);
}
tstt_model *tstt_load_from_memory(const void *buf, size_t size) { return tstt_load_from_memory_ex(buf, size, 0); }

tstt_model *tstt_load_ex(const char *path, int flags) {
    tstt_model *m = (tstt_model *)calloc(1, sizeof *m);
    if (!m) return NULL;
#ifdef TSTT_HAVE_MMAP
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror(path); free(m); return NULL; }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < HDR_SIZE || (uint64_t)st.st_size > (uint64_t)SIZE_MAX) {
        fprintf(stderr, "tstt: %s: not a model file\n", path);
        close(fd);
        free(m);
        return NULL;
    }
    void *p = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (p == MAP_FAILED) { perror("mmap"); close(fd); free(m); return NULL; }
    m->base = (const uint8_t *)p;
    m->size = (size_t)st.st_size;
    m->mapped = 1;
    m->fd = fd;
    m = init(m, flags);
    close(fd);
    if (m) m->fd = -1;
    return m;
#else
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); free(m); return NULL; }
    long n = -1;
    if (fseek(f, 0, SEEK_END) == 0) n = ftell(f);
    void *p = NULL;
    if (n < HDR_SIZE || fseek(f, 0, SEEK_SET) != 0 || !(p = own(m, (size_t)n + 63))) { fclose(f); tstt_free(m); return NULL; }
    void *a = (void *)(((uintptr_t)p + 63) & ~(uintptr_t)63); /* 64-byte aligned without posix_memalign */
    if (fread(a, 1, (size_t)n, f) != (size_t)n) { fclose(f); tstt_free(m); return NULL; }
    fclose(f);
    m->base = (const uint8_t *)a;
    m->size = (size_t)n;
    m->fd = -1;
#endif
    return init(m, flags);
}
tstt_model *tstt_load(const char *path) { return tstt_load_ex(path, 0); }

void tstt_free(tstt_model *m) {
    if (!m) return;
#ifdef TSTT_HAVE_MMAP
    if (m->mapped) munmap((void *)m->base, m->size);
#endif
    for (int i = 0; i < m->n_owned; i++) free(m->owned[i]);
    free(m->owned);
    tstt_set_threads(m, 1);
    tstt_qbuf_free(&m->ctx.qb);
    tstt_qbuf_free(&m->ctx.qa);
    free(m->arena);
    free(m->pc_q);
    free(m->pc_s);
    free(m->pc_sum);
    free(m);
}

int tstt_set_threads(tstt_model *m, int n) {
    if (!m) return -1;
    if (n < 1) n = 1;
    if (n > 64) n = 64;
    if (n == m->nthreads && (n == 1 || m->ctx.pool)) return n;
    tstt_pool_free(m->ctx.pool);
    m->ctx.pool = NULL;
    for (int i = 0; m->tctx && i < m->nthreads; i++) tstt_qbuf_free(&m->tctx[i].qb);
    free(m->tctx);
    m->tctx = NULL;
    m->nthreads = 1;
    if (n == 1) return 1;
    tstt_pool *p = tstt_pool_new(n);
    if (!p) return 1; /* threads compiled out or unavailable: stay on one thread */
    n = tstt_pool_size(p);
    tstt_ctx *t = (tstt_ctx *)calloc((size_t)n, sizeof *t);
    if (!t) { tstt_pool_free(p); return 1; }
    for (int i = 0; i < n; i++) t[i].k = m->k;
    m->ctx.pool = p;
    m->tctx = t;
    m->nthreads = n;
    return n;
}
int tstt_get_threads(const tstt_model *m) { return m ? m->nthreads : 0; }
void tstt_session_bytes(const tstt_model *m, size_t *arena, size_t *pos_cache, int *pos_cache_frames) {
    if (arena) *arena = m ? m->arena_cap : 0;
    if (pos_cache) *pos_cache = m ? m->pc_bytes : 0;
    if (pos_cache_frames) *pos_cache_frames = m ? m->pc_T : 0;
}

void tstt_set_dump_dir(tstt_model *m, const char *dir) {
    snprintf(m->dump_dir, sizeof m->dump_dir, "%s", dir ? dir : "");
}
const char *tstt_info(const tstt_model *m) { return m->info; }

static void dump(tstt_model *m, const char *name, const float *x, size_t n) {
    if (!m->dump_dir[0]) return;
    char p[600];
    snprintf(p, sizeof p, "%s/%s.f32", m->dump_dir, name);
    FILE *f = fopen(p, "wb");
    if (f) { fwrite(x, sizeof(float), n, f); fclose(f); }
}

/* ------------------------------------------------------------------ forward pieces */
static void gemm(tstt_model *m, const mat_t *w, const float *bias, const float *x, int M, float *y) {
    if (tstt_gemm(&m->ctx, w, bias, x, M, y)) m->err = 1;
}
static void linear(tstt_model *m, const lin_t *l, const float *x, int M, float *y) { gemm(m, &l->w, l->b, x, M, y); }
/* y = x W^T + b, then acc += y (residual) inside the GEMM's column tasks; xq: x already quantized (or NULL) */
static void linear_add(tstt_model *m, const lin_t *l, const float *x, const qbuf_t *xq, int M, float *y, float *acc) {
    if (tstt_gemm_ex(&m->ctx, &l->w, l->b, x, xq, M, y, acc)) m->err = 1;
}

/* Elementwise work split over rows (or element ranges) with the model's pool. Every element is computed by the same
 * code whatever the split, so results do not depend on the thread count. */
typedef struct { const tstt_model *m; const float *x, *y, *g, *b; float *o; int D; } ew_t;
static void ln_rows(void *a, int i0, int i1) {
    const ew_t *e = (const ew_t *)a;
    e->m->k->layernorm(e->x + (size_t)i0 * e->D, i1 - i0, e->D, e->g, e->b, e->o + (size_t)i0 * e->D);
}
static void silu_range(void *a, int i0, int i1) { const ew_t *e = (const ew_t *)a; e->m->k->silu(e->o + i0, i1 - i0); }
static void glu_rows(void *a, int i0, int i1) {
    const ew_t *e = (const ew_t *)a;
    e->m->k->glu(e->x + (size_t)i0 * 2 * e->D, i1 - i0, e->D, e->o + (size_t)i0 * e->D);
}
static void silu_par(tstt_model *m, float *x, int n) { ew_t e = {m, 0, 0, 0, 0, x, 0}; tstt_parallel_for(m->ctx.pool, n, 8, 1 << 14, silu_range, &e); }

/* conv0 (1->C, 3x3, stride 2, pad 1) + ReLU for one output time row t of the [t][f][c] activation (kernel table) */
static void conv0_row(const tstt_model *m, const float *mel, int T, int t, float *o) {
    m->k->conv0(mel, T, NMEL, t, m->C, m->c0_w, m->c0_b, o);
}

/* Conv2d(1->C,3x3,s2,p1)+ReLU, Conv2d(C->C,3x3,s2,p1)+ReLU, Linear(C*F2 -> d). mel [T][80] -> x [T2][d].
 * Processed in chunks of CH output frames so only O(CH) rows of the large intermediate maps are ever live.
 * Scratch: a1 (conv0 rows of a chunk), col (im2col for conv2), a2 (conv2 out, [t][f][c]); sizes from sub_scratch. */
#define SUB_CH 8
static void sub_scratch(const tstt_model *m, size_t sz[3]) {
    const int C = m->C, F1 = (NMEL - 1) / 2 + 1, F2 = (F1 - 1) / 2 + 1, F3 = (F2 - 1) / 2 + 1;
    if (m->sub_type == SUB_STRIDING) {
        sz[0] = sizeof(float) * (size_t)(2 * SUB_CH + 1) * F1 * C;
        sz[1] = sizeof(float) * (size_t)SUB_CH * F2 * 9 * C;
        sz[2] = sizeof(float) * (size_t)SUB_CH * F2 * C;
    } else { /* a1: conv0 rows; col: stage-2 depthwise / pointwise rows (2 buffers); a2: stage-3 rows (2 buffers) */
        sz[0] = sizeof(float) * (size_t)(4 * SUB_CH + 3) * F1 * C;
        sz[1] = sizeof(float) * (size_t)2 * (2 * SUB_CH + 1) * F2 * C;
        sz[2] = sizeof(float) * (size_t)2 * SUB_CH * F3 * C;
    }
}
typedef struct { const tstt_model *m; const float *mel; int T, T1, r0; float *a1; int zero_outside; } c0job_t;
static void conv0_rows(void *a, int i0, int i1) {
    const c0job_t *c = (const c0job_t *)a;
    const int F1 = (NMEL - 1) / 2 + 1;
    for (int r = i0; r < i1; r++)
        if (c->r0 + r >= 0 && c->r0 + r < c->T1) conv0_row(c->m, c->mel, c->T, c->r0 + r, c->a1 + (size_t)r * F1 * c->m->C);
        else if (c->zero_outside) memset(c->a1 + (size_t)r * F1 * c->m->C, 0, sizeof(float) * (size_t)F1 * c->m->C);
}
static int sub_frames(const tstt_model *m, int Tm) {
    const int T1 = (Tm - 1) / 2 + 1, T2 = (T1 - 1) / 2 + 1;
    return m->sub_type == SUB_STRIDING ? T2 : (T2 - 1) / 2 + 1;
}

/* depthwise 3x3, stride 2, pad 1 over [row][f][c] maps: output rows [i0, i1) of `o` (Fo columns) from input rows
 * `in` (Fi columns); output row r reads input rows 2r + kh (kh = 0..2), i.e. the caller passes `in` already offset so
 * that input row 2r - 1 + kh of the full map is in[2r + kh]. Rows flagged invalid in `ok` are written as zeros. */
typedef struct { const tstt_model *m; const float *in, *w, *b; float *o; int Fi, Fo; const unsigned char *ok; } dwjob2_t;
static void dw2d_rows(void *a, int i0, int i1) {
    const dwjob2_t *j = (const dwjob2_t *)a;
    const int C = j->m->C, Fi = j->Fi, Fo = j->Fo;
    for (int r = i0; r < i1; r++) {
        float *orow = j->o + (size_t)r * Fo * C;
        if (!j->ok[r]) { memset(orow, 0, sizeof(float) * (size_t)Fo * C); continue; }
        j->m->k->dw3x3s2(j->in + (size_t)(2 * r) * Fi * C, Fi, Fo, C, j->w, j->b, orow);
    }
}
static void relu_rows(float *x, size_t n) { for (size_t i = 0; i < n; i++) x[i] = x[i] > 0.f ? x[i] : 0.f; }

/* FastConformer dw_striding: conv0 (1->C, 3x3 s2) + ReLU, then twice [depthwise 3x3 s2, pointwise C->C, ReLU], then
 * Linear(F3*C -> d). Chunked like subsample(): SUB_CH output frames at a time; the stage-1/2 rows a chunk needs
 * (4n+3 and 2n+1 rows) are recomputed at chunk borders. Rows outside a stage's [0, T_stage) are zero padding. */
static void subsample_dw(tstt_model *m, const float *mel, int T, float *x, float *a1, float *col, float *a2) {
    const int C = m->C, F1 = (NMEL - 1) / 2 + 1, F2 = (F1 - 1) / 2 + 1, F3 = (F2 - 1) / 2 + 1;
    const int T1 = (T - 1) / 2 + 1, T2 = (T1 - 1) / 2 + 1, T3 = (T2 - 1) / 2 + 1, CH = SUB_CH;
    float *d2 = col, *p2 = col + (size_t)(2 * CH + 1) * F2 * C, *d3 = a2, *p3 = a2 + (size_t)CH * F3 * C;
    unsigned char ok2[2 * SUB_CH + 1], ok3[SUB_CH];
    for (int t0 = 0; t0 < T3; t0 += CH) {
        const int nt = T3 - t0 < CH ? T3 - t0 : CH, n2 = 2 * nt + 1, r2 = 2 * t0 - 1, r1 = 2 * r2 - 1;
        c0job_t cj = {m, mel, T, T1, r1, a1, 1};
        tstt_parallel_for(m->ctx.pool, 2 * n2 + 1, 1, 2, conv0_rows, &cj);
        for (int i = 0; i < n2; i++) ok2[i] = r2 + i >= 0 && r2 + i < T2;
        dwjob2_t j2 = {m, a1, m->dw_w[0], m->dw_b[0], d2, F1, F2, ok2};
        tstt_parallel_for(m->ctx.pool, n2, 1, 2, dw2d_rows, &j2);
        linear(m, &m->pw[0], d2, n2 * F2, p2);
        relu_rows(p2, (size_t)n2 * F2 * C);
        for (int i = 0; i < n2; i++)
            if (!ok2[i]) memset(p2 + (size_t)i * F2 * C, 0, sizeof(float) * (size_t)F2 * C); /* padding stays zero */
        for (int i = 0; i < nt; i++) ok3[i] = 1;
        dwjob2_t j3 = {m, p2, m->dw_w[1], m->dw_b[1], d3, F2, F3, ok3};
        tstt_parallel_for(m->ctx.pool, nt, 1, 2, dw2d_rows, &j3);
        linear(m, &m->pw[1], d3, nt * F3, p3);
        relu_rows(p3, (size_t)nt * F3 * C);
        linear(m, &m->sub_out, p3, nt, x + (size_t)t0 * m->d); /* [f][c] rows = permuted sub.out input */
    }
}
static void subsample(tstt_model *m, const float *mel, int T, float *x, float *a1, float *col, float *a2) {
    if (m->sub_type == SUB_DW_STRIDING) { subsample_dw(m, mel, T, x, a1, col, a2); return; }
    const int C = m->d, F0 = NMEL, F1 = (F0 - 1) / 2 + 1, F2 = (F1 - 1) / 2 + 1;
    const int T1 = (T - 1) / 2 + 1, T2 = (T1 - 1) / 2 + 1;
    const int KC = 9 * C, CH = SUB_CH;
    for (int t0 = 0; t0 < T2; t0 += CH) {
        const int nt = T2 - t0 < CH ? T2 - t0 : CH, r0 = 2 * t0 - 1; /* first conv0 row this chunk needs */
        c0job_t cj = {m, mel, T, T1, r0, a1, 0};
        tstt_parallel_for(m->ctx.pool, 2 * nt + 1, 1, 2, conv0_rows, &cj);
        for (int t = 0; t < nt; t++)
            for (int f = 0; f < F2; f++) {
                float *rw = col + ((size_t)t * F2 + f) * KC;
                for (int kh = 0; kh < 3; kh++)
                    for (int kw = 0; kw < 3; kw++) {
                        int ti = 2 * (t0 + t) - 1 + kh, fi = 2 * f - 1 + kw;
                        float *dst = rw + (kh * 3 + kw) * C;
                        if (ti < 0 || ti >= T1 || fi < 0 || fi >= F1) memset(dst, 0, sizeof(float) * C);
                        else memcpy(dst, a1 + ((size_t)(ti - r0) * F1 + fi) * C, sizeof(float) * C);
                    }
            }
        linear(m, &m->c2, col, nt * F2, a2);
        for (size_t i = 0; i < (size_t)nt * F2 * C; i++) a2[i] = a2[i] > 0.f ? a2[i] : 0.f;
        linear(m, &m->sub_out, a2, nt, x + (size_t)t0 * m->d); /* [f][c] rows = permuted sub.out input; xscale folded */
    }
}

/* rows: positions T-1 ... -(T-1); interleaved sin/cos as NeMo RelPositionalEncoding (float32 math like torch) */
typedef struct { int T, d; float *pe; } pe_t;
static void rel_pos_rows(void *a, int r0, int r1) {
    const pe_t *e = (const pe_t *)a;
    const int T = e->T, d = e->d;
    const float c = -(float)(log(10000.0) / d);
    for (int r = r0; r < r1; r++) {
        float pos = (float)(T - 1 - r);
        for (int i = 0; i < d; i += 2) {
            float div = expf((float)i * c);
            e->pe[(size_t)r * d + i] = sinf(pos * div);
            e->pe[(size_t)r * d + i + 1] = cosf(pos * div);
        }
    }
}

/* Per-head attention operands (one set per head being processed at once). */
typedef struct {
    float *hu, *hv, *hk, *hvt, *hp; /* q+u, q+v_bias, keys [T][kw]; V^T [dk][Tp]; position rows [P][kw] */
    int8_t *kq, *pq, *vq;           /* int8 attention: keys, position rows, V^T */
    float *ksc, *psc, *vsc;
    int32_t *ksum, *psum, *vsum;    /* their row sums (mat_t.wsum), when the kernel table has gemm_q8u */
} headbuf_t;
/* Per-thread scratch for one block of QB query rows. */
typedef struct { float *S, *B, *A, *O; } blockbuf_t;

typedef struct {
    float *h, *big, *q, *k, *v, *p, *att, *tmp, *pe;
    float **strip; /* per thread: FROWS rows of the FFN hidden activation (fuse) */
    int fuse;      /* this run fuses the FFN (ffn_fused, and one thread or small linear1 weights: FFN_FUSE_MAX_W) */
    headbuf_t *hb; /* 1 (one thread) or H (threads: every head prepared at once) */
    blockbuf_t *bb; /* one per thread */
    int Tp, kw;    /* padded time (V^T row length), row width of the per-head q/k/pos buffers */
    /* position rows of the current layer from the model's cache (pcq != NULL): head hd's row r (offset T-1-r) is
     * row pco + r of block hd (pcP rows per head) */
    const int8_t *pcq;
    const float *pcs;
    const int32_t *pcsum;
    int pco, pcP;
} work_t;
#define QB 32 /* query rows per attention block */
#define FROWS 12 /* FFN rows per strip (ffn_fused): a multiple of the int8 tiles' 2, 3 and 4 rows */
#ifndef FFN_FUSE_MAX_W
/* With threads, the fused FFN splits only by row strips, so every thread reads all of linear1's weights. That pays
 * while they fit a core's L2 (13M: 124 KB, fused is 1-3% faster at 4/8 threads); for the 110M model (1 MiB) the 2-D
 * split GEMM + SiLU + quantize jobs are 7-15% faster (measured on a Core Ultra 7 265K at 4 and 8 threads). One
 * thread always fuses. Same output either way. */
#define FFN_FUSE_MAX_W (256u << 10)
#endif

/* position rows [P][d] (linear_pos output) of head hd -> hp [P][kw] (zero-padded); int8 attention: quantized per row
 * into pq / psc, and their row sums into psum (gemm_q8u tables) */
static void pos_prep(const tstt_model *m, const float *p, int P, int hd, int kw, float *hp, int8_t *pq, float *psc, int32_t *psum) {
    const int d = m->d, dk = d / m->H;
    for (int r = 0; r < P; r++) {
        memcpy(hp + (size_t)r * kw, p + (size_t)r * d + hd * dk, sizeof(float) * dk);
        for (int j = dk; j < kw; j++) hp[(size_t)r * kw + j] = 0.f;
    }
    if (m->attn_q8) {
        m->k->quantize_rows(hp, P, kw, pq, psc);
        if (m->k->gemm_q8u) tstt_row_sums(pq, P, kw, psum);
    }
}

/* gather head hd into contiguous buffers (and quantize keys, position rows and V^T for int8 attention) */
static void head_prep(const tstt_model *m, const layer_t *l, const work_t *w, int T, int hd, const headbuf_t *b) {
    const int d = m->d, dk = d / m->H, P = 2 * T - 1, Tp = w->Tp, kw = w->kw;
    for (int t = 0; t < T; t++) {
        const float *qr = w->q + (size_t)t * d + hd * dk;
        for (int j = 0; j < dk; j++) {
            b->hu[(size_t)t * kw + j] = qr[j] + l->u[hd * dk + j];
            b->hv[(size_t)t * kw + j] = qr[j] + l->vb[hd * dk + j];
            b->hvt[(size_t)j * Tp + t] = w->v[(size_t)t * d + hd * dk + j]; /* V^T [dk][Tp] */
        }
        memcpy(b->hk + (size_t)t * kw, w->k + (size_t)t * d + hd * dk, sizeof(float) * dk);
        for (int j = dk; j < kw; j++) b->hu[(size_t)t * kw + j] = b->hv[(size_t)t * kw + j] = b->hk[(size_t)t * kw + j] = 0.f;
    }
    for (int j = 0; j < dk; j++)
        for (int t = T; t < Tp; t++) b->hvt[(size_t)j * Tp + t] = 0.f;
    if (!w->pcq) pos_prep(m, w->p, P, hd, kw, b->hp, b->pq, b->psc, b->psum);
    if (m->attn_q8) { /* keys and V^T become int8 "weights" with one scale per row */
        m->k->quantize_rows(b->hk, T, kw, b->kq, b->ksc);
        m->k->quantize_rows(b->hvt, dk, Tp, b->vq, b->vsc);
        if (m->k->gemm_q8u) {
            tstt_row_sums(b->kq, T, kw, b->ksum);
            tstt_row_sums(b->vq, dk, Tp, b->vsum);
        }
    }
}

/* query rows [i0, i0 + QB) of head hd -> columns of w->att */
static void head_block(const tstt_model *m, tstt_ctx *c, const work_t *w, const headbuf_t *b, const blockbuf_t *s, int T,
                       int hd, int i0) {
    const int d = m->d, dk = d / m->H, Tp = w->Tp, kw = w->kw, q8 = m->attn_q8;
    const int nb = T - i0 < QB ? T - i0 : QB, r0 = T - i0 - nb, nr = T + nb - 1;
    mat_t Km = {T, kw, 0, b->hk, NULL, NULL, NULL, NULL}, Vt = {dk, Tp, 0, b->hvt, NULL, NULL, NULL, NULL};
    mat_t Pm = {nr, kw, 0, b->hp + (size_t)r0 * kw, NULL, NULL, NULL, NULL};
    if (q8) {
        Km.G = kw; Km.f = NULL; Km.q = b->kq; Km.s = b->ksc;
        Vt.G = Tp; Vt.f = NULL; Vt.q = b->vq; Vt.s = b->vsc;
        Pm.G = kw; Pm.f = NULL; Pm.q = b->pq + (size_t)r0 * kw; Pm.s = b->psc + r0;
        if (m->k->gemm_q8u) Km.wsum = b->ksum, Vt.wsum = b->vsum, Pm.wsum = b->psum + r0;
        if (w->pcq) { /* cached rows of this head */
            const size_t row = (size_t)hd * w->pcP + w->pco + r0;
            Pm.q = w->pcq + row * kw; Pm.s = w->pcs + row;
            if (m->k->gemm_q8u) Pm.wsum = w->pcsum + row;
        }
    }
    int err = tstt_gemm(c, &Km, NULL, b->hu + (size_t)i0 * kw, nb, s->S);
    err |= tstt_gemm(c, &Pm, NULL, b->hv + (size_t)i0 * kw, nb, s->B);
    for (int ii = 0; ii < nb; ii++) {
        const float *sr = s->S + (size_t)ii * T, *br = s->B + (size_t)ii * nr + (nb - 1 - ii);
        float *ar = s->A + (size_t)ii * Tp;
        m->k->softmax_add(sr, br, ar, T);
        for (int j = T; j < Tp; j++) ar[j] = 0.f;
    }
    err |= tstt_gemm(c, &Vt, NULL, s->A, nb, s->O);
    for (int ii = 0; ii < nb; ii++)
        memcpy(w->att + (size_t)(i0 + ii) * d + hd * dk, s->O + (size_t)ii * dk, sizeof(float) * dk);
    if (err) c->err = 1;
}

typedef struct { tstt_model *m; const layer_t *l; const work_t *w; int T, nblk; } attjob_t;

#ifndef POS_CACHE_BYTES
#define POS_CACHE_BYTES (16u << 20) /* position-row cache limit: T up to ~800 frames (64 s) for the 110M model */
#endif
/* (Re)build the position-row cache for offsets up to T-1 from this utterance's w->pe: per layer the linear_pos GEMM
 * into w->p, then per head the same pos_prep as the uncached path, into the cache. On allocation failure the cache is
 * left empty (pc_T = 0) and the utterance computes its rows as before. */
typedef struct { tstt_model *m; const work_t *w; int P, li; } pcjob_t;
static void pc_head(void *a, int hd, int th) {
    const pcjob_t *j = (const pcjob_t *)a;
    const tstt_model *m = j->m;
    const int kw = j->w->kw;
    const size_t row = ((size_t)j->li * m->H + hd) * j->P;
    (void)th;
    pos_prep(m, j->w->p, j->P, hd, kw, j->w->hb[m->nthreads > 1 ? hd : 0].hp, m->pc_q + row * kw, m->pc_s + row,
             m->pc_sum ? m->pc_sum + row : NULL);
}
static void pos_cache_build(tstt_model *m, const work_t *w, int T) {
    const int H = m->H, P = 2 * T - 1, kw = w->kw;
    const size_t rows = (size_t)m->n_layers * H * P;
    free(m->pc_q); free(m->pc_s); free(m->pc_sum);
    m->pc_T = 0, m->pc_bytes = 0;
    m->pc_q = (int8_t *)malloc(rows * kw);
    m->pc_s = (float *)malloc(rows * sizeof(float));
    m->pc_sum = m->k->gemm_q8u ? (int32_t *)malloc(rows * sizeof(int32_t)) : NULL;
    if (!m->pc_q || !m->pc_s || (m->k->gemm_q8u && !m->pc_sum)) {
        free(m->pc_q); free(m->pc_s); free(m->pc_sum);
        m->pc_q = NULL, m->pc_s = NULL, m->pc_sum = NULL;
        return;
    }
    for (int li = 0; li < m->n_layers && !m->err; li++) {
        gemm(m, &m->L[li].pos, NULL, w->pe, P, w->p);
        pcjob_t j = {m, w, P, li};
        if (m->nthreads > 1) tstt_pool_run(m->ctx.pool, H, pc_head, &j); /* threads: one headbuf per head */
        else for (int hd = 0; hd < H; hd++) pc_head(&j, hd, 0);
    }
    if (!m->err) m->pc_T = T, m->pc_bytes = rows * (kw + sizeof(float) + (m->pc_sum ? sizeof(int32_t) : 0));
}
static void prep_task(void *a, int hd, int th) {
    const attjob_t *j = (const attjob_t *)a;
    (void)th;
    head_prep(j->m, j->l, j->w, j->T, hd, &j->w->hb[hd]);
}
static void block_task(void *a, int t, int th) {
    const attjob_t *j = (const attjob_t *)a;
    const int hd = t / j->nblk, i0 = (t % j->nblk) * QB;
    head_block(j->m, &j->m->tctx[th], j->w, &j->w->hb[hd], &j->w->bb[th], j->T, hd, i0);
}

/* Relative-position MHSA (Transformer-XL style, as NeMo RelPositionMultiHeadAttention), done per head and per block
 * of QB query rows with GEMMs:  S = (q+u) K^T,  B = (q+v) P^T over the band of position rows the block needs,
 * score[i][j] = S[i][j] + B[i][j + T-1-i]  (this is NeMo's rel_shift), softmax, then A V.
 * With m->attn_q8 the three products run on the int8 kernel: keys and position rows are quantized per row (dk zero-
 * padded to a multiple of 16), V^T per row, queries and probabilities per row by tstt_gemm.
 * Threads: all heads are prepared in parallel, then the (head, query block) pairs run as independent tasks, each
 * with its own scratch and context; every block is computed identically whatever thread runs it. */
static void attention(tstt_model *m, const layer_t *l, const float *h, const float *pe, int T, work_t *w, float *out, float *x) {
    const int H = m->H, P = 2 * T - 1, nblk = (T + QB - 1) / QB;
    { /* q (1/sqrt(dk) folded into q, u, v_bias), k, v: h quantized once, one parallel job */
        const mat_t *W[3] = {&l->q.w, &l->k.w, &l->v.w};
        const float *b[3] = {l->q.b, l->k.b, l->v.b};
        float *Y[3] = {w->q, w->k, w->v};
        if (tstt_gemm_multi(&m->ctx, 3, W, b, h, T, Y)) m->err = 1;
    }
    if (!w->pcq) gemm(m, &l->pos, NULL, pe, P, w->p);
    if (m->nthreads > 1) {
        attjob_t j = {m, l, w, T, nblk};
        tstt_pool_run(m->ctx.pool, H, prep_task, &j);
        tstt_pool_run(m->ctx.pool, H * nblk, block_task, &j);
        for (int i = 0; i < m->nthreads; i++)
            if (m->tctx[i].err) { m->err = 1; m->tctx[i].err = 0; }
    } else {
        for (int hd = 0; hd < H; hd++) {
            head_prep(m, l, w, T, hd, &w->hb[0]);
            for (int b = 0; b < nblk; b++) head_block(m, &m->ctx, w, &w->hb[0], &w->bb[0], T, hd, b * QB);
        }
        if (m->ctx.err) { m->err = 1; m->ctx.err = 0; }
    }
    linear_add(m, &l->o, w->att, NULL, T, out, x); /* x += output projection */
}

typedef struct { const tstt_model *m; const layer_t *l; const float *x; float *o; int T; qbuf_t *q; int u8; } dwjob_t;
static void dw_rows(void *a, int t0, int t1) {
    const dwjob_t *j = (const dwjob_t *)a;
    const int d = j->m->d;
    j->m->k->dwconv(j->x, j->T, d, j->m->ksz, j->l->dw_w, j->l->dw_b, j->o, t0, t1);
    if (!j->q) return;
    /* fused: SiLU and pw2's input quantization of these rows while they are in cache (same values as silu_par +
     * tstt_gemm's quantization: both are per element / per row) */
    float *o = j->o + (size_t)t0 * d;
    j->m->k->silu(o, (t1 - t0) * d);
    (j->u8 ? j->m->k->quantize_rows_u8 : j->m->k->quantize_rows)(o, t1 - t0, d, j->q->xq + (size_t)t0 * d, j->q->xs + t0);
}

static void conv_module(tstt_model *m, const layer_t *l, const float *h, int T, work_t *w, float *out, float *x) {
    const int d = m->d;
    linear(m, &l->pw1, h, T, w->big);                              /* [T][2d] */
    ew_t e = {m, w->big, 0, 0, 0, w->q, d};
    tstt_parallel_for(m->ctx.pool, T, 1, 4, glu_rows, &e);         /* a * sigmoid(b) over channels */
    const int fuse = tstt_gemm_q8(&l->pw2.w);
    if (fuse && tstt_qbuf_reserve(&m->ctx.qa, T, d)) { m->err = 1; return; }
    dwjob_t dj = {m, l, w->q, w->k, T, fuse ? &m->ctx.qa : NULL, tstt_gemm_u8(&m->ctx, &l->pw2.w)};
    tstt_parallel_for(m->ctx.pool, T, 1, 4, dw_rows, &dj);         /* depthwise conv (BatchNorm folded) [+ SiLU, quantize] */
    if (!fuse) silu_par(m, w->k, T * d);
    linear_add(m, &l->pw2, w->k, fuse ? &m->ctx.qa : NULL, T, out, x); /* x += pw2 */
}

/* macaron FFN: x += linear2(silu(linear1(h))) (0.5 folded into linear2). Fused: linear1, SiLU and linear2's input
 * quantization strip by strip, so the [T][dff] hidden activation stays in cache. */
static void ffn(tstt_model *m, const lin_t *l1, const lin_t *l2, const float *h, int T, work_t *w, float *x) {
    if (w->fuse) {
        if (tstt_gemm_silu_quant(&m->ctx, &l1->w, l1->b, h, T, tstt_gemm_u8(&m->ctx, &l2->w), &m->ctx.qa, w->strip, FROWS)) m->err = 1;
        linear_add(m, l2, NULL, &m->ctx.qa, T, w->tmp, x);
        return;
    }
    linear(m, l1, h, T, w->big);
    silu_par(m, w->big, T * m->dff);
    linear_add(m, l2, w->big, NULL, T, w->tmp, x);
}

static void norm(tstt_model *m, const ln_t *ln, float *x, int T, int d, float *out) {
    ew_t e = {m, x, 0, ln->g, ln->b, out, d};
    tstt_parallel_for(m->ctx.pool, T, 1, 8, ln_rows, &e);
}

typedef struct { const tstt_model *m; const float *audio; int L; float *mel; } meljob_t;
static void mel_rows(void *a, int t0, int t1) {
    const meljob_t *j = (const meljob_t *)a;
    tstt_mel_range(j->m->window, j->m->fb, j->audio, j->L, t0, t1, j->mel);
}

/* ------------------------------------------------------------------ decoding */
/* Append one SentencePiece piece: U+2581 is a word boundary (a space, except at the start). */
static void put_piece(const char *pc, char *out, size_t out_cap, size_t *n) {
    for (; *pc && *n + 1 < out_cap; pc++) {
        if ((unsigned char)pc[0] == 0xE2 && (unsigned char)pc[1] == 0x96 && (unsigned char)pc[2] == 0x81) {
            if (*n > 0) out[(*n)++] = ' ';
            pc += 2;
        } else out[(*n)++] = *pc;
    }
}

/* CTC greedy: argmax per frame, collapse repeats, drop blanks (index V - 1). */
static size_t ctc_greedy(const tstt_model *m, const float *logits, int T, char *out, size_t out_cap) {
    const int V = m->n_vocab + 1;
    size_t n = 0;
    int prev = -1;
    for (int t = 0; t < T; t++) {
        const float *r = logits + (size_t)t * V;
        int best = 0;
        for (int c = 1; c < V; c++) if (r[c] > r[best]) best = c;
        if (best != prev && best != V - 1) put_piece(m->vocab[best], out, out_cap, &n);
        prev = best;
    }
    return n;
}

#ifdef TDT_STATS
static long nb, nrows, nused;
static void tdt_stats(void) { fprintf(stderr, "[tdt] batches %ld rows %ld used %ld\n", nb, nrows, nused); }
#endif
#ifndef TDT_B
/* joint rows evaluated per t_out GEMM with threads (frames t .. t+TDT_B-1 under one prediction state). Speed set, 265K:
 * at 1 thread the extra rows cost more than the saved GEMM calls (TDT time +6% at B=2, +9% at B=4), so 1 thread uses
 * B = 1; at 8 threads B=4 cuts TDT time ~12% (the 4-row GEMM is split across the pool). Same transcript for any B. */
#define TDT_B 4
#endif
/* Floats of TDT decoder scratch: h, c [H], gates [4H], pred projection P [J], joint hidden z [TDT_B][J], joint
 * outputs [TDT_B][V+1+n_dur]. */
static size_t tdt_scratch(const tstt_model *m) {
    return m->tdt ? (size_t)6 * m->tH + (1 + TDT_B) * (size_t)m->tJ + (size_t)TDT_B * (m->n_vocab + 1 + m->n_dur) : 0;
}

static float sigmoidf(float x) { return 1.f / (1.f + expf(-x)); }

/* One step of the prediction network from previous token k (k = V, the blank/padding row: start of sequence, whose
 * input is a zero vector): gates = gx[k] + W_hh h (PyTorch order i, f, g, o), update c and h in place, then the
 * joint's projection P = W_pred h + b, which changes only when a token is emitted. */
static void tdt_predict(tstt_model *m, int k, float *h, float *c, float *gates, float *P) {
    const int H = m->tH, K4 = 4 * H;
    const mat_t *g = &m->t_gx;
    gemm(m, &m->t_whh, NULL, h, 1, gates);
    if (g->f) {
        const float *r = g->f + (size_t)k * K4;
        for (int i = 0; i < K4; i++) gates[i] += r[i];
    } else if (g->h) {
        const uint16_t *r = g->h + (size_t)k * K4;
        for (int i = 0; i < K4; i++) gates[i] += f16_to_f32(r[i]);
    } else {
        const int8_t *q = g->q + (size_t)k * K4;
        const float *sc = g->s + (size_t)k * (K4 / g->G);
        for (int i = 0; i < K4; i++) gates[i] += q[i] * sc[i / g->G];
    }
    if (m->flags & TSTT_FLAG_FAST_LSTM) m->k->lstm_cell(gates, c, h, H);
    else for (int j = 0; j < H; j++) {
        const float ig = sigmoidf(gates[j]), fg = sigmoidf(gates[H + j]), gg = tanhf(gates[2 * H + j]);
        const float og = sigmoidf(gates[3 * H + j]);
        c[j] = fg * c[j] + ig * gg;
        h[j] = og * tanhf(c[j]);
    }
    linear(m, &m->t_pred, h, 1, P);
}

/* Greedy TDT decoding, as NeMo's GreedyTDTInfer / label-looping greedy_batch (blank = V = n_vocab): at frame t the
 * joint relu(E[t] + P) -> token logits [0, V] and duration logits; argmax of each. A blank moves on by its duration (at
 * least 1) and leaves the prediction network alone; a token is emitted, advances the prediction network, and moves on
 * by its duration; after max_symbols tokens of duration 0 on one frame, time moves on by 1. E = joint encoder
 * projection of all frames ([T][J], computed here as one GEMM). */
static size_t tdt_greedy(tstt_model *m, const float *x, int T, float *E, float *scr, char *out, size_t out_cap) {
    const int H = m->tH, J = m->tJ, V = m->n_vocab, nd = m->n_dur, NO = V + 1 + nd;
    float *h = scr, *c = h + H, *gates = c + H, *P = gates + 4 * H, *z = P + J, *lg = z + (size_t)TDT_B * J;
    linear(m, &m->t_enc, x, T, E);
    dump(m, "joint_enc", E, (size_t)T * J);
#ifdef TDT_STATS
    static int reg; if (!reg) { reg = 1; atexit(tdt_stats); }
#endif
    memset(h, 0, sizeof(float) * 2 * H);
    tdt_predict(m, V, h, c, gates, P);
    size_t n = 0;
    int t = 0, nsym = 0;
    /* The prediction state P changes only when a token is emitted, and a blank only moves t forward. So the joint
     * of frames t .. t+B-1 under the current P is evaluated as one B-row GEMM (each row is computed exactly as the
     * single-row GEMM would: row-count invariance), and the greedy walk below consumes rows while it stays inside
     * the batch with no emission. Same decisions, same transcript as one frame at a time. */
    while (t < T && !m->err) {
        const int Bmax = m->nthreads > 1 ? TDT_B : 1, B = T - t < Bmax ? T - t : Bmax;
        for (int b = 0; b < B; b++) {
            const float *e = E + (size_t)(t + b) * J;
            float *zb = z + (size_t)b * J;
            for (int j = 0; j < J; j++) { const float v = e[j] + P[j]; zb[j] = v > 0.f ? v : 0.f; }
        }
        linear(m, &m->t_out, z, B, lg);
#ifdef TDT_STATS
        nb++; nrows += B;
#endif
        const int t0 = t;
        while (t < t0 + B) {
            const float *l = lg + (size_t)(t - t0) * NO;
#ifdef TDT_STATS
            nused++;
#endif
            int k = 0, di = 0;
            for (int i = 1; i <= V; i++) if (l[i] > l[k]) k = i;
            for (int i = 1; i < nd; i++) if (l[V + 1 + i] > l[V + 1 + di]) di = i;
            const int dur = m->dur[di];
            if (k == V) { t += dur > 0 ? dur : 1; nsym = 0; continue; }
            put_piece(m->vocab[k], out, out_cap, &n);
            tdt_predict(m, k, h, c, gates, P);
            if (dur > 0) { t += dur; nsym = 0; }
            else if (++nsym >= m->max_sym) { t += 1; nsym = 0; }
            break; /* P changed: the rest of the batch is stale */
        }
    }
    return n;
}

/* carve n floats (64-byte aligned) from the arena */
static void *carve(uint8_t **p, size_t bytes) {
    void *r = *p;
    *p += (bytes + 63) & ~(size_t)63;
    return r;
}

int tstt_transcribe(tstt_model *m, const float *audio, int n_samples, char *out, size_t out_cap) {
    if (out && out_cap) out[0] = 0;
    if (!m || n_samples < 0 || n_samples > TSTT_MAX_SAMPLES || (!audio && n_samples > 0) || (!out && out_cap)) return -1;
    for (int i = 0; i < n_samples; i++)
        if (!isfinite(audio[i])) return -1;
#ifdef TSTT_PROFILE
    static int reg = 0; if (!reg) { atexit(prof_dump); reg = 1; }
#endif
    m->err = 0;
    const int Tm = tstt_mel_frames(n_samples);
    if (Tm < 4) return 0; /* < ~30 ms of audio: no output frame */
    const int T = sub_frames(m, Tm), d = m->d, H = m->H, dk = d / H, V = m->n_vocab + 1;
    { /* element counts handed to the kernels are int: refuse sizes that would overflow (possible only with an
         unusually large but valid model plus long audio) */
        const int64_t wide = (int64_t)(m->dff > V ? m->dff : V) > 2 * d ? (m->dff > V ? m->dff : V) : 2 * d;
        if ((int64_t)T * wide > INT32_MAX || (int64_t)(2 * T) * d > INT32_MAX || (int64_t)Tm * NMEL > INT32_MAX) return -1;
    }

    /* One arena per utterance. Peak memory matters (31 MiB total for the int8 model on 35 s), so buffers that are
     * never live at the same time share space: the mel features live in the CTC-logits / FFN-hidden buffer `big`,
     * and the subsampling scratch overlays the attention / conv work region. With threads, every head gets its own
     * attention operands and every thread its own block scratch; with one thread there is one of each. */
    work_t w;
    const int NH = m->nthreads > 1 ? H : 1, NT = m->nthreads;
    const size_t Td = (size_t)T * d, P = (size_t)2 * T - 1;
    w.Tp = m->attn_q8 ? (T + 15) & ~15 : (T + 3) & ~3; /* int8 AV needs K % 16 */
    w.kw = m->attn_q8 ? (dk + 15) & ~15 : dk;
    const size_t Tp = (size_t)w.Tp, kw = (size_t)w.kw, F = sizeof(float);
    /* FFN hidden (unless fused: strips), conv pw1 output, CTC logits or (TDT) joint encoder projection */
    w.fuse = m->ffn_fused && (NT == 1 || (size_t)m->dff * d <= FFN_FUSE_MAX_W);
    const int wide_rows = w.fuse ? (2 * d > V ? 2 * d : V) : (m->dff > V ? m->dff : V);
    size_t big = (size_t)T * (wide_rows > m->tJ ? wide_rows : m->tJ) * F, melsz = (size_t)Tm * NMEL * F;
    if (melsz > big) big = melsz;
#define AL(n) (((size_t)(n) + 63) & ~(size_t)63)
    /* position rows: from the model's cache (pc_hit: no per-utterance position buffers), or computed (and cached if
     * pc_on: this utterance builds the cache from them) */
    const int pc_on = m->attn_q8 && !(m->flags & TSTT_FLAG_NO_POS_CACHE) &&
                      (double)m->n_layers * H * (double)P * (kw + 2 * sizeof(float)) <= POS_CACHE_BYTES;
    const int pc_hit = pc_on && T <= m->pc_T;
    const size_t Pp = pc_hit ? 0 : P;
    const size_t common[] = {Td * F, Td * F, Td * F, Td * F, Pp * d * F, Td * F, Td * F, Pp * d * F};
    const size_t head[] = {T * kw * F, T * kw * F, T * kw * F, dk * Tp * F, Pp * kw * F, T * kw, Pp * kw, dk * Tp,
                           T * F, Pp * F, (size_t)dk * F, T * F, Pp * F, (size_t)dk * F}; /* F == sizeof(int32_t) */
    const size_t blk[] = {QB * Tp * F, QB * (Tp + QB) * F, QB * Tp * F, QB * (size_t)dk * F};
    const size_t stripsz = w.fuse ? (size_t)FROWS * m->dff * F : 0;
    size_t ssz[3], work = AL(sizeof(headbuf_t) * NH) + AL(sizeof(blockbuf_t) * NT) + AL(sizeof(float *) * NT) + AL(stripsz) * NT,
           sub = 0, hsz = 0, bsz = 0;
    sub_scratch(m, ssz);
    for (size_t i = 0; i < sizeof common / sizeof common[0]; i++) work += AL(common[i]);
    for (size_t i = 0; i < sizeof head / sizeof head[0]; i++) hsz += AL(head[i]);
    for (size_t i = 0; i < sizeof blk / sizeof blk[0]; i++) bsz += AL(blk[i]);
    work += hsz * NH + bsz * NT;
    for (int i = 0; i < 3; i++) sub += AL(ssz[i]);
    const size_t region = work > sub ? work : sub, xsz = AL(Td * F), tsz = AL(tdt_scratch(m) * F);
    const uint64_t total = (uint64_t)AL(big) + xsz + tsz + region;
#undef AL
    if (total > (uint64_t)SIZE_MAX / 2) return -1; /* 32-bit targets */
    if ((size_t)total > m->arena_cap) { /* one arena per model, reused: no page faults / munmap per utterance */
        free(m->arena);
        m->arena_cap = 0;
        if (!(m->arena = (uint8_t *)malloc((size_t)total))) return -1;
        m->arena_cap = (size_t)total;
    }
    uint8_t *arena = m->arena;
#ifdef TSTT_POISON_ARENA /* debug: stale data must never be read (this build must give bit-identical transcripts and dumps) */
    memset(arena, 0xff, (size_t)total);
#endif
    uint8_t *ap = arena;
    w.big = (float *)carve(&ap, big);
    float *x = (float *)carve(&ap, Td * F);
    float *tscr = (float *)carve(&ap, tsz);
    uint8_t *const r0 = ap;

    PB(0);
    float *mel = w.big;
    {
        meljob_t mj = {m, audio, n_samples, mel};
        tstt_parallel_for(m->ctx.pool, Tm, 1, 64, mel_rows, &mj);
        tstt_mel_normalize(mel, Tm);
    }
    PE(0);
    dump(m, "mel", mel, (size_t)Tm * NMEL);
    PB(1);
    {
        float *a1 = (float *)carve(&ap, ssz[0]), *col = (float *)carve(&ap, ssz[1]), *a2 = (float *)carve(&ap, ssz[2]);
        subsample(m, mel, Tm, x, a1, col, a2);
    }
    PE(1);
    dump(m, "sub", x, Td);

    ap = r0; /* the work buffers reuse the subsampling scratch */
    int si = 0;
#define C(type) (type *)carve(&ap, common[si++])
    w.h = C(float); w.q = C(float); w.k = C(float); w.v = C(float); w.p = C(float); w.att = C(float);
    w.tmp = C(float); w.pe = C(float);
#undef C
    w.hb = (headbuf_t *)carve(&ap, sizeof(headbuf_t) * NH);
    w.bb = (blockbuf_t *)carve(&ap, sizeof(blockbuf_t) * NT);
    w.strip = (float **)carve(&ap, sizeof(float *) * NT);
    for (int i = 0; i < NT; i++) w.strip[i] = (float *)carve(&ap, stripsz);
    for (int i = 0; i < NH; i++) {
        headbuf_t *hb = &w.hb[i];
        si = 0;
#define C(type) (type *)carve(&ap, head[si++])
        hb->hu = C(float); hb->hv = C(float); hb->hk = C(float); hb->hvt = C(float); hb->hp = C(float);
        hb->kq = C(int8_t); hb->pq = C(int8_t); hb->vq = C(int8_t); hb->ksc = C(float); hb->psc = C(float); hb->vsc = C(float);
        hb->ksum = C(int32_t); hb->psum = C(int32_t); hb->vsum = C(int32_t);
#undef C
    }
    for (int i = 0; i < NT; i++) {
        blockbuf_t *bb = &w.bb[i];
        si = 0;
#define C(type) (type *)carve(&ap, blk[si++])
        bb->S = C(float); bb->B = C(float); bb->A = C(float); bb->O = C(float);
#undef C
    }
    {
        pe_t pj = {T, d, w.pe};
        if (!pc_hit) tstt_parallel_for(m->ctx.pool, (int)P, 1, 64, rel_pos_rows, &pj);
    }
    if (pc_on && !pc_hit) pos_cache_build(m, &w, T);
    const int pc_ok = pc_on && T <= m->pc_T, pcP = 2 * m->pc_T - 1;
    w.pcq = NULL, w.pcs = NULL, w.pcsum = NULL, w.pco = m->pc_T - T, w.pcP = pcP;
    float *tmp = w.tmp;
    for (int i = 0; i < m->n_layers; i++) {
        const layer_t *l = &m->L[i];
        /* macaron FFN 1 (0.5 factor folded into linear2) */
        PB(6); norm(m, &l->ffn_ln[0], x, T, d, w.h); PE(6);
        PB(2); ffn(m, &l->ffn1[0], &l->ffn2[0], w.h, T, &w, x); PE(2);
        /* relative-position MHSA */
        norm(m, &l->att_ln, x, T, d, w.h);
        if (pc_ok) {
            const size_t o = (size_t)i * H * pcP;
            w.pcq = m->pc_q + o * kw, w.pcs = m->pc_s + o, w.pcsum = m->pc_sum ? m->pc_sum + o : NULL;
        }
        PB(4); attention(m, l, w.h, w.pe, T, &w, tmp, x); PE(4);
        /* convolution module */
        norm(m, &l->conv_ln, x, T, d, w.h);
        PB(5); conv_module(m, l, w.h, T, &w, tmp, x); PE(5);
        /* macaron FFN 2 */
        PB(7); norm(m, &l->ffn_ln[1], x, T, d, w.h); PE(7);
        PB(3); ffn(m, &l->ffn1[1], &l->ffn2[1], w.h, T, &w, x); PE(3);
        norm(m, &l->out_ln, x, T, d, x);
        if (m->dump_dir[0]) {
            char nm[16];
            snprintf(nm, sizeof nm, "l%02d", i);
            dump(m, nm, x, Td);
        }
    }
    size_t n = 0;
    if (m->tdt) {
        PB(9);
        n = tdt_greedy(m, x, T, w.big, tscr, out, out_cap);
        PE(9);
    } else { /* CTC head + greedy decode */
        float *logits = w.big;
        PB(8);
        linear(m, &m->dec, x, T, logits);
        PE(8);
        dump(m, "logits", logits, (size_t)T * V);
        if (!m->err) n = ctc_greedy(m, logits, T, out, out_cap);
    }
    while (n > 0 && out[n - 1] == ' ') n--;
    if (out_cap) out[n] = 0;
    if (m->err) {
        if (out_cap) out[0] = 0;
        return -1;
    }
    return (int)n;
}
