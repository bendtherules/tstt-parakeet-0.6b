/* cohere_v2 (format version 3): the encoder-decoder path. Encoder = FastConformer-style blocks with RMSNorm,
 * SwiGLU macaron FFNs, RoPE attention with per-head q/k norm, and the conv module tstt already runs for parakeet
 * (BatchNorm folded at convert time). Decoder = pre-RMSNorm GQA transformer over the encoder output with a tied
 * head; greedy decoding, prompt = prefix ids + style token + language token (reference model.cpp).
 *
 * Each stage cites transcribe.cpp src/arch/cohere_v2 (validated against the transformers implementation):
 * encoder.cpp for the blocks, decoder.cpp for the decode graphs, model.cpp for the prompt. The subsampling
 * geometry is tstt's dw_striding x8 path with SiLU activations and an unactivated conv0 (the table kernel fuses
 * ReLU; see conv0_lin). tstt computes only the valid frames, which the reference produces by running one padded
 * frame and masking it to zero at every consumer - identical, because a masked row is zero and every consumer
 * masks it.
 *
 * Weight layout and folds: docs/COHERE-TSTT-FORMAT.md. The attention scale 1/sqrt(head_dim) is folded into the q
 * projection at convert time (single site), so no runtime scaling exists anywhere.
 *
 * Decoder v1 notes: cross-attention runs through the same int8 GEMM machinery as the encoder (the cross-K/V
 * cache is static per utterance, so it is quantized once). Self-attention keys are quantized at write time (one
 * row per generated position); the AV product over the growing V cache stays f32 scalar - it is O(pos * hd) per
 * step and a rounding footnote, not a bottleneck at dictation lengths.
 */
#include <math.h>
#ifndef TSTT_NO_STDIO
#include <stdio.h>
#endif
#include <stdlib.h>
#include <string.h>
#include "internal.h"
#include "tstt.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
#define CQB 32   /* encoder query rows per attention block (model.c's QB) */
#define CDCH 8   /* subsampling chunk (model.c's SUB_CH) */
#define CPM 24  /* max prompt rows: n_prompt_pre (<= 16) + style + language */

static void cdump(const tstt_model *m, const char *name, const float *x, size_t n); /* defined with the entry */

/* ------------------------------------------------------------------ RoPE tables (encoder.cpp rope_build) */
/* cos/sin [n_pos][hd] with the reference's cat(freqs, freqs) duplication: inv_freq = theta^-(2i/hd) in double,
 * freqs = pos * inv_freq, so cos[j + hd/2] == cos[j] - what the kernels.c rope reads. torch rounds pow/cos/sin
 * once to f32; this does the same. */
static void rope_build(float theta, int hd, int n_pos, float *cos_t, float *sin_t) {
    const int half = hd / 2;
    for (int t = 0; t < n_pos; t++) {
        float *c = cos_t + (size_t)t * hd, *s = sin_t + (size_t)t * hd;
        for (int i = 0; i < half; i++) {
            const float inv = 1.0f / (float)pow((double)theta, (double)(2 * i) / (double)hd);
            const float f = (float)t * inv;
            const float cv = (float)cos((double)f), sv = (float)sin((double)f);
            c[i] = cv; c[i + half] = cv;
            s[i] = sv; s[i + half] = sv;
        }
    }
}

/* ------------------------------------------------------------------ text out (put_piece + ByteFallback) */
/* Append one piece: U+2581 is a word boundary (a space, except at the start); a <0xNN> piece emits that byte;
 * control tokens are stored as empty pieces by the converter, so they decode to nothing. */
static void put_piece_cf(const char *pc, char *out, size_t out_cap, size_t *n) {
    if (pc[0] == '<' && pc[1] == '0' && pc[2] == 'x' && pc[3] && pc[4] && pc[5] == '>' && pc[6] == 0) {
        static const char hex[] = "0123456789abcdef";
        const char *h1 = strchr(hex, pc[3]), *h0 = strchr(hex, pc[4]);
        if (h1 && h0 && *n + 1 < out_cap) out[(*n)++] = (char)((int)(h1 - hex) * 16 + (int)(h0 - hex));
        return;
    }
    for (; *pc && *n + 1 < out_cap; pc++) {
        if ((unsigned char)pc[0] == 0xE2 && (unsigned char)pc[1] == 0x96 && (unsigned char)pc[2] == 0x81) {
            if (*n > 0) out[(*n)++] = ' ';
            pc += 2;
        } else out[(*n)++] = *pc;
    }
}

/* ------------------------------------------------------------------ subsampling: conv0 (no act) + silu stages */
/* conv0 without activation: cohere_v2 silus where parakeet relus, and the fused ReLU lives inside the table's
 * conv0 kernel. Subsampling is ~1% of compute, so this scalar twin (same tap order as kernels.c conv0_c) costs
 * nothing measurable and leaves the parakeet path untouched. o is [F1][C] for one output time row. */
static void conv0_lin(const tstt_model *m, const float *mel, int T, int t, float *o) {
    const int C = m->C, F0 = m->nmel, F1 = (F0 - 1) / 2 + 1;
    const float *w = m->c0_w, *b = m->c0_b;
    for (int f = 0; f < F1; f++, o += C) {
        for (int c = 0; c < C; c++) o[c] = b[c];
        for (int kh = 0; kh < 3; kh++) {
            const int ti = 2 * t - 1 + kh;
            if (ti < 0 || ti >= T) continue;
            const float *mrow = mel + (size_t)ti * F0;
            for (int kwc = 0; kwc < 3; kwc++) {
                const int fi = 2 * f - 1 + kwc;
                if (fi < 0 || fi >= F0) continue;
                const float v = mrow[fi];
                const float *wr = w + (size_t)(kh * 3 + kwc) * C;
                for (int c = 0; c < C; c++) o[c] += wr[c] * v;
            }
        }
    }
}

/* depthwise 3x3 stride-2 stage rows (model.c dw2d_rows): rows flagged invalid in ok are zero (the reference's
 * masked rows). */
typedef struct { const tstt_model *m; const float *in, *w, *b; float *o; int Fi, Fo; const unsigned char *ok; } cdwjob_t;
static void cdw2d_rows(void *a, int i0, int i1) {
    const cdwjob_t *j = (const cdwjob_t *)a;
    const int C = j->m->C, Fi = j->Fi, Fo = j->Fo;
    for (int r = i0; r < i1; r++) {
        float *orow = j->o + (size_t)r * Fo * C;
        if (j->ok[r]) j->m->k->dw3x3s2(j->in + (size_t)(2 * r) * Fi * C, Fi, Fo, C, j->w, j->b, orow);
        else memset(orow, 0, sizeof(float) * (size_t)Fo * C);
    }
}

static void csilu_range(void *a, int i0, int i1) {
    void **s = (void **)a;
    ((const tstt_model *)s[0])->k->silu((float *)s[1] + i0, i1 - i0);
}

/* conv0 output rows of one chunk (model.c conv0_rows, no activation): rows outside [0, T1) are zero padding. */
typedef struct { const tstt_model *m; const float *mel; int T, T1, r0; float *a1; } cc0job_t;
static void cc0_rows(void *a, int i0, int i1) {
    const cc0job_t *c = (const cc0job_t *)a;
    const int F1C = ((c->m->nmel - 1) / 2 + 1) * c->m->C;
    for (int r = i0; r < i1; r++) {
        if (c->r0 + r >= 0 && c->r0 + r < c->T1) conv0_lin(c->m, c->mel, c->T, c->r0 + r, c->a1 + (size_t)r * F1C);
        else memset(c->a1 + (size_t)r * F1C, 0, sizeof(float) * (size_t)F1C);
    }
}

/* mel [Tm][nmel] -> x [T3][d]. Same geometry as model.c's subsample_dw (dw3x3s2 stages, pointwise gemms, the
 * [f][c] flatten into sub.out), with SiLU activations. Chunked like it: CDCH output frames at a time, the
 * stage-1/2 rows a chunk needs recomputed at borders, rows outside a stage's range zero. silu(0) = 0, so the
 * zero padding rows and the masked rows both survive the activation unchanged. */
static void subsample_cohere(const tstt_model *m, tstt_state *st, const float *mel, int Tm, float *x,
                             float *a1, float *col, float *a2) {
    const int C = m->C, F1 = (m->nmel - 1) / 2 + 1, F2 = (F1 - 1) / 2 + 1, F3 = (F2 - 1) / 2 + 1;
    const int T1 = (Tm - 1) / 2 + 1, T2 = (T1 - 1) / 2 + 1, T3 = (T2 - 1) / 2 + 1, CH = CDCH;
    float *d2 = col, *p2 = col + (size_t)(2 * CH + 1) * F2 * C, *d3 = a2, *p3 = a2 + (size_t)CH * F3 * C;
    unsigned char ok2[2 * CDCH + 1], ok3[CDCH];
    for (int t0 = 0; t0 < T3 && !st->err; t0 += CH) {
        const int nt = T3 - t0 < CH ? T3 - t0 : CH, n2 = 2 * nt + 1, r2 = 2 * t0 - 1, r1 = 2 * r2 - 1;
        cc0job_t cj = {m, mel, Tm, T1, r1, a1};
        tstt_parallel_for(st->ctx.pool, 2 * n2 + 1, 1, 2, cc0_rows, &cj);
        {
            void *s[2] = {(void *)m, (void *)a1};
            tstt_parallel_for(st->ctx.pool, (2 * n2 + 1) * F1 * C, 8, 1 << 14, csilu_range, s);
        }
        for (int i = 0; i < n2; i++) ok2[i] = r2 + i >= 0 && r2 + i < T2;
        {
            cdwjob_t j2 = {m, a1, m->dw_w[0], m->dw_b[0], d2, F1, F2, ok2};
            tstt_parallel_for(st->ctx.pool, n2, 1, 2, cdw2d_rows, &j2);
        }
        if (tstt_gemm(&st->ctx, &m->pw[0].w, m->pw[0].b, d2, n2 * F2, p2)) { st->err = 1; return; }
        {
            void *s[2] = {(void *)m, (void *)p2};
            tstt_parallel_for(st->ctx.pool, n2 * F2 * C, 8, 1 << 14, csilu_range, s);
        }
        for (int i = 0; i < n2; i++)
            if (!ok2[i]) memset(p2 + (size_t)i * F2 * C, 0, sizeof(float) * (size_t)F2 * C);
        for (int i = 0; i < nt; i++) ok3[i] = 1;
        {
            cdwjob_t j3 = {m, p2, m->dw_w[1], m->dw_b[1], d3, F2, F3, ok3};
            tstt_parallel_for(st->ctx.pool, nt, 1, 2, cdw2d_rows, &j3);
        }
        if (tstt_gemm(&st->ctx, &m->pw[1].w, m->pw[1].b, d3, nt * F3, p3)) { st->err = 1; return; }
        {
            void *s[2] = {(void *)m, (void *)p3};
            tstt_parallel_for(st->ctx.pool, nt * F3 * C, 8, 1 << 14, csilu_range, s);
        }
        if (tstt_gemm(&st->ctx, &m->sub_out.w, m->sub_out.b, p3, nt, x + (size_t)t0 * m->d)) { st->err = 1; return; }
    }
}

/* ------------------------------------------------------------------ encoder attention machinery */
/* Per-head scratch: normed + roped q / k as [T][kw] rows (kw: hd padded to the int8 GEMM's K % 16 == 0), V^T
 * [hd][Tp], and their int8 forms (int8 attention). Same shapes as model.c's headbuf_t. */
typedef struct {
    float *hq, *hk, *hvt;
    int8_t *kq, *vq;
    float *ksc, *vsc;
    int32_t *ksum, *vsum;
} chead_t;

/* Per-thread attention block scratch (model.c's blockbuf_t). */
typedef struct { float *S, *A, *O; } cblk_t;

/* gather head hd of q/k, RMSNorm with the head's [hd] gain, rope at each row's own position; V^T; quantize. */
typedef struct {
    const tstt_model *m; const float *q, *k, *v; const float *qn, *kn;
    const float *cos_t, *sin_t; int T, Tp, kw, nhb; chead_t *hb;
} cprep_t;

static void cprep_head(void *a, int hd, int th) {
    const cprep_t *j = (const cprep_t *)a;
    const tstt_model *m = j->m;
    (void)th;
    chead_t *b = &j->hb[j->nhb > 1 ? hd : 0];
    const int T = j->T, hdd = m->enc_hd, kw = j->kw, d = m->d;
    for (int t = 0; t < T; t++) {
        memcpy(b->hq + (size_t)t * kw, j->q + (size_t)t * d + (size_t)hd * hdd, sizeof(float) * hdd);
        memcpy(b->hk + (size_t)t * kw, j->k + (size_t)t * d + (size_t)hd * hdd, sizeof(float) * hdd);
        for (int i = hdd; i < kw; i++) { b->hq[(size_t)t * kw + i] = 0.f; b->hk[(size_t)t * kw + i] = 0.f; }
    }
    m->k->rmsnorm(b->hq, T, hdd, j->qn, m->enc_eps, b->hq);
    m->k->rmsnorm(b->hk, T, hdd, j->kn, m->enc_eps, b->hk);
    m->k->rope(b->hq, T, 1, hdd, j->cos_t, j->sin_t, b->hq);
    m->k->rope(b->hk, T, 1, hdd, j->cos_t, j->sin_t, b->hk);
    for (int t = 0; t < T; t++)
        for (int i = 0; i < hdd; i++) b->hvt[(size_t)i * j->Tp + t] = j->v[(size_t)t * d + (size_t)hd * hdd + i];
    for (int i = 0; i < hdd; i++)
        for (int t = T; t < j->Tp; t++) b->hvt[(size_t)i * j->Tp + t] = 0.f;
    if (m->attn_q8) {
        m->k->quantize_rows(b->hk, T, kw, b->kq, b->ksc);
        m->k->quantize_rows(b->hvt, hdd, j->Tp, b->vq, b->vsc);
        if (m->k->gemm_q8u) { tstt_row_sums(b->kq, T, kw, b->ksum); tstt_row_sums(b->vq, hdd, j->Tp, b->vsum); }
    }
}

/* query rows of one (head, block) task -> att columns. Bidirectional attention over all T keys, no mask: the
 * encoder runs on valid frames only, so every key is legitimate; `zeros` keeps softmax_add's bias shape. */
typedef struct {
    const tstt_model *m; tstt_ctx *ctx; const cprep_t *pj; chead_t *hb; cblk_t *bb; float *att, *zeros;
    int nblk, nt;
} catt_t;

static void catt_block(void *a, int task, int th) {
    catt_t *j = (catt_t *)a;
    const tstt_model *m = j->pj->m;
    const int T = j->pj->T, hdd = m->enc_hd, kw = j->pj->kw, Tp = j->pj->Tp;
    const int hd = task / j->nblk, i0 = (task % j->nblk) * CQB, nb = T - i0 < CQB ? T - i0 : CQB;
    chead_t *b = &j->hb[j->nt > 1 ? hd : 0];
    cblk_t *s = &j->bb[th];
    mat_t Km = {T, kw, 0, NULL, NULL, NULL, NULL, NULL}, Vt = {hdd, Tp, 0, NULL, NULL, NULL, NULL, NULL};
    if (m->attn_q8) {
        Km.G = kw; Km.q = b->kq; Km.s = b->ksc;
        Vt.G = Tp; Vt.q = b->vq; Vt.s = b->vsc;
        if (m->k->gemm_q8u) Km.wsum = b->ksum, Vt.wsum = b->vsum;
    } else {
        Km.f = b->hk; Vt.f = b->hvt;
    }
    if (tstt_gemm(&j->ctx[th], &Km, NULL, b->hq + (size_t)i0 * kw, nb, s->S)) { j->ctx[th].err = 1; return; }
    /* Attention scale 1/sqrt(hd) on the logits (reference: soft_max_ext's scale; the convert-time fold into the q
     * weights is inert here - the per-head q norm is scale-invariant - so this is the scale's single site). */
    {
        const float inv = 1.f / sqrtf((float)hdd);
        for (int i = 0; i < nb * T; i++) s->S[i] *= inv;
    }
    for (int ii = 0; ii < nb; ii++) {
        m->k->softmax_add(s->S + (size_t)ii * T, j->zeros, s->A + (size_t)ii * Tp, T);
        for (int t = T; t < Tp; t++) s->A[(size_t)ii * Tp + t] = 0.f;
    }
    if (tstt_gemm(&j->ctx[th], &Vt, NULL, s->A, nb, s->O)) { j->ctx[th].err = 1; return; }
    for (int ii = 0; ii < nb; ii++)
        memcpy(j->att + (size_t)(i0 + ii) * m->d + (size_t)hd * hdd, s->O + (size_t)ii * hdd, sizeof(float) * hdd);
}

/* dwconv + silu + pw2's input quantization of these rows while they are in cache (model.c dw_rows, RMSNorm
 * outside): fused exactly like the parakeet path so int8 pw2 reads the same values. */
typedef struct { const tstt_model *m; const clayer_t *l; const float *x; float *o; int T; qbuf_t *q; int u8; } cdwj_t;
static void cdw_rows(void *a, int t0, int t1) {
    const cdwj_t *j = (const cdwj_t *)a;
    const int d = j->m->d;
    j->m->k->dwconv(j->x, j->T, d, j->m->ksz, j->l->dww, j->l->dwb, j->o, t0, t1);
    if (!j->q) return;
    float *o = j->o + (size_t)t0 * d;
    j->m->k->silu(o, (t1 - t0) * d);
    (j->u8 ? j->m->k->quantize_rows_u8 : j->m->k->quantize_rows)(o, t1 - t0, d, j->q->xq + (size_t)t0 * d, j->q->xs + t0);
}

/* silu(gate) * up from two SEPARATE [T][d] buffers. The packed-layout kernel swiglu reads a single [T][2d]
 * tensor, but the two projections are separate GEMM outputs, so this elementwise twin runs over the disjoint
 * buffers. Scalar tstt_fexp = the kernels' scalar tail bit for bit (tested in test_kernels), so values match
 * the packed kernel exactly. */
static void csw2_rows(void *a, int i0, int i1) {
    void **s = (void **)a;
    const float *g = (const float *)s[0], *u = (const float *)s[1];
    float *o = (float *)s[2];
    for (int i = i0; i < i1; i++) o[i] = (g[i] / (1.f + tstt_fexp(-g[i]))) * u[i];
}
static void cswiglu2(const tstt_model *m, tstt_state *st, const float *g, const float *u, int T, int d, float *out) {
    void *s[3] = {(void *)g, (void *)u, (void *)out};
    tstt_parallel_for(st->ctx.pool, (size_t)T * d, 8, 1 << 14, csw2_rows, s);
}

/* ------------------------------------------------------------------ one encoder block (encoder.cpp, in order) */
/* x += 0.5*FFN1(RMSNorm(x)); x += attn(RMSNorm(x)); x += conv(RMSNorm(x)); x += 0.5*FFN2(RMSNorm(x)). No
 * per-block output norm. The 0.5 multiplies the down output (the reference scales the residual branch). */
static void enc_ffn(const tstt_model *m, tstt_state *st, const float *gain, const lin_t *gate, const lin_t *up,
                    const lin_t *down, float *x, int T, float *h, float *g, float *u, float *sw, float *tmp,
                    int li, const char *tag) {
    const int d = m->d;
    char nm[32];
    m->k->rmsnorm(x, T, d, gain, m->enc_eps, h);
    snprintf(nm, sizeof nm, "b%d.%s.norm", li, tag);
    cdump(m, nm, h, (size_t)T * d);
    {
        const mat_t *W[2] = {&gate->w, &up->w};
        const float *B[2] = {gate->b, up->b};
        float *Y[2] = {g, u};
        if (tstt_gemm_multi(&st->ctx, 2, W, B, h, T, Y)) { st->err = 1; return; }
    }
    cswiglu2(m, st, g, u, T, m->dff, sw); /* silu(gate) * up from the two GEMM outputs */
    snprintf(nm, sizeof nm, "b%d.%s.sw", li, tag);
    cdump(m, nm, sw, (size_t)T * m->dff);
    if (tstt_gemm(&st->ctx, &down->w, down->b, sw, T, tmp)) { st->err = 1; return; }
    snprintf(nm, sizeof nm, "b%d.%s.out", li, tag);
    cdump(m, nm, tmp, (size_t)T * d);
    for (int i = 0; i < (size_t)T * d; i++) x[i] += 0.5f * tmp[i];
    snprintf(nm, sizeof nm, "b%d.%s.xpost", li, tag);
    cdump(m, nm, x, (size_t)T * d);
}

static void enc_block(const tstt_model *m, tstt_state *st, const clayer_t *l, int li, int T, const float *cos_t,
                      const float *sin_t, float *x, float *h, float *wq, float *wk, float *wv, float *att,
                      float *big, float *gu[2], float *sw, float *cglu, float *cout, float *tmp,
                      chead_t *hb, cblk_t *bb, float *zeros, tstt_ctx *tctx) {
    const int d = m->d, H = m->H;
    enc_ffn(m, st, l->nff1, &l->gate1, &l->up1, &l->down1, x, T, h, gu[0], gu[1], sw, tmp, li, "ff1");

    /* attention: q, k, v one shared-quantization job; per-head norm + rope; (head, block) tasks; x += o(att). */
    {
        char nm[32];
        snprintf(nm, sizeof nm, "b%d.xattn", li);
        cdump(m, nm, x, (size_t)T * d);
        snprintf(nm, sizeof nm, "b%d.natt", li);
        cdump(m, nm, l->natt, (size_t)d);
    }
    m->k->rmsnorm(x, T, d, l->natt, m->enc_eps, h);
    {
        char nm[32];
        snprintf(nm, sizeof nm, "b%d.attn.norm", li);
        cdump(m, nm, h, (size_t)T * d);
    }
    {
        const mat_t *W[3] = {&l->q.w, &l->k.w, &l->v.w};
        const float *NB[3] = {NULL, NULL, NULL}; /* the bias ARRAY must be non-NULL (dispatch reads bias[i]) */
        float *Y[3] = {wq, wk, wv};
        if (tstt_gemm_multi(&st->ctx, 3, W, NB, h, T, Y)) { st->err = 1; return; }
    }
    {
        const int Tp = (T + 15) & ~15, kw = (m->enc_hd + 15) & ~15, nblk = (T + CQB - 1) / CQB;
        cprep_t pj = {m, wq, wk, wv, l->qn, l->kn, cos_t, sin_t, T, Tp, kw, st->nthreads > 1 ? H : 1, hb};
        catt_t at = {m, tctx, &pj, hb, bb, att, zeros, nblk, st->nthreads};
        if (st->nthreads > 1) {
            tstt_pool_run(st->ctx.pool, H, cprep_head, &pj);
            tstt_pool_run(st->ctx.pool, H * nblk, catt_block, &at);
            for (int i = 0; i < st->nthreads; i++)
                if (tctx[i].err) { st->err = 1; tctx[i].err = 0; }
        } else {
            for (int hd = 0; hd < H && !st->err; hd++) {
                cprep_head(&pj, hd, 0);
                for (int b = 0; b < nblk; b++) catt_block(&at, hd * nblk + b, 0);
                if (tctx[0].err) { st->err = 1; tctx[0].err = 0; }
            }
        }
    }
    {
        char nm[32];
        snprintf(nm, sizeof nm, "b%d.att", li);
        cdump(m, nm, att, (size_t)T * d);
    }
    if (tstt_gemm_ex(&st->ctx, &l->o.w, l->o.b, att, NULL, T, tmp, x)) { st->err = 1; return; }
    {
        char nm[32];
        snprintf(nm, sizeof nm, "b%d.attn.out", li);
        cdump(m, nm, tmp, (size_t)T * d);
    }

    /* conv module (model.c conv_module, RMSNorm in): pw1 -> glu -> dwconv (BN folded) -> silu -> pw2. */
    m->k->rmsnorm(x, T, d, l->nconv, m->enc_eps, h);
    {
        char nm[32];
        snprintf(nm, sizeof nm, "b%d.conv.norm", li);
        cdump(m, nm, h, (size_t)T * d);
    }
    if (tstt_gemm(&st->ctx, &l->pw1.w, l->pw1.b, h, T, big)) { st->err = 1; return; }
    m->k->glu(big, T, d, cglu);
    {
        char nm[32];
        snprintf(nm, sizeof nm, "b%d.conv.glu", li);
        cdump(m, nm, cglu, (size_t)T * d);
    }
    {
        const int fuse = tstt_gemm_q8(&l->pw2.w);
        qbuf_t *qb = NULL;
        if (fuse && tstt_qbuf_reserve(&st->ctx.qa, T, d)) { st->err = 1; return; }
        if (fuse) qb = &st->ctx.qa;
        cdwj_t dj = {m, l, cglu, cout, T, qb, tstt_gemm_u8(&st->ctx, &l->pw2.w)};
        tstt_parallel_for(st->ctx.pool, T, 1, 4, cdw_rows, &dj);
        if (!fuse) { /* model.c conv_module: unfused pw2 gets its silu as a separate pass (cdw_rows only fuses it
                        into the quantization step of the int8 path). */
            void *s[2] = {(void *)m, (void *)cout};
            tstt_parallel_for(st->ctx.pool, (size_t)T * d, 8, 1 << 14, csilu_range, s);
        }
        {
            char nm[32];
            snprintf(nm, sizeof nm, "b%d.conv.dw", li);
            cdump(m, nm, cout, (size_t)T * d);
        }
        if (tstt_gemm_ex(&st->ctx, &l->pw2.w, l->pw2.b, cout, qb, T, tmp, x)) { st->err = 1; return; }
        {
            char nm[32];
            snprintf(nm, sizeof nm, "b%d.conv.out", li);
            cdump(m, nm, tmp, (size_t)T * d);
        }
    }

    enc_ffn(m, st, l->nff2, &l->gate2, &l->up2, &l->down2, x, T, h, gu[0], gu[1], sw, tmp, li, "ff2");
}

/* ------------------------------------------------------------------ cross-attention cache (decoder.cpp build_cross_kv) */
/* Per (layer, head): k = k_norm(k_proj(e)) rows [T][kw] (no RoPE), v^T [hd][Tp]; int8-quantized once per
 * utterance when the model runs int8 attention, else kept in f32. Q never lives here - it is computed per step. */
typedef struct {
    int8_t *kq; float *kf;      /* keys as int8 [T][kw] (attn_q8) or f32 rows */
    float *ksc; int32_t *ksum;  /* per-row scales / row sums of the int8 keys */
    int8_t *vq; float *vf;     /* V^T as int8 [hd][Tp] or f32 */
    float *vsc; int32_t *vsum;
} ccross_t;

/* mat_t of a cross-cache head's keys (N = valid key rows). */
static void ccross_kmat(const tstt_model *m, const ccross_t *c, int T, int kw, mat_t *k) {
    memset(k, 0, sizeof *k);
    k->N = T; k->K = kw;
    if (m->attn_q8) {
        k->G = kw; k->q = c->kq; k->s = c->ksc; k->wsum = c->ksum;
    } else k->f = c->kf;
}
static void ccross_vmat(const tstt_model *m, const ccross_t *c, int hd, int Tp, mat_t *v) {
    memset(v, 0, sizeof *v);
    v->N = hd; v->K = Tp;
    if (m->attn_q8) {
        v->G = Tp; v->q = c->vq; v->s = c->vsc; v->wsum = c->vsum;
    } else v->f = c->vf;
}

/* Build every layer's cross cache from e [T][D]. Serial over layers; the two GEMMs per layer are threaded. */
static void ccross_build(const tstt_model *m, tstt_state *st, const float *e, int T, ccross_t *cr,
                         float *kall, float *vall, float *gk, float *gv) {
    const int D = m->D, H = m->dH, hd = m->dhd, qk = H * hd;
    const int kw = (hd + 15) & ~15, Tp = (T + 15) & ~15;
    for (int l = 0; l < m->dl && !st->err; l++) {
        const cdec_t *dl = &m->CD[l];
        if (tstt_gemm(&st->ctx, &dl->ck.w, NULL, e, T, kall) || tstt_gemm(&st->ctx, &dl->cv.w, NULL, e, T, vall)) {
            st->err = 1;
            return;
        }
        for (int h = 0; h < H; h++) {
            ccross_t *c = &cr[(size_t)l * H + h];
            for (int t = 0; t < T; t++) {
                memcpy(gk + (size_t)t * kw, kall + (size_t)t * qk + (size_t)h * hd, sizeof(float) * hd);
                for (int i = hd; i < kw; i++) gk[(size_t)t * kw + i] = 0.f;
            }
            m->k->rmsnorm(gk, T, hd, dl->ckn, m->dec_eps, gk);
            for (int t = 0; t < T; t++)
                for (int i = 0; i < hd; i++) gv[(size_t)i * Tp + t] = vall[(size_t)t * qk + (size_t)h * hd + i];
            for (int i = 0; i < hd; i++)
                for (int t = T; t < Tp; t++) gv[(size_t)i * Tp + t] = 0.f;
            if (m->attn_q8) {
                m->k->quantize_rows(gk, T, kw, c->kq, c->ksc);
                m->k->quantize_rows(gv, hd, Tp, c->vq, c->vsc);
                if (m->k->gemm_q8u) { tstt_row_sums(c->kq, T, kw, c->ksum); tstt_row_sums(c->vq, hd, Tp, c->vsum); }
            } else {
                memcpy(c->kf, gk, sizeof(float) * (size_t)T * kw);
                memcpy(c->vf, gv, sizeof(float) * (size_t)hd * Tp);
            }
        }
    }
}

/* ------------------------------------------------------------------ decoder */
/* Self-KV cache per (layer, kv-head): keys written per position, quantized at write time (int8 attention) or
 * kept f32; V stays f32 [max_pos][hd] (the AV product is scalar over the growing cache, see the file header). */
typedef struct {
    int8_t *kq; float *kf;      /* [max_pos][kw] */
    float *ksc; int32_t *ksum; /* per-position key scales / row sums */
    float *v;                  /* [max_pos][hd] */
} cself_t;

/* One row of a GEMM matrix as f32 (tied embedding lookup; per-channel int8 or f32 storage). */
static void mat_row_f32(const mat_t *w, int row, float *dst) {
    const int K = w->K;
    if (w->f) memcpy(dst, w->f + (size_t)row * K, sizeof(float) * K);
    else if (w->q) {
        const int8_t *q = w->q + (size_t)row * K;
        const float *s = w->s + (size_t)row * (K / w->G); /* per-channel: one scale per row */
        for (int i = 0; i < K; i++) dst[i] = q[i] * s[i / w->G];
    } else for (int i = 0; i < K; i++) dst[i] = 0.f; /* no f16 in v3 files (converter writes f32 or q8) */
}

/* Decoder block for M rows at positions p0..p0+M-1 (prefill M = prompt length, then M = 1 steps). x is [M][D],
 * extended in place through the block. Writes this block's KV rows and reads the whole cache [0, p0 + M).
 * `zeros` is a zero row of at least max(nk, T_enc) floats for softmax_add's additive-bias argument (a NULL mask
 * means "all keys valid" but the kernel always reads its bias row). */
static int cdec_block(const tstt_model *m, tstt_state *st, const cdec_t *l, cself_t *cs, const ccross_t *cr,
                      int layer, int M, int p0, int T_enc, float *x, float *h, float *wq, float *wk, float *wv,
                      float *big, float *gu[2], float *sw, float *tmp, float *qg, float *S, float *A, float *Amask,
                      float *row, const float *rope_cos, const float *rope_sin, float *zeros) {
    const int D = m->D, H = m->dH, Hkv = m->dHkv, hd = m->dhd, qk = H * hd, kv = Hkv * hd;
    const int kw = (hd + 15) & ~15;
    /* self-attention: q/k/v of the M rows; per (row, head) norm + rope at position p0 + r. k/v projections are
     * [M][Hkv*hd] rows (GQA), q is [M][H*hd]; the kv-head kh slice sits at kv-row offset kh*hd. */
    m->k->rmsnorm(x, M, D, l->ns, m->dec_eps, h);
    {
        const mat_t *W[3] = {&l->sq.w, &l->sk.w, &l->sv.w};
        const float *NB[3] = {NULL, NULL, NULL};
        float *Y[3] = {wq, wk, wv};
        if (tstt_gemm_multi(&st->ctx, 3, W, NB, h, M, Y)) return -1;
    }
    for (int r = 0; r < M; r++) {
        for (int h = 0; h < H; h++) {
            /* q of head h: norm the [hd] slice with the head's gain, rope at this row's position, write it back
             * into wq (the GEMM below reads the rows back out per head). */
            memcpy(row, wq + (size_t)r * qk + (size_t)h * hd, sizeof(float) * hd);
            memset(row + hd, 0, sizeof(float) * (kw - hd));
            m->k->rmsnorm(row, 1, hd, l->sqn, m->dec_eps, row);
            m->k->rope(row, 1, 1, hd, rope_cos + (size_t)(p0 + r) * hd, rope_sin + (size_t)(p0 + r) * hd, row);
            memcpy(wq + (size_t)r * qk + (size_t)h * hd, row, sizeof(float) * hd);
            if (h % (H / Hkv) == 0) { /* the group's first head writes this kv-head's K/V row once */
                const int kh = h / (H / Hkv);
                cself_t *c = &cs[(size_t)layer * Hkv + kh];
                memcpy(row, wk + (size_t)r * kv + (size_t)kh * hd, sizeof(float) * hd);
                memset(row + hd, 0, sizeof(float) * (kw - hd));
                m->k->rmsnorm(row, 1, hd, l->skn, m->dec_eps, row);
                m->k->rope(row, 1, 1, hd, rope_cos + (size_t)(p0 + r) * hd, rope_sin + (size_t)(p0 + r) * hd, row);
                if (m->attn_q8) {
                    m->k->quantize_rows(row, 1, kw, (int8_t *)c->kq + (size_t)(p0 + r) * kw, c->ksc + p0 + r);
                    if (m->k->gemm_q8u) tstt_row_sums((int8_t *)c->kq + (size_t)(p0 + r) * kw, 1, kw, c->ksum + p0 + r);
                } else memcpy(c->kf + (size_t)(p0 + r) * kw, row, sizeof(float) * kw);
                memcpy(c->v + (size_t)(p0 + r) * hd, wv + (size_t)r * kv + (size_t)kh * hd, sizeof(float) * hd);
            }
        }
    }
    /* attention per head: Q rows [M][kw] (normed + roped in place above) vs the cache keys [0, p0 + M). */
    for (int h = 0; h < H; h++) {
        const int kh = h / (H / Hkv);
        const cself_t *c = &cs[(size_t)layer * Hkv + kh];
        const int nk = p0 + M;
        mat_t Km;
        memset(&Km, 0, sizeof Km);
        Km.N = nk; Km.K = kw;
        if (m->attn_q8) {
            Km.G = kw; Km.q = c->kq; Km.s = c->ksc; Km.wsum = c->ksum;
        } else Km.f = c->kf;
        for (int r = 0; r < M; r++) {
            memcpy(qg + (size_t)r * kw, wq + (size_t)r * qk + (size_t)h * hd, sizeof(float) * hd);
            memset(qg + (size_t)r * kw + hd, 0, sizeof(float) * (kw - hd));
        }
        if (tstt_gemm(&st->ctx, &Km, NULL, qg, M, S)) return -1;
        for (int i = 0; i < M * nk; i++) S[i] *= 1.f / sqrtf((float)hd); /* attention logit scale, single site */
        if (layer == 0 && h == 0 && M > 1 && m->dump_dir[0]) cdump(m, "dS0", S, (size_t)M * nk);
        for (int r = 0; r < M; r++) {
            /* softmax over the nk keys; the causal mask hides keys past this row's own position (prefill only:
             * a single step's nk = p0 + 1 keys are all valid, hence the zeros row). */
            m->k->softmax_add(S + (size_t)r * nk, Amask ? Amask + (size_t)r * nk : zeros, A + (size_t)r * nk, nk);
        }
        if (layer == 0 && h == 0 && M > 1 && m->dump_dir[0]) cdump(m, "dA0", A, (size_t)M * nk);
        /* AV: att[r][:] = sum_t A[r][t] * v[t][:] over the f32 V cache (see the file header). */
        for (int r = 0; r < M; r++) {
            float *o = wq + (size_t)r * qk + (size_t)h * hd; /* reuse: attention outputs land back in wq */
            memset(o, 0, sizeof(float) * hd);
            for (int t = 0; t < nk; t++) {
                const float a = A[(size_t)r * nk + t];
                if (a == 0.f) continue;
                const float *v = c->v + (size_t)t * hd;
                for (int i = 0; i < hd; i++) o[i] += a * v[i];
            }
        }
    }
    if (layer == 0 && M > 1 && m->dump_dir[0]) cdump(m, "datt0", wq, (size_t)M * qk);
    if (tstt_gemm_ex(&st->ctx, &l->so.w, NULL, wq, NULL, M, tmp, x)) return -1;
    if (layer == 0 && M > 1 && m->dump_dir[0]) cdump(m, "dx1_0", x, (size_t)M * D);

    /* cross-attention over the static encoder cache (no mask, no RoPE). */
    m->k->rmsnorm(x, M, D, l->nc, m->dec_eps, h);
    if (tstt_gemm(&st->ctx, &l->cq.w, NULL, h, M, wq)) return -1;
    const int Tpc = (T_enc + 15) & ~15; /* V^T's K: A rows must land at this padded stride for the AV GEMM */
    for (int h = 0; h < H; h++) {
        const ccross_t *cc = &cr[(size_t)layer * H + h];
        mat_t Km, Vt;
        ccross_kmat(m, cc, T_enc, kw, &Km);
        ccross_vmat(m, cc, hd, Tpc, &Vt);
        for (int r = 0; r < M; r++) {
            memcpy(qg + (size_t)r * kw, wq + (size_t)r * qk + (size_t)h * hd, sizeof(float) * hd);
            memset(qg + (size_t)r * kw + hd, 0, sizeof(float) * (kw - hd));
            m->k->rmsnorm(qg + (size_t)r * kw, 1, hd, l->cqn, m->dec_eps, qg + (size_t)r * kw);
        }
        if (layer == 0 && h == 0 && M > 1 && m->dump_dir[0]) cdump(m, "dcq0", qg, (size_t)M * kw);
        if (tstt_gemm(&st->ctx, &Km, NULL, qg, M, S)) return -1;
        for (int i = 0; i < M * T_enc; i++) S[i] *= 1.f / sqrtf((float)hd);
        if (layer == 0 && h == 0 && M > 1 && m->dump_dir[0]) cdump(m, "dcS0", S, (size_t)M * T_enc);
        /* A rows at the PADDED stride Tpc, tail past T_enc zeroed (the AV GEMM reads [M][Tpc] rows; the zeros
         * make the padding contribute nothing - the same layout the encoder's attention uses). */
        for (int r = 0; r < M; r++) {
            m->k->softmax_add(S + (size_t)r * T_enc, zeros, A + (size_t)r * Tpc, T_enc);
            for (int t = T_enc; t < Tpc; t++) A[(size_t)r * Tpc + t] = 0.f;
        }
        if (tstt_gemm(&st->ctx, &Vt, NULL, A, M, big)) return -1; /* [M][hd] */
        for (int r = 0; r < M; r++)
            memcpy(wq + (size_t)r * qk + (size_t)h * hd, big + (size_t)r * hd, sizeof(float) * hd);
    }
    if (layer == 0 && M > 1 && m->dump_dir[0]) cdump(m, "dcatt0", wq, (size_t)M * qk);
    if (tstt_gemm_ex(&st->ctx, &l->co.w, NULL, wq, NULL, M, tmp, x)) return -1;
    if (layer == 0 && M > 1 && m->dump_dir[0]) cdump(m, "dx2_0", x, (size_t)M * D);

    /* MLP: down(swiglu(gate, up)) - no biases, the two GEMMs share the normed rows. */
    m->k->rmsnorm(x, M, D, l->nf, m->dec_eps, h);
    {
        const mat_t *W[2] = {&l->fg.w, &l->fu.w};
        const float *NB[2] = {NULL, NULL};
        float *Y[2] = {gu[0], gu[1]};
        if (tstt_gemm_multi(&st->ctx, 2, W, NB, h, M, Y)) return -1;
    }
    cswiglu2(m, st, gu[0], gu[1], M, m->ddff, sw);
    if (tstt_gemm_ex(&st->ctx, &l->fd.w, NULL, sw, NULL, M, tmp, x)) return -1;
    return 0;
}


/* ------------------------------------------------------------------ entry */
static void *ccarve(uint8_t **p, size_t bytes) {
    void *r = *p;
    *p += (bytes + 63) & ~(size_t)63;
    return r;
}
#define CAL(n) (((size_t)(n) + 63) & ~(size_t)63)

/* Debug dump (model.c's dump, local: it is static there). */
static void cdump(const tstt_model *m, const char *name, const float *x, size_t n) {
#ifndef TSTT_NO_STDIO
    if (!m->dump_dir[0]) return;
    char p[600];
    snprintf(p, sizeof p, "%s/%s.f32", m->dump_dir, name);
    FILE *f = fopen(p, "wb");
    if (f) { fwrite(x, sizeof(float), n, f); fclose(f); }
#else
    (void)m; (void)name; (void)x; (void)n;
#endif
}

/* mel frames -> subsampled frames (model.c's sub_frames chain, x8 dw_striding). */
static int csub_frames(int Tm) {
    const int T1 = (Tm - 1) / 2 + 1, T2 = (T1 - 1) / 2 + 1;
    return (T2 - 1) / 2 + 1;
}

/* mel frames across the pool (model.c's mel_task, with the model's pad mode). */
typedef struct { const tstt_model *m; const float *audio; int L, Tm, chunk; float *mel, *scr; } cmel_t;
static void cmel_task(void *a, int task, int th) {
    const cmel_t *j = (const cmel_t *)a;
    const int t0 = task * j->chunk, t1 = t0 + j->chunk < j->Tm ? t0 + j->chunk : j->Tm;
    tstt_mel_range_s(j->m->window, j->m->fb, j->audio, j->L, j->m->nmel, t0, t1, j->mel,
                     j->scr + (size_t)th * TSTT_MEL_SCRATCH_FLOATS, j->m->pad_reflect);
}

int tstt_cohere_state(const tstt_model *m, tstt_state *st, const float *audio, int n_samples, char *out, size_t out_cap) {
    if (out && out_cap) out[0] = 0;
    if (!m || !st || st->m != m || n_samples < 0 || n_samples > TSTT_MAX_SAMPLES || (!audio && n_samples > 0) ||
        (!out && out_cap))
        return -1;
    for (int i = 0; i < n_samples; i++)
        if (!isfinite(audio[i])) return -1;
    st->err = 0;
    const int Tm = tstt_mel_frames(n_samples);
    if (Tm < 16) return 0;
    const int T = csub_frames(Tm), d = m->d, dff = m->dff, D = m->D, H = m->H, hd = m->enc_hd;
    const int dl = m->dl, dH = m->dH, dHkv = m->dHkv, dhd = m->dhd, ddff = m->ddff, V = m->n_vocab;
    const int NT = st->nthreads > 1 ? st->nthreads : 1, NH = NT > 1 ? H : 1;
    const int Tp = (T + 15) & ~15, kwe = (hd + 15) & ~15, kwd = (dhd + 15) & ~15;
    const int maxpos = m->gen_max < m->dmaxpos ? m->gen_max : m->dmaxpos;
    const int F1 = (m->nmel - 1) / 2 + 1, F2 = (F1 - 1) / 2 + 1, F3 = (F2 - 1) / 2 + 1, C = m->C;
    const int nblk = (T + CQB - 1) / CQB;
    const size_t F = sizeof(float);

    /* arena: subsampling scratch overlays the mel region (like model.c), the rest is carved in order */
    size_t sz_mel = CAL((size_t)Tm * m->nmel * F) + CAL((size_t)NT * TSTT_MEL_SCRATCH_FLOATS * F);
    size_t sz_sub = CAL((size_t)(4 * CDCH + 3) * F1 * C * F) + CAL((size_t)2 * (2 * CDCH + 1) * F2 * C * F) +
                    CAL((size_t)2 * CDCH * F3 * C * F);
    size_t enc = 0;
    enc += CAL((size_t)T * d * F) * 8;                /* x, h, wq, wk, wv, att, cglu, cout */
    enc += CAL((size_t)T * 2 * d * F);                /* big (conv pw1) */
    enc += CAL((size_t)T * dff * F) * 3;              /* gu[0], gu[1], sw */
    enc += CAL((size_t)T * d * F);                    /* tmp */
    enc += CAL((size_t)T * hd * F) * 2;               /* rope cos/sin */
    enc += CAL((size_t)Tp * F);                       /* zeros */
    enc += CAL(sizeof(chead_t) * NH) + CAL(sizeof(cblk_t) * NT);
    for (int i = 0; i < NH; i++)
        enc += CAL((size_t)T * kwe * F) * 3 + CAL((size_t)hd * Tp * F) +       /* hq, hk, hvt */
               (m->attn_q8 ? CAL((size_t)T * kwe) * 2 + CAL((size_t)hd * Tp) + /* kq, vq */
               CAL((size_t)T * F) + CAL((size_t)hd * F) + CAL((size_t)T * 4) + CAL((size_t)hd * 4) : 0);
    for (int i = 0; i < NT; i++)
        enc += CAL((size_t)CQB * Tp * F) * 2 + CAL((size_t)CQB * hd * F);
    enc += CAL((size_t)T * D * F);                    /* e: encdec output */
    size_t total = sz_mel + sz_sub + enc + CAL((size_t)T * D * F); /* + cross/self scratch below */
    /* cross cache + self cache + decoder scratch */
    {
        const int qk = dH * dhd;
        total += CAL((size_t)T * qk * F) * 2 + CAL((size_t)T * kwd * F) + CAL((size_t)dhd * Tp * F); /* kall, vall, gk, gv */
        for (int i = 0; i < dl * dH; i++)
            total += m->attn_q8 ? CAL((size_t)T * kwd) + CAL((size_t)T * F) + CAL((size_t)T * 4) +
                                  CAL((size_t)dhd * Tp) + CAL((size_t)dhd * F) + CAL((size_t)dhd * 4)
                                : CAL((size_t)T * kwd * F) + CAL((size_t)dhd * Tp * F);
        for (int i = 0; i < dl * dHkv; i++)
            total += (m->attn_q8 ? CAL((size_t)maxpos * kwd) + CAL((size_t)maxpos * F) + CAL((size_t)maxpos * 4)
                                 : CAL((size_t)maxpos * kwd * F)) + CAL((size_t)maxpos * dhd * F);
        total += CAL((size_t)CPM * D * F) * 3 + CAL((size_t)CPM * qk * F) * 3; /* xd, h, tmp_d, wq, wk, wv */
        total += CAL((size_t)CPM * kwd * F) + CAL((size_t)CPM * maxpos * F) * 2 + CAL((size_t)CPM * CPM * F);
        total += CAL((size_t)CPM * dhd * F) + CAL((size_t)CPM * ddff * F) * 3 + CAL((size_t)kwd * F);
        total += CAL((size_t)maxpos * dhd * F) * 2 + CAL((size_t)(maxpos > T ? maxpos : T) * F);
        total += CAL((size_t)V * F) + CAL((size_t)CPM * 4);
    }
    if (total > st->arena_cap) {
        if (st->arena_ext) return -1;
        free(st->arena);
        st->arena_cap = 0;
        if (!(st->arena = (uint8_t *)malloc(total))) return -1;
        st->arena_cap = total;
    }
    uint8_t *ap = st->arena;
    float *mel = (float *)ccarve(&ap, CAL((size_t)Tm * m->nmel * F));
    float *mscr = (float *)ccarve(&ap, CAL((size_t)NT * TSTT_MEL_SCRATCH_FLOATS * F));
    {
        const int grain = 64;
        int ntasks = (Tm + grain - 1) / grain;
        if (NT < 2 || Tm < 2 * grain) ntasks = 1;
        else if (ntasks > 4 * NT) ntasks = 4 * NT;
        const int chunk = (Tm + ntasks - 1) / ntasks;
        typedef struct { const tstt_model *m; const float *audio; int L, Tm, chunk; float *mel, *scr; } cmel_t;
        /* model.c's mel_task, with the model's pad mode */
        cmel_t mj = {m, audio, n_samples, Tm, chunk, mel, mscr};
        tstt_pool_run(st->ctx.pool, (Tm + chunk - 1) / chunk, cmel_task, &mj);
        tstt_mel_normalize(mel, Tm, m->nmel);
        /* The reference frontend emits one frame past the valid audio and zeroes it: the subsampling convs read
         * those zeros (their taps overlap the frame), so it must be zero here too, after normalization. */
        memset(mel + (size_t)(Tm - 1) * m->nmel, 0, sizeof(float) * (size_t)m->nmel);
    }
    cdump(m, "mel", mel, (size_t)Tm * m->nmel);
    float *a1, *col, *a2;
    {
        a1 = (float *)ccarve(&ap, CAL((size_t)(4 * CDCH + 3) * F1 * C * F));
        col = (float *)ccarve(&ap, CAL((size_t)2 * (2 * CDCH + 1) * F2 * C * F));
        a2 = (float *)ccarve(&ap, CAL((size_t)2 * CDCH * F3 * C * F));
    }
    /* The subsampling scratch (a1/col/a2) is dead once x exists: carve x AFTER resetting into that region,
     * or x would alias the first post-reset buffer (h) and the first rmsnorm would clobber the residual stream. */
    ap = st->arena + sz_mel + sz_sub;
    float *x = (float *)ccarve(&ap, CAL((size_t)T * d * F));
    subsample_cohere(m, st, mel, Tm, x, a1, col, a2);
    cdump(m, "sub", x, (size_t)T * d);
    float *h = (float *)ccarve(&ap, CAL((size_t)T * d * F));
    float *wq = (float *)ccarve(&ap, CAL((size_t)T * d * F));
    float *wk = (float *)ccarve(&ap, CAL((size_t)T * d * F));
    float *wv = (float *)ccarve(&ap, CAL((size_t)T * d * F));
    float *att = (float *)ccarve(&ap, CAL((size_t)T * d * F));
    float *cglu = (float *)ccarve(&ap, CAL((size_t)T * d * F));
    float *cout = (float *)ccarve(&ap, CAL((size_t)T * d * F));
    float *big = (float *)ccarve(&ap, CAL((size_t)T * 2 * d * F));
    float *gu0 = (float *)ccarve(&ap, CAL((size_t)T * dff * F)), *gu1 = (float *)ccarve(&ap, CAL((size_t)T * dff * F));
    float *sw = (float *)ccarve(&ap, CAL((size_t)T * dff * F));
    float *tmp = (float *)ccarve(&ap, CAL((size_t)T * d * F));
    float *cos_t = (float *)ccarve(&ap, CAL((size_t)T * hd * F)), *sin_t = (float *)ccarve(&ap, CAL((size_t)T * hd * F));
    float *zeros = (float *)ccarve(&ap, CAL((size_t)Tp * F));
    memset(zeros, 0, sizeof(float) * (size_t)Tp);
    chead_t *hb = (chead_t *)ccarve(&ap, CAL(sizeof(chead_t) * NH));
    cblk_t *bb = (cblk_t *)ccarve(&ap, CAL(sizeof(cblk_t) * NT));
    for (int i = 0; i < NH; i++) {
        chead_t *b = &hb[i];
        b->hq = (float *)ccarve(&ap, CAL((size_t)T * kwe * F));
        b->hk = (float *)ccarve(&ap, CAL((size_t)T * kwe * F));
        b->hvt = (float *)ccarve(&ap, CAL((size_t)hd * Tp * F));
        if (m->attn_q8) {
            b->kq = (int8_t *)ccarve(&ap, CAL((size_t)T * kwe));
            b->vq = (int8_t *)ccarve(&ap, CAL((size_t)hd * Tp));
            b->ksc = (float *)ccarve(&ap, CAL((size_t)T * F));
            b->vsc = (float *)ccarve(&ap, CAL((size_t)hd * F));
            b->ksum = (int32_t *)ccarve(&ap, CAL((size_t)T * 4));
            b->vsum = (int32_t *)ccarve(&ap, CAL((size_t)hd * 4));
        } else b->kq = NULL, b->vq = NULL, b->ksc = NULL, b->vsc = NULL, b->ksum = NULL, b->vsum = NULL;
    }
    for (int i = 0; i < NT; i++) {
        bb[i].S = (float *)ccarve(&ap, CAL((size_t)CQB * Tp * F));
        bb[i].A = (float *)ccarve(&ap, CAL((size_t)CQB * Tp * F));
        bb[i].O = (float *)ccarve(&ap, CAL((size_t)CQB * hd * F));
    }
    float *gu[2] = {gu0, gu1};
    rope_build(m->enc_theta, hd, T, cos_t, sin_t);
    {
        char nm[16];
        for (int i = 0; i < m->n_layers && !st->err; i++) {
            enc_block(m, st, &m->CL[i], i, T, cos_t, sin_t, x, h, wq, wk, wv, att, big, gu, sw, cglu, cout, tmp,
                      hb, bb, zeros, st->tctx ? st->tctx : &st->ctx);
            snprintf(nm, sizeof nm, "l%02d", i);
            cdump(m, nm, x, (size_t)T * d);
        }
    }
    if (st->err) return -1;
    m->k->rmsnorm(x, T, d, m->enc_final, m->enc_eps, x);
    cdump(m, "enc.final", x, (size_t)T * d);
    float *e = (float *)ccarve(&ap, CAL((size_t)T * D * F));
    if (tstt_gemm(&st->ctx, &m->encdec.w, NULL, x, T, e)) { st->err = 1; return -1; }
    cdump(m, "encdec", e, (size_t)T * D);

    /* cross cache */
    const int qk = dH * dhd;
    float *kall = (float *)ccarve(&ap, CAL((size_t)T * qk * F)), *vall = (float *)ccarve(&ap, CAL((size_t)T * qk * F));
    float *gk = (float *)ccarve(&ap, CAL((size_t)T * kwd * F)), *gv = (float *)ccarve(&ap, CAL((size_t)dhd * Tp * F));
    ccross_t *cr = (ccross_t *)ccarve(&ap, CAL(sizeof(ccross_t) * (size_t)dl * dH));
    for (int l = 0; l < dl; l++)
        for (int hh = 0; hh < dH; hh++) {
            ccross_t *c = &cr[(size_t)l * dH + hh];
            if (m->attn_q8) {
                c->kq = (int8_t *)ccarve(&ap, CAL((size_t)T * kwd));
                c->vq = (int8_t *)ccarve(&ap, CAL((size_t)dhd * Tp));
                c->ksc = (float *)ccarve(&ap, CAL((size_t)T * F));
                c->vsc = (float *)ccarve(&ap, CAL((size_t)dhd * F));
                c->ksum = (int32_t *)ccarve(&ap, CAL((size_t)T * 4));
                c->vsum = (int32_t *)ccarve(&ap, CAL((size_t)dhd * 4));
                c->kf = NULL; c->vf = NULL;
            } else {
                c->kf = (float *)ccarve(&ap, CAL((size_t)T * kwd * F));
                c->vf = (float *)ccarve(&ap, CAL((size_t)dhd * Tp * F));
                c->kq = NULL; c->vq = NULL; c->ksc = NULL; c->vsc = NULL; c->ksum = NULL; c->vsum = NULL;
            }
        }
    ccross_build(m, st, e, T, cr, kall, vall, gk, gv);
    if (st->err) return -1;

    /* self cache */
    cself_t *cs = (cself_t *)ccarve(&ap, CAL(sizeof(cself_t) * (size_t)dl * dHkv));
    for (int l = 0; l < dl; l++)
        for (int kh = 0; kh < dHkv; kh++) {
            cself_t *c = &cs[(size_t)l * dHkv + kh];
            if (m->attn_q8) {
                c->kq = (int8_t *)ccarve(&ap, CAL((size_t)maxpos * kwd));
                c->ksc = (float *)ccarve(&ap, CAL((size_t)maxpos * F));
                c->ksum = (int32_t *)ccarve(&ap, CAL((size_t)maxpos * 4));
                c->kf = NULL;
            } else {
                c->kf = (float *)ccarve(&ap, CAL((size_t)maxpos * kwd * F));
                c->kq = NULL; c->ksc = NULL; c->ksum = NULL;
            }
            c->v = (float *)ccarve(&ap, CAL((size_t)maxpos * dhd * F));
        }

    /* decoder scratch */
    float *xd = (float *)ccarve(&ap, CAL((size_t)CPM * D * F));
    float *hd_ = (float *)ccarve(&ap, CAL((size_t)CPM * D * F));
    float *tmpd = (float *)ccarve(&ap, CAL((size_t)CPM * D * F));
    float *wqd = (float *)ccarve(&ap, CAL((size_t)CPM * qk * F)), *wkd = (float *)ccarve(&ap, CAL((size_t)CPM * qk * F));
    float *wvd = (float *)ccarve(&ap, CAL((size_t)CPM * qk * F));
    float *qgd = (float *)ccarve(&ap, CAL((size_t)CPM * kwd * F));
    float *Sd = (float *)ccarve(&ap, CAL((size_t)CPM * maxpos * F)), *Ad = (float *)ccarve(&ap, CAL((size_t)CPM * maxpos * F));
    float *Amask = (float *)ccarve(&ap, CAL((size_t)CPM * CPM * F));
    float *bigd = (float *)ccarve(&ap, CAL((size_t)CPM * dhd * F));
    float *fg0 = (float *)ccarve(&ap, CAL((size_t)CPM * ddff * F)), *fg1 = (float *)ccarve(&ap, CAL((size_t)CPM * ddff * F));
    float *swd = (float *)ccarve(&ap, CAL((size_t)CPM * ddff * F));
    float *row = (float *)ccarve(&ap, CAL((size_t)kwd * F));
    float *cos_d = (float *)ccarve(&ap, CAL((size_t)maxpos * dhd * F)), *sin_d = (float *)ccarve(&ap, CAL((size_t)maxpos * dhd * F));
    float *zeros_d = (float *)ccarve(&ap, CAL((size_t)(maxpos > T ? maxpos : T) * F));
    memset(zeros_d, 0, sizeof(float) * (size_t)(maxpos > T ? maxpos : T));
    float *logits = (float *)ccarve(&ap, CAL((size_t)V * F));
    int32_t *prompt = (int32_t *)ccarve(&ap, CAL((size_t)CPM * 4));
    rope_build(m->dec_theta, dhd, maxpos, cos_d, sin_d);

    /* prompt (model.cpp: prefix ids + style token + language token) */
    const int style = m->style_sel >= 0 ? m->style_sel : m->def_style;
    int np = 0;
    for (int i = 0; i < m->n_prompt_pre; i++) prompt[np++] = m->prompt_pre[i];
    prompt[np++] = m->style_id[style];
    prompt[np++] = m->lang_sel >= 0 ? m->lang_id[m->lang_sel] : m->auto_lang;
    for (int r = 0; r < np; r++) mat_row_f32(&m->dec_embed, prompt[r], xd + (size_t)r * D);
    cdump(m, "demb", xd, (size_t)np * D);
    for (int r = 0; r < np; r++)
        for (int kk = 0; kk < np; kk++) Amask[(size_t)r * np + kk] = kk <= r ? 0.f : -INFINITY;
    float *dgu[2] = {fg0, fg1};
    for (int l = 0; l < dl && !st->err; l++) {
        if (cdec_block(m, st, &m->CD[l], cs, cr, l, np, 0, T, xd, hd_, wqd, wkd, wvd, bigd, dgu, swd, tmpd, qgd,
                       Sd, Ad, Amask, row, cos_d, sin_d, zeros_d))
            return -1;
        char nm[16];
        snprintf(nm, sizeof nm, "db%d", l);
        cdump(m, nm, xd, (size_t)np * D);
    }
    if (m->dump_dir[0]) { /* parity aid: norm all prefill rows + logits for every row, like the reference dump */
        m->k->rmsnorm(xd, np, D, m->dec_final, m->dec_eps, hd_);
        cdump(m, "dfin", hd_, (size_t)np * D);
        float *lg = (float *)malloc((size_t)np * V * sizeof(float));
        if (lg && tstt_gemm(&st->ctx, &m->dec_embed, NULL, hd_, np, lg) == 0) cdump(m, "dlog", lg, (size_t)np * V);
        free(lg);
    }
    /* greedy from the last prompt row; the residual stream is xd (cdec_block extends it in place). */
    int p = np, tok = -1;
    size_t n = 0;
    for (;;) {
        float *hrow = xd + (size_t)(p == np ? np - 1 : 0) * D;
        m->k->rmsnorm(hrow, 1, D, m->dec_final, m->dec_eps, hd_);
        if (tstt_gemm(&st->ctx, &m->dec_embed, NULL, hd_, 1, logits)) { st->err = 1; return -1; }
        tok = 0;
        for (int c = 1; c < V; c++) if (logits[c] > logits[tok]) tok = c;
        if (tok == m->eos_id || p >= m->gen_max) break;
        put_piece_cf(m->vocab[tok], out, out_cap, &n);
        if (p + 1 >= maxpos) break;
        mat_row_f32(&m->dec_embed, tok, xd);
        for (int l = 0; l < dl && !st->err; l++)
            if (cdec_block(m, st, &m->CD[l], cs, cr, l, 1, p, T, xd, hd_, wqd, wkd, wvd, bigd, dgu, swd, tmpd,
                           qgd, Sd, Ad, NULL, row, cos_d, sin_d, zeros_d))
                return -1;
        p++;
    }
    while (n > 0 && out[n - 1] == ' ') n--;
    if (out_cap) out[n] = 0;
    return st->err ? -1 : (int)n;
}

/* ------------------------------------------------------------------ public options (tstt.h) */
int tstt_set_language(tstt_model *m, const char *code_or_auto) {
    if (!m || !m->aed || !code_or_auto) return -1;
    if (strcmp(code_or_auto, "auto") == 0) { m->lang_sel = -1; return 0; }
    for (int i = 0; i < m->n_langs; i++)
        if (strcmp(code_or_auto, m->lang_code[i]) == 0) { m->lang_sel = i; return 0; }
    return -1;
}

int tstt_set_style(tstt_model *m, const char *name) {
    if (!m || !m->aed || !name) return -1;
    for (int i = 0; i < m->n_styles; i++)
        if (strcmp(name, m->style_name[i]) == 0) { m->style_sel = i; return 0; }
    return -1;
}
