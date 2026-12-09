#ifndef TSTT_INTERNAL_H
#define TSTT_INTERNAL_H
#include <stddef.h>
#include <stdint.h>

#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "tstt reads the little-endian .tstt format by pointer cast; big-endian targets are not supported"
#endif

/* A weight matrix W[N][K] (row-major, PyTorch Linear layout). Either f32, f16 (IEEE half, used by the f16 GEMM), or
 * int8 with one f32 scale per (row, group of G along K). Per-channel int8 is simply G == K. */
typedef struct {
    int N, K, G;
    const float *f;   /* f32 weights, or NULL */
    const int8_t *q;  /* int8 weights, or NULL */
    const float *s;   /* scales [N][K/G] */
    const uint16_t *h; /* f16 weights, or NULL */
    /* int8 per-channel only, optional: wsum[n] = sum_k q[n][k]. Lets the AVX-VNNI table use unsigned activations
     * (x + 128) with vpdpbusd and subtract 128 * wsum[n] (exact), instead of a sign fix-up per instruction. Set at
     * load (and per attention head) only when the kernel table has gemm_q8u; NULL elsewhere. */
    const int32_t *wsum;
} mat_t;

/* Scratch for dynamic activation quantization (int8 weights) and conversion to f16 (f16 weights). */
typedef struct {
    int8_t *xq;
    float *xs;
    size_t cap;
    uint16_t *xh;
    size_t hcap;
} qbuf_t;

/* Fused multiply-add where the hardware has it (always on arm64, x86 with -mfma), written out explicitly so the
 * result does not depend on the compiler's contraction default (clang fuses `a*b+c` in C99 mode, GCC does not).
 * Without FMA hardware it is a plain multiply and add, which is what the SIMD backends do there too. */
#if defined(__ARM_FEATURE_FMA) || defined(__FMA__)
#define TSTT_FMAF(a, b, c) __builtin_fmaf((a), (b), (c))
#else
#define TSTT_FMAF(a, b, c) ((a) * (b) + (c))
#endif

/* exp(x) via Cephes-style range reduction + degree-6 polynomial; ~1e-7 rel. error. Branch-free and
 * libm-free so loops calling it auto-vectorize. The clamp is written so that a NaN input maps to exp(-87)
 * (no undefined float->int conversion); for finite inputs it is unchanged. vf_exp (simd.h) is bit-identical. */
static inline float tstt_fexp(float x) {
    x = x > -87.0f ? x : -87.0f;
    x = x < 88.0f ? x : 88.0f;
    float n = (float)(int)TSTT_FMAF(x, 1.44269504088896341f, x >= 0 ? 0.5f : -0.5f);
    float r = TSTT_FMAF(n, 2.12194440e-4f, TSTT_FMAF(-n, 0.693359375f, x));
    float p = 1.9875691500E-4f;
    p = TSTT_FMAF(p, r, 1.3981999507E-3f);
    p = TSTT_FMAF(p, r, 8.3334519073E-3f);
    p = TSTT_FMAF(p, r, 4.1665795894E-2f);
    p = TSTT_FMAF(p, r, 1.6666665459E-1f);
    p = TSTT_FMAF(p, r, 5.0000001201E-1f);
    p = TSTT_FMAF(p * r, r, r) + 1.0f;
    union { uint32_t u; float f; } sc;
    sc.u = (uint32_t)((int32_t)n + 127) << 23;
    return p * sc.f;
}

/* Compute kernels. src/kernels.c is compiled once per instruction set (e.g. NEON and NEON+dotprod on arm64,
 * AVX2+FMA and baseline on x86-64); each object exports one table, and src/dispatch.c picks one at load time from
 * the CPU features. Shapes: GEMM Y[M][N] = X[M][K] W^T (+ bias); K % 4 == 0 (f32) or K % 16 == 0 (int8). */
typedef struct tstt_kernels {
    const char *name;
    /* Both GEMMs compute output columns [n0, n1) only (0 <= n0 <= n1 <= N; threads split the columns). Every output
     * is computed the same way whatever M, n0 and n1 are (f32: same summation order in every tile; int8: exact
     * integer sum, same epilogue), so results do not depend on the batch size or the thread count. */
    void (*gemm_f32)(const mat_t *W, const float *bias, const float *X, int M, float *Y, int n0, int n1);
    /* int8 weights (per-channel G == K, or grouped G < K) x int8 activations with one scale per row */
    void (*gemm_q8)(const mat_t *W, const float *bias, const int8_t *Xq, const float *xs, int M, float *Y, int n0, int n1);
    /* xq[m][k] = round_half_even(X[m][k] * 127 / max|X[m]|), xs[m] = max|X[m]| / 127 */
    void (*quantize_rows)(const float *X, int M, int K, int8_t *xq, float *xs);
    void (*layernorm)(const float *x, int M, int D, const float *g, const float *b, float *out); /* g may be NULL */
    void (*silu)(float *x, int n);
    void (*glu)(const float *x, int T, int d, float *out);          /* out[t][c] = x[t][c] * sigmoid(x[t][d+c]) */
    void (*softmax_add)(const float *s, const float *b, float *a, int T); /* a = softmax(s + b) */
    /* depthwise conv over time, "same" padding: out[t][c] = b[c] + sum_j w[j][c] * x[t+j-(K-1)/2][c]; C % 4 == 0;
     * output rows [t0, t1) only */
    void (*dwconv)(const float *x, int T, int C, int K, const float *w, const float *b, float *out, int t0, int t1);
    void (*add)(float *x, const float *y, int n); /* x += y, n % 4 == 0 */
    /* f16 weights x f16 activations (ARMv8.2 FP16 tables only, else NULL: f16 weights are then widened to f32 at load).
     * K % 8 == 0. Same column-range / batch-size invariance as the other GEMMs. */
    void (*gemm_f16)(const mat_t *W, const float *bias, const uint16_t *Xh, int M, float *Y, int n0, int n1);
    void (*to_f16)(const float *x, int n, uint16_t *out); /* round to nearest f16, clamped to +-65504; n % 8 == 0 */
    /* Subsampling front convolutions (model.c), any C. Each output is accumulated as b, then + w * x for the taps in
     * (kh, kw) order, skipping taps outside the input, with the platform's contraction (fused on arm64, mul then add
     * on x86, where the library is built without FMA), so every table gives the result model.c always gave.
     * conv0: Conv2d(1 -> C, 3x3, stride 2, pad 1) + ReLU, output time row t: o[f][c] for f < (F0 - 1) / 2 + 1, from
     *   mel[T][F0]; w[kh * 3 + kw][c].
     * dw3x3s2: depthwise 3x3, stride 2, pad 1 (frequency), one output row o[Fo][C] from the three input rows
     *   in[kh][Fi][C] (kh = 0..2, contiguous); w[kh * 3 + kw][c]. */
    void (*conv0)(const float *mel, int T, int F0, int t, int C, const float *w, const float *b, float *o);
    void (*dw3x3s2)(const float *in, int Fi, int Fo, int C, const float *w, const float *b, float *o);
    /* Per-channel int8 GEMM with unsigned activations Xu = Xq + 128 (bytes Xq ^ 0x80) and W->wsum set; NULL in tables
     * without it (all but AVX-VNNI). Same results as gemm_q8 bit for bit (exact integer part, same epilogue). */
    void (*gemm_q8u)(const mat_t *W, const float *bias, const uint8_t *Xu, const float *xs, int M, float *Y, int n0, int n1);
    /* int4 -> per-channel int8 at load, one row (model.c q4_to_per_channel): p = K/2 packed bytes (low nibble first),
     * sg = the K/G group scales (G % 16 == 0). With amax = max_g max|q| * |sg[g]| and inv = 127 / amax (0 if amax is
     * 0): q[k] = clamp(round_half_even((q4[k] * sg[g]) * inv), +-127). Returns amax (row scale = amax / 127). */
    float (*q4_row)(const uint8_t *p, const float *sg, int K, int G, int8_t *q);
    /* quantize_rows, storing xq ^ 0x80 (the unsigned x + 128 that gemm_q8u reads) in the same pass */
    void (*quantize_rows_u8)(const float *X, int M, int K, int8_t *xq, float *xs);
    /* TDT prediction LSTM cell on the table's exp (TSTT_FLAG_FAST_LSTM; model.c uses libm expf / tanhf otherwise):
     * gates [4H] (i, f, g, o) -> c, h [H] updated in place */
    void (*lstm_cell)(const float *gates, float *c, float *h, int H);
    /* cohere_v2 (format version 3): RMSNorm over M rows of D — out[m][k] = x[m][k] * rsqrt(mean(x[m]^2) + eps) * g[k].
     * g is required (gain-only norms), eps is a parameter. D % 4 == 0. Same four-accumulator order as layernorm. */
    void (*rmsnorm)(const float *x, int M, int D, const float *g, float eps, float *out);
    /* cohere_v2: out[t][c] = silu(x[t][c]) * x[t][d + c], c < d — the fused gate||up halves of one GEMM output. */
    void (*swiglu)(const float *x, int T, int d, float *out);
    /* cohere_v2: NEOX RoPE over [M][H*hd] rows; cos/sin [M][hd] with the cat(freqs,freqs) duplication. out may
     * alias x (each (j, j+hd/2) pair is read before it is written). Scalar in every table (not compute-bound). */
    void (*rope)(const float *x, int M, int H, int hd, const float *cos, const float *sin, float *out);
} tstt_kernels;

extern const tstt_kernels tstt_kernels_default; /* single-ISA builds */
const tstt_kernels *tstt_pick_kernels(int flags); /* dispatch.c; flags = TSTT_FLAG_* from tstt.h */
int tstt_kernel_tables(const tstt_kernels **out, int cap); /* all tables this CPU can run (tests) */

/* Thread pool (threads.c). tstt_pool_new(n) starts n-1 workers (the caller is thread 0); NULL when n < 2 or threads
 * are compiled out (TSTT_NO_THREADS, WASM). tstt_pool_run calls fn(arg, task, thread) for every task in [0, ntasks),
 * thread in [0, size); with a NULL pool it runs them in order on the caller. */
typedef struct tstt_pool tstt_pool;
tstt_pool *tstt_pool_new(int n);
void tstt_pool_free(tstt_pool *p);
int tstt_pool_size(const tstt_pool *p);
void tstt_pool_run(tstt_pool *p, int ntasks, void (*fn)(void *arg, int task, int thread), void *arg);

/* Execution context: kernel table, optional pool, activation quantization scratch. A context is used by one thread
 * at a time; parallel tasks get their own context with pool = NULL (no nested parallelism). */
typedef struct {
    const tstt_kernels *k;
    tstt_pool *pool;
    qbuf_t qb;
    qbuf_t qa; /* activations quantized ahead of their GEMM (tstt_quantize / tstt_gemm_silu_quant callers) */
    int err;   /* set on out of memory */
} tstt_ctx;
int tstt_qbuf_reserve(qbuf_t *qb, int M, int K); /* 0 or -1 (out of memory) */
void tstt_row_sums(const int8_t *q, int N, int K, int32_t *out); /* out[n] = sum_k q[n][k] (mat_t.wsum) */
void tstt_qbuf_free(qbuf_t *qb);

/* Y = X W^T + bias through the kernel table (quantizes X for int8 weights; Accelerate for f32 when enabled). With a
 * pool, large GEMMs are split along N into 16-column blocks; the result is the same for any thread count. */
const char *tstt_gemm_backend(void); /* "" or " f32-gemm=accelerate" */
int tstt_gemm(tstt_ctx *c, const mat_t *W, const float *bias, const float *X, int M, float *Y);
/* tstt_gemm with options: xq = X already quantized (int8 W; in the format tstt_gemm_u8 says), and acc: acc += Y after
 * each column block (the residual add; same per-element x + y as the add kernel) */
int tstt_gemm_ex(tstt_ctx *c, const mat_t *W, const float *bias, const float *X, const qbuf_t *xq, int M, float *Y, float *acc);
int tstt_gemm_q8(const mat_t *W);                     /* int8 weights (no f32 / f16 copy) */
int tstt_gemm_u8(const tstt_ctx *c, const mat_t *W);  /* tstt_gemm runs W on unsigned activations (gemm_q8u) */
int tstt_quantize(tstt_ctx *c, const float *X, int M, int K, int u8, qbuf_t *qb); /* rows of X -> qb, in parallel */
/* several GEMMs of the same X, quantized once and run as one parallel job (n <= 4) */
int tstt_gemm_multi(tstt_ctx *c, int n, const mat_t *const *W, const float *const *bias, const float *X, int M, float *const *Y);
/* out = quantize(silu(X W^T + b)) per row (u8out: as x + 128), strip by strip of `rows` rows in strip[thread]
 * (rows x W->N floats each); W int8. Same values as tstt_gemm + silu + quantize. */
int tstt_gemm_silu_quant(tstt_ctx *c, const mat_t *W, const float *bias, const float *X, int M, int u8out, qbuf_t *out,
                         float *const *strip, int rows);
/* Split [0, n) into pieces of at least `grain` (a multiple of `align`) and run fn over them in parallel. */
void tstt_parallel_for(tstt_pool *p, int n, int align, int grain, void (*fn)(void *arg, int i0, int i1), void *arg);

/* front-end */
#define TSTT_MEL_SCRATCH_FLOATS 1281 /* 512 (frame) + 257 (power) + 256 (re) + 256 (im) */
#define TSTT_MAX_MEL 128 /* front-end bins the engine can run: 80 (parakeet-tdt_ctc-110m) or 128 (0.6B v2) */
int tstt_mel_frames(int L); /* number of mel frames for L samples (0 if L < 2) */
/* nmel is the model's bin count (hparams[5]); mel is [frames][nmel]. */
int tstt_mel(const float *window, const float *fb, const float *audio, int L, int nmel, float *mel, int pad_reflect);
void tstt_mel_range(const float *window, const float *fb, const float *audio, int L, int nmel, int t0, int t1, float *mel,
                     int pad_reflect);
/* Same as tstt_mel_range, using caller-provided scratch (TSTT_MEL_SCRATCH_FLOATS floats) to keep C stack < 512 B. */
/* Log-mel of frames [t0, t1) into mel [T][nmel] (rows t0..t1-1), before normalization. Frames are independent, so
 * the caller may compute ranges in parallel. scr: TSTT_MEL_SCRATCH_FLOATS floats (keeps C stack < 512 B for MCUs).
 * pad_reflect != 0: torch.stft center=True reflect padding (NeMo default, parakeet); 0: constant (zero) padding
 * (cohere_v2). Interior frames are identical in both modes; only the ~4 edge frames differ. */
void tstt_mel_range_s(const float *window, const float *fb, const float *audio, int L, int nmel, int t0, int t1, float *mel,
                      float *scr, int pad_reflect);
void tstt_mel_normalize(float *mel, int T, int nmel);
void tstt_frontend_init(void);

/* Tensor directory entry of the on-disk format (the loader in model.c writes and validates these). */
#pragma pack(push, 1)
typedef struct {
    char name[64];
    uint32_t dtype, ndim, shape[4], group, pad;
    uint64_t offset, nbytes, scale_offset, scale_nbytes;
} tdir_t;
#pragma pack(pop)
typedef char tdir_size_check[sizeof(tdir_t) == 128 ? 1 : -1];

/* ------------------------------------------------------------------ model / session types
 * Shared by model.c (loader / parakeet path) and aed.c (cohere_v2 path); the public API keeps them opaque. */
#define MAXL 32      /* max layers */
#define MAX_KSZ 255  /* max depthwise kernel size */
#define MAX_DUR 16   /* TDT: max number of duration outputs */
enum { SUB_STRIDING = 0, SUB_DW_STRIDING = 1 }; /* hparams[13]: subsampling type */
enum { VER_CTC = 1, VER_TDT = 2, VER_AED = 3, VER_AED_PACKED = 4 }; /* file version: CTC parakeet, hybrid TDT,
    cohere_v2 AED as first ported (v3, superseded: separate gate/up + runtime 0.5) and cohere_v2 rev 4 (packed
    gate||up FFNs, 0.5 folded at convert time; the only cohere layout the engine loads) */

typedef struct { const float *g, *b; } ln_t;
typedef struct { mat_t w; const float *b; } lin_t;
typedef struct {
    ln_t ffn_ln[2], att_ln, conv_ln, out_ln;
    lin_t ffn1[2], ffn2[2], q, k, v, o, pw1, pw2;
    mat_t pos;
    const float *u, *vb, *dw_w, *dw_b;
} layer_t;

/* cohere_v2 (format version 4) encoder block: RMSNorm gains (no beta), SwiGLU macaron FFNs, RoPE attention with
 * per-head q/k norm gains, BN-folded depthwise conv. See docs/COHERE-TSTT-FORMAT.md. */
typedef struct {
    const float *nff1, *natt, *nconv, *nff2; /* RMSNorm gains [d] */
    lin_t gu1, down1, gu2, down2; /* SwiGLU FFNs: packed gate||up [2*dff][d] (+ stacked bias), down [d][dff]
                                      with the macaron 0.5 folded into its weights/bias (fold 3) */
    lin_t q, k, v, o;       /* o biased; q pre-scaled by 1/sqrt(hd) at convert time */
    const float *qn, *kn;   /* per-head q/k norm gains [hd] */
    lin_t pw1, pw2;
    const float *dww, *dwb; /* depthwise conv, BN folded at convert time: [ksz][d] + [d] */
} clayer_t;

/* cohere_v2 decoder block: pre-RMSNorm GQA self-attention (RoPE), full-MHA cross-attention (no RoPE),
 * SwiGLU MLP. All projections bias-free. */
typedef struct {
    const float *ns, *nc, *nf;          /* pre-norm gains [D] */
    lin_t sq, sk, sv, so;              /* GQA: q [H*hd][D], k/v [Hkv*hd][D], o [D][H*hd] */
    const float *sqn, *skn;             /* per-head q/k norm gains [hd] */
    lin_t cq, ck, cv, co;              /* cross-attn over enc_dec_proj output */
    const float *cqn, *ckn;
    lin_t fgu, fd;                   /* SwiGLU FFN: packed gate||up [2*dec_d_ff][D] + down [D][dec_d_ff] (rev 4) */
} cdec_t;

struct tstt_model {
    /* hparams */
    int n_layers, d, H, dff, ksz, n_vocab, nmel; /* nmel: front-end bins, hparams[5] */
    int sub_type, C; /* subsampling: SUB_STRIDING (C == d) or SUB_DW_STRIDING; C = subsampling conv channels */
    int pad_reflect; /* front-end edge padding: 1 reflect (NeMo default, parakeet), 0 constant zeros (cohere_v2) */
    int sub_silu;    /* subsampling stage activation: 0 ReLU (parakeet), 1 SiLU (cohere_v2) */
    /* cohere_v2 (version 3). Everything except the front-end / subsampling tensors above. */
    int aed;
    int version;
    clayer_t CL[MAXL];
    cdec_t CD[8];
    int dl, D, dH, dHkv, dhd, ddff, dmaxpos; /* decoder: layers, d_model, heads, kv heads, head_dim, d_ff, max pos */
    int enc_hd, enc_maxpos;
    float dec_eps, enc_eps, dec_theta, enc_theta;
    mat_t dec_embed;              /* tied LM head [vocab][D], no bias */
    const float *enc_final, *dec_final; /* final RMSNorm gains [d] / [D] */
    lin_t encdec;                 /* encoder->decoder projection [D][d], no bias */
    int start_id, eos_id, pad_id, gen_max;
    int n_prompt_pre, prompt_pre[16];
    int n_styles, style_id[4], def_style, style_sel; char style_name[4][16];
    int n_langs, lang_id[16], auto_lang, lang_sel; char lang_code[16][8];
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
    /* Optional second prediction LSTM layer (NeMo pred_rnn_layers = 2, e.g. parakeet-tdt-0.6b-v2). Present iff the
     * file has tdt.l2.whh.w; t_layers is 1 or 2 and old files keep decoding exactly as before. */
    int t_layers;
    mat_t t_whh2, t_l2w;
    const float *t_l2b;
    lin_t t_pred, t_enc, t_out; /* joint: [J][H], [J][d], [V+1+n_dur][J] */
    /* default session state for tstt_transcribe() / tstt_set_threads(); immutable model can also be shared by
     * multiple independent tstt_state instances concurrently */
    struct tstt_state *def;
#ifndef TSTT_NO_STDIO
    char dump_dir[512];
    char info[384];
#endif
};

struct tstt_state {
    const struct tstt_model *m;
    /* execution: main context (pool when threads > 1) and one pool-less context per thread for attention tasks */
    tstt_ctx ctx;
    tstt_ctx *tctx;
    int nthreads;
    int err; /* per-call error flag (allocation failure) */
    /* Position-row cache (int8 attention). Built by the first utterance longer than pc_T (up to POS_CACHE_BYTES). */
    int pc_T;
    size_t pc_bytes;
    int8_t *pc_q;
    float *pc_s;
    int32_t *pc_sum;
    uint8_t *arena; /* per-utterance work memory, kept between calls (or caller-provided when arena_ext != 0) */
    size_t arena_cap;
    int arena_ext;
};

/* aed.c: the cohere_v2 (format version 4) encoder-decoder path. Dispatched from tstt_transcribe_state. */
int tstt_cohere_state(const struct tstt_model *m, struct tstt_state *st, const float *audio, int n_samples, char *out, size_t out_cap);

#endif
