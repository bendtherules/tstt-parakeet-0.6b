---
model: glm-5.3
---

# Port: Cohere Transcribe 2 Nano → tstt (branch `cohere-nano-port`)

Goal: run cohere-transcribe-2.0-nano (450M, Apache-2.0) on tstt's int8 engine,
correctness first, then **mobile inference speed** as the success metric.

Status: planned. Branch `cohere-nano-port` off `main` (`71538ad`).

## Source of truth

- Reference implementation: transcribe.cpp `src/arch/cohere_v2/` (validated
  bit-close against the transformers reference on LibriSpeech test-clean;
  its CPU path is the parity baseline).
- Weights: `handy-computer/cohere-transcribe-2.0-nano-BF16.gguf` (942 MB,
  exact BF16 tensors, precomputed slaney filterbank + window, prompt tables,
  tokenizer). Converting from the GGUF avoids re-deriving the filterbank and
  prompt contract; `stt.cohere_v2.*` KVs are the config.
- Q8_0 GGUF already downloaded at `/tmp/opencode/cohere-cpu/` for A/B speed
  comparison on identical clips.

## Architecture (measured from the GGUF KVs)

Encoder — FastConformer-style, 24 layers, d=768, 8 heads × 96:
- RMSNorm everywhere (eps 2.44e-10 = 1/4096), macaron SwiGLU FFNs
  (d_ff 2304, biased gate/up/down, residual scale 0.5)
- attention: no QKV bias, **per-head q/k RMSNorm**, NEOX RoPE
  (theta 10000, max_pos 5000), biased output projection
- conv module: pw1 [d→2d] biased → **sigmoid-GLU** → depthwise k=9 →
  BatchNorm(eps 1e-5) → silu → pw2 (same shape as tstt's parakeet conv)
- subsampling: tstt's exact `dw_striding` ×8 (conv0 + 2×[dw3x3 s2, pw]),
  C=256, **silu** activations (tstt uses ReLU — delta)
- final RMSNorm → enc_dec_proj [768→1024], no bias

Decoder — 4 layers, D=1024, pre-RMSNorm transformer:
- self-attn: **GQA 8 heads / 4 kv-heads**, head_dim 128, per-head q/k norm,
  NEOX RoPE (theta 10000, max_pos 4096), no bias
- cross-attn: full MHA (8 heads) over enc_dec_proj output, per-head q/k norm,
  **no RoPE**; cross K/V computed once per utterance
- MLP: SwiGLU d_ff 3072, no bias; final RMSNorm; **tied LM head**
  (dec_embed [1024, 16384] — f32 = 67 MB, int8 = 17 MB)
- decoding: greedy argmax, `decoder_start_token_id` 13764, max 512 tokens
  (prompt included); prompt = 5 prefix ids + style id (verbatim|clean) +
  language id (auto = 21); decode: ▁→space (tstt's `put_piece` rule),
  byte-fallback pieces `<0xNN>`, skip specials

Frontend: 128 mel bins (tstt max), n_fft 512, hop 160, win 400, hann,
slaney scale+norm, per_feature normalize, f_min 0, f_max 8000, dither 0,
pre_emphasis 0.97, **pad_mode constant** (tstt: verify — parakeet is reflect).

Chunking: reference = 35 s max clip, 5 s overlap, 1600-sample energy window.
v1 reuses tstt's energy-dip chunker at 35 s (no overlap) — the untalk app
segments per utterance anyway; deviation noted, port the reference chunker
only if parity on long clips demands it.

**Out of scope v1** (decided): the two word-timestamp heads
(`ts.ctc` on enc layer 8, `ts.boundary` on layer 18) and forced alignment —
untalk needs text only; heads' tensors are simply not written.
Also out: batched multi-stream decode, `clean`-mode re-tokenization,
language auto-detection quality (the auto token id is supported, its
reliability on <4 s audio is upstream's problem), untalk app integration,
upstream PRs.

## What exists in tstt vs what is new

Reused as-is: `mat_t` GEMM path (f32/f16/int8 + bias, VNNI wsum trick),
activation quantization, `dwconv`+BN-fused conv module, `dw3x3s2`/`conv0`
subsampling kernels, `softmax_add` (the causal/padding mask is an additive
bias → same kernel), thread pool + `parallel_for`, mmap loader + arena,
`put_piece` SP decode, energy chunker, `.tstt` tensor directory (names are
free-form, dtype/shape/group validated generically).

New kernels (all 4 tables: scalar, AVX2, VNNI, arm64 sdot/fp16 + WASM):
1. `rmsnorm(x, M, D, gain, eps)` — no mean subtraction, no beta
2. `swiglu(x, T, d_ff)` — `silu(x[0:d]) * x[d:2d]` (encoder FFN + decoder MLP)
3. `rope(x, M, hd, cos, sin)` — NEOX rotate-half; tables built at load
4. fused per-head `qknorm_rope` wrapper in model code (rmsnorm over dk per
   (t,head) slice + rope) — avoids two extra passes over Q/K

New engine code:
- `src/aed.c`: decoder forward — cross-KV projection (once per utterance),
  prompt pass (M = n_prompt rows through the existing GEMMs), then 1-token
  steps with self/cross KV caches (f32 caches first, int8 later if it pays)
- encoder block: new order/norms (RMSNorm, SwiGLU FFN, RoPE attention with
  no `linear_pos`/u/v) — a `layer2_t` selected by arch
- subsampling: silu instead of ReLU (flag by arch)
- frontend: `pad_mode` flag (constant vs reflect) if parakeet differs;
  pre_emphasis already in NeMo-style featurizers — verify frontend.c
- generation loop: greedy, eos, 512-token cap, byte-fallback `put_piece`

Format: **version 3** (old readers reject by the existing version check —
verified `hdr[0] != 1 && hdr[0] != 2`). Same 76-byte header, hparams carry
the encoder side (L, d, H, dff, ksz, nmel, fft/hop/win, n_vocab, C,
sub_type); hp[14]/hp[15] = 0 (no TDT). **Version 3 files carry no CTC
matrix**: the loader branches on version — v1/v2 keep requiring
`dec.w`/`dec.b` unchanged, v3 requires `vocab` + `aed.cfg` + the AED
tensors instead (the CTC `dec` LIN load is skipped, TDT likewise). All
decoder + prompt + tokenizer
constants in one `aed.cfg` bytes blob (like `tdt.cfg`): version, dec
layers/heads/kv-heads/D/d_ff/head_dim, rms_eps (f32), rope_theta (f32),
dec_max_pos, start/eos/pad ids, gen_max_length, prompt prefix ids,
style ids + names, language ids + codes, no_space flags, pad_mode byte.

Converter `tools/convert_cohere.py` (python, `gguf` package):
BF16 GGUF → `.tstt` v3. `--quant f32|f16|q8` (q8 = house style, every GEMM
matrix per-channel int8; tied head and QKV included), `--keep-f32` for A/B.
Asserts the frontend KVs equal tstt's constants (512/160/400/per_feature,
128 bins) and fails loudly otherwise. Drops `ts.*`, writes empty control
pieces into the vocab so they decode as nothing.

## Phases and gates

0. **Frontend audit** — read `src/frontend.c` against the fe KVs
   (pad_mode, pre_emphasis, slaney norm). Gate: mel bytes bit-close to
   transcribe.cpp's `enc.mel.in` dump on a test clip.
1. **Kernels** — rmsnorm, swiglu, rope in all tables + tests alongside
   the existing kernel tests. Gate: unit tests vs f64 reference.
2. **Converter + format v3** — f32 file first; loader accepts v3, loads
   encoder + decoder tensors, validates shapes. Gate: `tstt_info` prints
   the new arch; old files still load (version 1/2 regression).
3. **Encoder parity** — dump transcribe.cpp intermediates
   (`TRANSCRIBE_DUMP_DIR`: enc.block.N.out, enc.final) and tstt's
   (`--dump`), compare. Gate: max |Δ| ≤ ~1e-3 relative on the 10 s clip
   (f32 everywhere, before any int8).
4. **Decoder + generation parity** — transcripts vs transcribe.cpp **BF16**
   (download the 942 MB BF16 GGUF: the Q8_0 run is itself quantized, so a
   word diff against it conflates my bugs with its quant noise) on the 4
   private clips + `third_party/tstt/web/demo/dictation.m4a`.
   Gate: verbatim transcripts match modulo punctuation/casing
   (normalize + diff; expect ≥99% word agreement, fp order effects only).
5. **Quantization** — q8 all GEMM weights + int8 attention + int8 head.
   Gate: word-diff vs the f32 run ≈ 0 edits on all 4 clips; then RTF table
   vs transcribe.cpp Q8_0 on the same 12-core x86 (no VNNI — expect tstt
   to pull ahead here since its int8 path is not VNNI-dependent).
6. **ARM/mobile** — NDK build of the `build/tstt` CLI (aarch64), adb push,
   4 threads on the Edge 50 Pro vs transcribe.cpp built the same way.
   Gate: RTF target **≤ 0.10** (parakeet tstt phone baseline is 0.057;
   transcribe.cpp nano on the phone expected ~0.4-0.8). Measure RSS.

## Risks

- Frontend drift (pad_mode/pre_emphasis) → caught at Phase 0 before
  anything else is built.
- Subsample padding-frame semantics (T_full vs T_valid masking) → tstt
  computes only valid frames; Phase 3 dump comparison settles it.
- int8 on the tied 16k-vocab head could distort rare tokens → A/B with
  `--keep-f32 dec.embed` if the word-diff gate fails.
- GQA + RoPE + per-head norms in int8 attention: Q/K rows quantize like
  parakeet's keys did; the pos-row cache is simply unused (no `linear_pos`).
- Decoder KV in f32 first (correctness), int8 only if profiling shows the
  cache bandwidth matters at dictation lengths (it shouldn't: 4 layers,
  ≤512 positions, ≤ 8 MB).
- The model hallucinates on out-of-domain audio (Bengali template loops
  seen in testing) — inherent to the checkpoint, not the engine; noted in
  the eventual README.

## Bookkeeping

- Implementation commits land on `cohere-nano-port` only; `main` untouched
  until the port is judged done.
- untalk integration (AsrEngine row, downloader, R2 upload) is a separate
  later decision — nothing in the app changes on this branch.

## Phase results (measured)

- **Phase 0 (frontend):** max 2.5e-3 vs the reference mel dump on the 10 s clip, uniform across
  frames - rounding only. One flag added (`pad_mode` constant vs reflect), default unchanged.
- **Phase 3 (encoder parity, f32):** all 24 blocks, final norm max 7.6e-4 - fp-order noise.
- **Phase 4 (decoder + generation, f32 vs transcribe.cpp BF16, 4 private clips, --chunk-s 35):
  17 edits / 1,976 words = 0.86% disagreement (gate <1%); the 10 s clip is word-perfect. The
  residue is chunk-boundary policy (energy-dip cut vs the reference's 35 s + 5 s overlap), not
  engine error. Single-pass decode truncates at the 512-token cap: long audio REQUIRES chunking
  (the app segments per utterance anyway; CLI: --chunk-s 35).
- **Phase 5 (q8, per-channel int8 + int8 attention + int8 tied head): 2 edits / 1,977 words
  = 0.10% vs f32 (gate ~0); three clips bit-identical.
- **Phase 5 (speed, this 12-core EPYC, no AVX-VNNI):** tstt q8 RTF 0.061 @ 4 threads, 0.042 @
  12; transcribe.cpp Q8_0 0.089 @ 4, 0.044 @ 12. ~1.5x at phone-like thread counts.
- **Phase 6 (phone):** pending - aarch64 CLI built (build-android/tstt, dotprod+fp16 tables).

## Phase 8 — format rev 4: packed SwiGLU gate||up + folded macaron 0.5 (the honesty pass)

The v1 decoder kept two runtime leftovers parakeet never had: separate gate/up GEMMs read
by a **scalar** swiglu twin, and a runtime `x += 0.5*out` residual pass. Both turned out
to be convert-time problems, so format rev 4 removes them (contract: docs/
COHERE-TSTT-FORMAT.md):

- converter: `l{i}.ff{1,2}.gu.w/.b` = vstack(gate, up) as ONE [2*dff][d] GEMM with the
  biases stacked the same way; `d{i}.fgu.w` likewise for the decoder MLP; and the macaron
  0.5 folded into each FFN's down weights AND bias (fold 3 - exact through per-channel
  int8: halving a row halves its scale, so the int8 codes do not move).
- engine: half the FFN GEMMs, the table's packed-layout `swiglu` kernel (the same SIMD
  pointwise path the parakeet FFN uses), and the down GEMM folding its branch into the
  residual via gemm_ex's `acc` epilogue. Format v3 files are refused at load
  ("superseded; reconvert") - v3 lived one day, the tensor map is incompatible, and no
  released reader ever distinguished the two. v1/v2 parakeet files untouched.

Gates (q8, dispatched builds, this EPYC):
- transcripts v3-q8 engine vs v4-q8 engine: **byte-identical** on both gate clips
  (30 + 745 words, [tstt]-stripped) - so the Phase 4/5 parity gates carry over by
  transcript identity.
- v4 q8 vs v4 f32: 0 word differences on the same clips.
- test_kernels 7,455 checks / 0 failures (includes the pre-existing "avx2 f32 GEMM
  differs (rounding)" info); robustness suite ALL PASSED (loader corpus + mutations,
  threads bit-identity -t 1/2/3, serve, segmenter 21/21).
- dump chain: byte-identical through b0.ff1.norm; first divergence <= 1 ulp at the first
  packed-GEMM/swiglu site, compounding through int8 attention to ~1e-2 abs at block 23
  - the same fp-noise class the 0.86% reference gate was defined over. The scalar
  reference build cannot isolate this (its table-level rounding differs from the
  dispatched build on its own), so the origin is recorded as "packed path, lane-agnostic".

Speed, paired A/B on the Phase 5 clips (chunk 20 s where chunked):

| clip | threads | v3 RTF | v4 RTF | compute |
|---|---|---|---|---|
| 10 s single pass | 4 | 0.0724 | 0.0602 | 1.20x |
| 306 s | 4 | 0.0478 | 0.0439 | 1.09x |
| 306 s | 12 | 0.0216 | 0.0200 | 1.08x |

Ablation (same v4 file, fold de-fused into a separate add pass): SHORT 0.0650,
LONG 4t 0.0445, LONG 12t 0.0201 - **pack** is the short-utterance win (the scalar twin
was the per-utterance tax), the **fused residual** adds 5-7% on short audio and ~1%
amortized at long load.

Against Parakeet 0.6B (tstt, same box) nano now wins everywhere: short 0.0602 vs 0.0657,
306 s 0.0439 vs 0.0529 (4t), 0.0200 vs 0.0278 (12t).

Remaining ledger, deliberate and documented: decoder self-attention AV stays f32 scalar
over the growing cache (O(pos*hd) per step), `conv0_lin` scalar twin (~1%), the unfused
silu pass on the f32-weight pw2 path. Everything else about the cohere path is now
structurally the parakeet path - packed FFN, fused residual, SIMD pointwise.

## Porting notes for the next family (beyond docs/tstt-efficiency-notes)

- A dump-bisect harness (TRANSCRIBE_DUMP_DIR on the reference, --dump on tstt, numpy in the
  middle) found 8 real bugs in a day; the numpy reconstruction step is what separated engine
  bugs from parity-method noise every time.
- Per-head QK-norm makes the usual 1/sqrt(dk) fold into q weights INERT (scale-invariant):
  put the attention scale on the logits, once, in the engine.
- Cross-attention A rows must land at the padded stride of the V^T GEMM (K % 16 == 0) with the
  tail zeroed; a stride mismatch reads shifted windows for every row past 0.
- GQA: k/v projection rows are [M][Hkv*hd]; the q stride does not apply to them.
- The reference emits L+1 mel frames and zeros the last: reproduce that before subsampling.
