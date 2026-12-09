# .tstt version 4 — cohere_v2 (Cohere Transcribe 2) layout contract

Shared contract between `tools/convert_cohere.py` (writer) and the engine
loader (reader). Any change here is a coordinated change.

The header stays 76 bytes ('TSTT', version 4, n_tensors, hparams[16]); old
readers reject version 4 at the existing version check. hparams keep their
v1/v2 slot meanings where applicable:

Version 4 packs each SwiGLU gate||up pair into ONE [2*dff][d] GEMM — stacked
rows, stacked biases, in the encoder FFNs and the decoder MLP alike — and
folds the macaron 0.5 into the down weights/bias. So the engine runs half
the FFN GEMMs, its packed-layout `swiglu` kernel, and the fused-residual GEMM
epilogue (`acc`) that parakeet's FFN always used. Both changes are exact: the
packed GEMM consumes the same quantized X against the same row weights, and
halving every row of a per-channel-int8 matrix halves the row scales while
the int8 codes stay put.

Superseded: version 3 (the port's first cut — separate `.gate`/`.up` tensors,
a runtime `x += 0.5*out` pass) is not loaded; the tensor map is incompatible
and the loader fails with "superseded; reconvert". v1/v2 (parakeet) files are
unaffected.

    [0] enc_n_layers (24)      [8]  WIN 400 (validated)
    [1] enc_d_model (768)       [9]  n_vocab (16384)
    [2] enc_n_heads (8)         [10] n_vocab (duplicate, v1 compat)
    [3] enc_d_ff (2304)        [11] sub channels C (256)
    [4] conv kernel ksz (9)     [12] 0 (fold-ln flag unused; 0)
    [5] nmel (128)              [13] subsampling type (1 = dw_striding x8)
    [6] NFFT 512 (validated)    [14] 0 (no TDT)
    [7] HOP 160 (validated)     [15] 0 (no TDT)

Everything decoder- and prompt-specific lives in the `aed.cfg` bytes tensor
(like `tdt.cfg`), parsed defensively with bounds checks:

    u8  version = 1
    u32 dec_n_layers (4), dec_d_model (1024), dec_n_heads (8),
        dec_n_kv_heads (4), dec_head_dim (128), dec_d_ff (3072)
    f32 dec_rms_eps (2.4414062e-10), dec_rope_theta (10000)
    u32 dec_max_pos (4096)
    u32 enc_head_dim (96), f32 enc_rms_eps, f32 enc_rope_theta,
        u32 enc_max_pos (5000)
    u32 vocab_size, start_token_id, eos_id, pad_id, gen_max_length (512)
    u8  pad_reflect (0: constant zero padding; parakeet files would say 1)
    u8  n_prompt_prefix, then n_prompt_prefix x u32 id
        (the prefix tokens fed before the style token)
    u8  n_styles; for each: u8 name_len, name bytes, u32 token id
        (style = transcript style: verbatim / clean)
    u8  n_languages; for each: u8 code_len, code bytes, u32 token id
    u32 auto_language_id
    u8  default_style_index (into the styles list)

Prompt construction (matches the reference processor): prefix ids, then the
style token, then the language token (explicit `-l` code or auto). Decoding:
greedy argmax from `start_token_id`, stop at eos or gen_max_length tokens
(prompt included).

## Tensors

Names follow the existing file's conventions (`l{i}.`, `sub.`, `fe.`).
Dtypes: f32 for norms/biases/frontend; GEMM matrices quantizable to i8
(`--quant q8`, per-channel) exactly like tools/convert.py. Layouts follow
tools/convert.py: Linear [out][in] row-major; depthwise convs [k][c]
(BatchNorm pre-folded into dw); conv0 [9][C].

Frontend (from the GGUF's `frontend.*`, which the reference converter
computed as the feature extractor does — do not recompute):
    fe.window        [400] f32              (symmetric Hann)
    fe.fb            [128][257] f32         (slaney filterbank)

Subsampling (GGUF enc.pre_encode.conv.{0,2,3,5,6}, out):
    sub.conv0.w [9*C] / .b [C]
    sub.dw2.w [9*C] / .b,  sub.pw2.w [C][C] / .b      (stage 1)
    sub.dw3.w [9*C] / .b,  sub.pw3.w [C][C] / .b      (stage 2)
    sub.out.w [d][Fq*C] / .b   — NeMo's (c,f') flatten permuted to [f'][c]
                                 (reshape(d, C, Fq).transpose(0,2,1).reshape(d, Fq*C));
                                 NO xscale fold (the reference has none)

Encoder block i (GGUF enc.blocks.N):
    l{i}.norm_ff1.w [d]                       RMSNorm gains
    l{i}.ff1.gu.w/.b [2dff][d]                packed gate||up (gate rows above
                                              up rows): one GEMM feeds the
                                              table's swiglu kernel
    l{i}.ff1.down.w/.b [d][dff]               the macaron 0.5 folded into rows
                                              and bias — the down GEMM adds its
                                              branch straight into the residual
    l{i}.norm_attn.w [d]
    l{i}.attn.q.w [d][d], .k.w, .v.w          (no bias)
    l{i}.attn.o.w/.b [d][d]                   (biased output proj)
    l{i}.attn.qn.w [hd=96], l{i}.attn.kn.w [96]   per-head q/k norm gains
    l{i}.norm_conv.w [d]
    l{i}.conv.pw1.w/.b [2d][d]
    l{i}.conv.dw.w [9][d], .b [d]             BatchNorm folded at convert time
    l{i}.conv.pw2.w/.b [d][d]
    l{i}.norm_ff2.w [d]
    l{i}.ff2.gu/.down like ff1
    (NO per-block output norm — cohere_v2 blocks end at ff2)

    l{i}.attn q weights are stored WITHOUT the 1/sqrt(hd) attention scale:
    the engine folds it like parakeet's converter does (exact fp32 multiply
    into q.w rows) — recorded here so converter and engine never double-fold.
    Actually: the reference applies the scale inside softmax, and the fold is
    exact either way, so the converter folds 1/sqrt(96) into l{i}.attn.q.w.

Encoder tail:
    enc.final.w [d]                           final RMSNorm
    encdec.w [dec_d_model][d]                 encoder->decoder projection, no bias

Decoder block i (GGUF dec.blocks.N; D = dec_d_model, Hkv = dec_n_kv_heads):
    d{i}.ns.w [D]                             self-attn pre-norm
    d{i}.sq.w [H*hd][D], d{i}.sk.w [Hkv*hd][D], d{i}.sv.w [Hkv*hd][D],
    d{i}.so.w [D][H*hd]                       GQA projections, no bias
    d{i}.sqn.w [hd], d{i}.skn.w [hd]          per-head q/k norm gains
    d{i}.nc.w [D]                             cross-attn pre-norm
    d{i}.cq.w [H*hd][D], d{i}.ck.w [H*hd][D], d{i}.cv.w [H*hd][D],
    d{i}.co.w [D][H*hd]                       cross is full MHA over enc frames
    d{i}.cqn.w [hd], d{i}.ckn.w [hd]
    d{i}.nf.w [D]                             FFN pre-norm
    d{i}.fgu.w [2*dec_d_ff][D]                SwiGLU gate||up packed (no bias),
                                              like the encoder's ffN.gu
    d{i}.fd.w [D][dec_d_ff]
    dec.final.w [D]
    dec.embed.w [vocab_size][D]                tied LM head, no bias

Tokenizer:
    vocab   bytes, n_vocab NUL-separated pieces; control/style/language
            tokens are stored as EMPTY pieces so the text decode of a stray
            one is nothing; byte-fallback pieces <0xNN> kept verbatim
    aed.cfg bytes, as above

Dropped from the GGUF on purpose: ts.* (word-timestamp heads), conv BN raw
stats (folded), tokenizer.ggml.merges / precompiled_charsmap (the encode
path is only needed for forced alignment, out of scope), the CTC label map.

## GGUF tensor name source map (handy-computer cohere_v2 GGUF)

    enc.pre_encode.conv.0.weight             -> sub.conv0.w   (reshape(C,9).T)
    enc.pre_encode.conv.{2,5}.weight         -> sub.dw{2,3}.w (reshape(C,9).T)
    enc.pre_encode.conv.{3,6}.weight         -> sub.pw{2,3}.w (reshape(C,C))
    enc.pre_encode.out.weight                -> sub.out.w     (permute above)
    enc.blocks.N.norm_{ff1,attn,conv,ff2}.weight -> l{i}.norm_*.w
    enc.blocks.N.ff{1,2}.{gate,up}_proj.{weight,bias} -> l{i}.ff*.gu.{w,b}
                                              (vstack: gate rows above up rows)
    enc.blocks.N.ff{1,2}.down_proj.{weight,bias} -> l{i}.ff*.down.{w,b}, x0.5
    enc.blocks.N.attn.linear_{q,k,v}.weight  -> l{i}.attn.{q,k,v}.w
    enc.blocks.N.attn.linear_out.{weight,bias} -> l{i}.attn.o.{w,b}
    enc.blocks.N.attn.{q,k}_norm.weight      -> l{i}.attn.{q,k}n.w
    enc.blocks.N.conv.pointwise1.{weight,bias} -> l{i}.conv.pw1.{w,b}
    enc.blocks.N.conv.depthwise.{weight,bias} -> BN-fold -> l{i}.conv.dw.{w,b}
    enc.blocks.N.conv.bn.{weight,bias,running_mean,running_var} -> folded
    enc.blocks.N.conv.pointwise2.{weight,bias} -> l{i}.conv.pw2.{w,b}
    enc.final_norm.weight                    -> enc.final.w
    enc_dec_proj.weight                      -> encdec.w
    dec.embed.token.weight                   -> dec.embed.w
    dec.blocks.N.norm_{self,cross,ff}.weight  -> d{i}.{ns,nc,nf}.w
    dec.blocks.N.self_attn.{q,k,v,out}.weight -> d{i}.{sq,sk,sv,so}.w
    dec.blocks.N.self_attn.{q,k}_norm.weight  -> d{i}.{sq,sk}n.w
    dec.blocks.N.cross_attn.{q,k,v,out}.weight -> d{i}.{cq,ck,cv,co}.w
    dec.blocks.N.cross_attn.{q,k}_norm.weight -> d{i}.{cq,ck}n.w
    dec.blocks.N.ffn.{gate,up}_proj.weight -> d{i}.fgu.w (vstack)
    dec.blocks.N.ffn.down_proj.weight -> d{i}.fd.w
    dec.final_norm.weight                    -> dec.final.w
    frontend.mel_filterbank                  -> fe.fb
    frontend.window                          -> fe.window

KV source (all under stt.cohere_v2.* / stt.frontend.*): the scalars listed
in aed.cfg above, plus prompt.prefix_token_ids, prompt.transcript_style{s,
_token_ids} (pair up by index), prompt.language{s, _token_ids}, prompt.
auto_language_token_id, prompt.default_transcript_style (resolve to an
index), decoder_start_token_id, eos/bos/pad ids (tokenizer.ggml.* or
generation KVs — read eos/bos/pad from stt.cohere_v2 if present, else
tokenizer.ggml.{eos,bos,pad}_token_id).
