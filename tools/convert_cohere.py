#!/usr/bin/env python3
"""Convert the handy-computer cohere-transcribe-2.0-nano GGUF into a .tstt version-4 file.

  python3 tools/convert_cohere.py IN.gguf OUT.tstt [--quant f32|q8] [--keep-f32 substrs]

Source: the cohere_v2 GGUF (general.architecture "cohere_v2"), e.g.
cohere-transcribe-2.0-nano-BF16.gguf (942 MB). F32/BF16/F16 tensors convert exactly
(BF16 widened losslessly to f32); a quantized GGUF (Q8_0 etc.) also converts via
gguf.quants.dequantize and the source dtype mix is printed. The precomputed frontend
(filterbank + window), prompt tables and tokenizer are copied as-is; the config is read
from the stt.cohere_v2.*/stt.frontend.* KVs, with loud assertions on everything the
engine implements fixed (frontend constants, dims, bn eps).

The binding layout contract is docs/COHERE-TSTT-FORMAT.md: hparams slots, the aed.cfg
bytes, tensor names/shapes/dtypes, and the exact single-site folds done here:
  1. BatchNorm into the depthwise conv (bn eps from stt.cohere_v2.encoder.conv_bn_eps)
  2. 1/sqrt(head_dim) into the attn q weights (head_dim from
     stt.cohere_v2.encoder.head_dim); k/v/o untouched
  3. the macaron 0.5 into each FFN's down weights+bias (exact through per-channel int8:
     halving every row halves the row scales, so the int8 codes themselves do not change)
What distinguishes version 4 from the port's first cut (version 3): gate||up are ONE packed
[2*dff][d] GEMM -- stacked rows, stacked biases, encoder FFNs and decoder MLP alike -- so
the engine runs half the FFN GEMMs and its packed-layout swiglu kernel replaces the scalar
twin, and fold 3 moves the residual scale out of the runtime loop.
Everything else is a pure copy/reshape/permute. No per-block output norm exists
(cohere_v2 blocks end at ff2); ts.* (word timestamps) and the CTC label map are dropped.

File layout (little endian, shared mechanics with tools/convert.py, every blob
64-byte aligned so the engine can mmap and use it in place):
  header   : 'TSTT' u32 version=4, u32 n_tensors, u32 hparams[16]                (76 bytes)
  directory: n x { char name[64]; u32 dtype; u32 ndim; u32 shape[4]; u32 group; u32 pad;
              u64 offset; u64 nbytes; u64 scale_offset; u64 scale_nbytes }        (128 bytes)
dtype 0 = f32; 1 = i8 (row-major [N][K], per-channel: group == K, f32 scale blob [N][1]);
       3 = raw bytes (vocab: NUL-separated pieces; aed.cfg: the decoder/prompt config).
hparams[16] (engine-validated slots in parens): [0] enc_n_layers 24, [1] enc_d_model 768,
[2] enc_n_heads 8, [3] enc_d_ff 2304, [4] conv ksz 9, [5] nmel 128, [6] NFFT 512 (validated),
[7] HOP 160 (validated), [8] WIN 400 (validated), [9] n_vocab 16384, [10] n_vocab (v1 compat),
[11] sub channels C 256, [12] 0 (fold-ln unused), [13] 1 (dw_striding x8), [14] [15] 0 (no TDT).

GGUF numpy layout (verified on the BF16/Q8_0 GGUF): reader.tensors is a LIST; each
tensor's .data is a numpy view in torch layout, i.e. ggml ne reversed -- a 2-D Linear
weight stored [out][in] appears as (out, in): enc.blocks.0.attn.linear_q.weight
(768, 768), enc.blocks.0.ff1.gate_proj.weight (2304, 768), dec.embed.token.weight
(16384, 1024), frontend.mel_filterbank (128, 257). Non-f32 data arrives as uint8 in
"byte shape" (last dim scaled by type_size/block_size) and is widened/dequantized here.
"""
import argparse, math, os, struct
from collections import Counter

import numpy as np
import gguf
from gguf.constants import TokenType as _TokenType
from gguf.quants import dequantize as _gguf_dequantize

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("gguf", help="input cohere_v2 .gguf (BF16 recommended; F32/F16/Q8_0 also work)")
ap.add_argument("out", help="output .tstt version-3 file")
ap.add_argument("--quant", choices=["f32", "q8"], default="f32",
                help="q8 stores every GEMM matrix (doc's quantizable list) as per-channel int8")
ap.add_argument("--keep-f32", default="", help="comma-separated name substrings to keep in f32")
args = ap.parse_args()
keep = [s for s in args.keep_f32.split(",") if s]

reader = gguf.GGUFReader(args.gguf)
TENSORS = {t.name: t for t in reader.tensors}  # reader.tensors is a list, not a dict


# ------------------------------------------------------------------ KV access
def kv(name):
    """Scalar KV `name` -> python value; a missing key is a hard error (fail loudly)."""
    f = reader.fields.get(name)
    assert f is not None, f"GGUF is missing KV {name}"
    return f.contents()


def kv_list(name):
    """Array KV `name` -> python list (strings decoded); fails loudly if missing."""
    f = reader.fields.get(name)
    assert f is not None, f"GGUF is missing KV {name}"
    v = f.contents()
    assert isinstance(v, list), f"KV {name} is not an array"
    return v


# ------------------------------------------------------------------ config guards
assert kv("general.architecture") == "cohere_v2", f"not a cohere_v2 GGUF: {kv('general.architecture')!r}"

# Frontend constants the engine implements (frontend.c): every one must match or the mel
# features silently diverge, so assert all of them instead of guessing.
for k, want in {"stt.frontend.type": "mel", "stt.frontend.normalize": "per_feature",
                "stt.frontend.window": "hann", "stt.frontend.pad_mode": "constant",
                "stt.cohere_v2.frontend.mel_scale": "slaney",
                "stt.cohere_v2.frontend.mel_norm": "slaney"}.items():
    assert kv(k) == want, f"{k}: engine implements {want!r}, GGUF says {kv(k)!r}"
for k, want in {"stt.frontend.sample_rate": 16000, "stt.frontend.n_fft": 512,
                "stt.frontend.hop_length": 160, "stt.frontend.win_length": 400,
                "stt.frontend.num_mels": 128}.items():
    assert kv(k) == want, f"{k}: engine implements {want}, GGUF says {kv(k)}"
for k, want in {"stt.frontend.dither": 0.0, "stt.frontend.pre_emphasis": 0.97,
                "stt.frontend.f_min": 0.0, "stt.frontend.f_max": 8000.0}.items():
    assert abs(kv(k) - want) < 1e-6, f"{k}: engine implements {want}, GGUF says {kv(k)}"

# Encoder/decoder dims (all read from the GGUF, none hardcoded into the output).
L, d, H = kv("stt.cohere_v2.encoder.n_layers"), kv("stt.cohere_v2.encoder.d_model"), kv("stt.cohere_v2.encoder.n_heads")
hd, dff = kv("stt.cohere_v2.encoder.head_dim"), kv("stt.cohere_v2.encoder.d_ff")
ksz = kv("stt.cohere_v2.encoder.conv_kernel")
enc_eps, enc_theta = kv("stt.cohere_v2.encoder.rms_norm_eps"), kv("stt.cohere_v2.encoder.rope_theta")
enc_max_pos = kv("stt.cohere_v2.encoder.max_position_embeddings")
C = kv("stt.cohere_v2.encoder.subsampling_channels")
SUBF = kv("stt.cohere_v2.encoder.subsampling_factor")
bn_eps = kv("stt.cohere_v2.encoder.conv_bn_eps")
assert kv("stt.cohere_v2.encoder.subsampling_kernel") == 3 and kv("stt.cohere_v2.encoder.subsampling_stride") == 2
assert SUBF == 8 and kv("stt.cohere_v2.encoder.num_mel_bins") == 128, "engine supports dw_striding x8 at 128 bins only"
NMEL = kv("stt.frontend.num_mels")  # == 128 (guard above)
assert d == H * hd, f"encoder d_model {d} != n_heads {H} * head_dim {hd}"
# The checkpoint's BatchNorm eps is 1e-5; the KV stores it as f32, so compare with slack
# but fold with the exact KV value (the reference added float32(1e-5) in fp32 too).
assert abs(bn_eps - 1e-5) < 1e-9, f"conv_bn_eps {bn_eps} != 1e-5"

DL, D = kv("stt.cohere_v2.decoder.n_layers"), kv("stt.cohere_v2.decoder.d_model")
DH, DKV = kv("stt.cohere_v2.decoder.n_heads"), kv("stt.cohere_v2.decoder.n_kv_heads")
CH, dhd, dffd = kv("stt.cohere_v2.decoder.cross_n_heads"), kv("stt.cohere_v2.decoder.head_dim"), kv("stt.cohere_v2.decoder.d_ff")
dec_eps, dec_theta = kv("stt.cohere_v2.decoder.rms_norm_eps"), kv("stt.cohere_v2.decoder.rope_theta")
dec_max_pos = kv("stt.cohere_v2.decoder.max_position_embeddings")
V = kv("stt.cohere_v2.decoder.vocab_size")
start_id = kv("stt.cohere_v2.decoder_start_token_id")
gen_max = kv("stt.cohere_v2.generation.max_length")
assert D == DH * dhd == CH * dhd and DKV <= DH, f"decoder dims inconsistent: {D} {DH} {DKV} {CH} {dhd}"
assert kv("stt.cohere_v2.decoder.encoder_d_model") == d, "enc_dec_proj input != encoder d_model"
assert kv("stt.cohere_v2.decoder.tied_head"), "engine expects the tied LM head (dec.embed.w)"
# eos/pad: prefer tokenizer.ggml.* (the GGUF has no stt.cohere_v2 eos/pad KVs).
eos_id = kv("tokenizer.ggml.eos_token_id")
pad_id = kv("tokenizer.ggml.padding_token_id")

# Prompt contract (docs/COHERE-TSTT-FORMAT.md): prefix ids, then the style token, then
# the language token; auto language id and the default style index ride along in aed.cfg.
prefix_ids = [int(x) for x in kv_list("stt.cohere_v2.prompt.prefix_token_ids")]
style_names = kv_list("stt.cohere_v2.prompt.transcript_styles")
style_ids = [int(x) for x in kv_list("stt.cohere_v2.prompt.transcript_style_token_ids")]
lang_codes = kv_list("stt.cohere_v2.prompt.languages")
lang_ids = [int(x) for x in kv_list("stt.cohere_v2.prompt.language_token_ids")]
auto_id = int(kv("stt.cohere_v2.prompt.auto_language_token_id"))
default_style = kv("stt.cohere_v2.prompt.default_transcript_style")
assert len(style_names) == len(style_ids), "transcript_styles/transcript_style_token_ids length mismatch"
assert len(lang_codes) == len(lang_ids), "languages/language_token_ids length mismatch"
assert 1 <= len(prefix_ids) <= 255, f"prompt prefix too long for u8: {len(prefix_ids)}"
_dflt = [i for i, n in enumerate(style_names) if n == default_style]
assert len(_dflt) == 1, f"default_transcript_style {default_style!r} not in {style_names}"
default_style_index = _dflt[0]

# Tokenizer: CONTROL tokens become empty pieces (decode to nothing), byte-fallback
# '<0xNN>' and normal/unknown pieces are kept verbatim. gguf.constants.TokenType is the
# authority here (NORMAL=1 UNKNOWN=2 CONTROL=3 USER_DEFINED=4 UNUSED=5 BYTE=6); this
# GGUF's token_type array uses exactly those values.
CONTROL, BYTE = int(_TokenType.CONTROL), int(_TokenType.BYTE)
tokens = kv_list("tokenizer.ggml.tokens")
ttypes = [int(x) for x in kv_list("tokenizer.ggml.token_type")]
assert len(tokens) == V and len(ttypes) == V, f"tokens {len(tokens)}/types {len(ttypes)} != vocab_size {V}"
n_control = sum(1 for t in ttypes if t == CONTROL)
n_byte = sum(1 for t in ttypes if t == BYTE)
pieces = []
for tok, ty in zip(tokens, ttypes):
    if ty == CONTROL:
        pieces.append(b"")  # empty piece: the NUL separator alone, so stray specials decode to nothing
    else:
        assert "\0" not in tok, f"token {tok!r} contains NUL"
        pieces.append(tok.encode("utf-8"))  # normal/unknown verbatim, byte '<0xNN>' verbatim
vb = b"\0".join(pieces) + b"\0"
assert vb.count(b"\0") == V, "vocab piece count mismatch (a piece must contain no NUL)"


# ------------------------------------------------------------------ tensor input
QT = gguf.GGMLQuantizationType
SRC_DTYPES = Counter()
CONSUMED = set()


def tarr(name):
    """GGUF tensor `name` -> f32 numpy array in torch layout (ggml ne reversed).

    F32 copies nothing; BF16 widens exactly (u16 << 16 reinterpreted as f32); F16 casts;
    quantized blocks go through gguf.quants.dequantize (noted in the printed stats).
    Raises (via assert) if the tensor is absent -- a cohere_v2 GGUF must have it.
    """
    t = TENSORS.get(name)
    assert t is not None, f"GGUF is missing tensor {name}"
    CONSUMED.add(name)
    ne = tuple(int(x) for x in t.shape)
    shape = tuple(reversed(ne))  # torch layout, as documented at the top of this file
    qt = QT(t.tensor_type)
    SRC_DTYPES[qt.name] += 1
    raw = np.asarray(t.data)
    if qt == QT.F32:
        flat = raw.reshape(-1)
    elif qt == QT.BF16:
        u16 = raw.reshape(-1).view(np.uint16)
        flat = (u16.astype(np.uint32) << 16).view(np.float32)  # bf16 == top half of f32
    elif qt == QT.F16:
        flat = raw.reshape(-1).view(np.float16).astype(np.float32)
    else:  # Q8_0 & friends: dequantized input is supported but only as a fallback
        flat = _gguf_dequantize(raw, qt).reshape(-1)
    assert flat.size == int(np.prod(ne)), f"{name}: {flat.size} elements, ne says {int(np.prod(ne))}"
    return flat.astype(np.float32, copy=False).reshape(shape)


# ------------------------------------------------------------------ mapping
T = {}  # output name -> (f32 array, quantizable)


def put(name, a, q=False):
    """Store output tensor `name` (made contiguous f32); `q` marks it GEMM-quantizable."""
    a = np.ascontiguousarray(a, dtype=np.float32)
    T[name] = (a, q)


# Frontend: raw copy, never recomputed (the GGUF's precomputed slaney filterbank + hann
# window are the reference feature extractor's own values).
put("fe.window", tarr("frontend.window"))
put("fe.fb", tarr("frontend.mel_filterbank"))

# Subsampling (tstt's dw_striding x8): conv0 + two [depthwise 3x3 stride 2 -> pointwise]
# stages, then the [d][Fq*C] projection with NeMo's (c,f') flatten permuted to [f'][c].
pre = "enc.pre_encode."
c0 = tarr(pre + "conv.0.weight")
assert c0.shape == (C, 1, 3, 3), f"conv.0.weight {c0.shape} != torch [C,1,3,3]"
put("sub.conv0.w", c0.reshape(C, 9).T)  # engine [k][c]; a conv, not quantized
put("sub.conv0.b", tarr(pre + "conv.0.bias"))
for dw, pw, o in ((2, 3, "2"), (5, 6, "3")):
    a = tarr(pre + f"conv.{dw}.weight")
    assert a.shape == (C, 1, 3, 3), f"conv.{dw}.weight {a.shape} != torch [C,1,3,3]"
    put(f"sub.dw{o}.w", a.reshape(C, 9).T)  # depthwise: f32, never quantized
    put(f"sub.dw{o}.b", tarr(pre + f"conv.{dw}.bias"))
    a = tarr(pre + f"conv.{pw}.weight")
    assert a.shape == (C, C, 1, 1), f"conv.{pw}.weight {a.shape} != torch [C,C,1,1]"
    put(f"sub.pw{o}.w", a.reshape(C, C))  # pointwise 1x1 == GEMM [out][in]
    put(f"sub.pw{o}.b", tarr(pre + f"conv.{pw}.bias"))
Fq = NMEL // SUBF  # mel frames per encoder frame; 128 bins / x8 = 16
outw = tarr(pre + "out.weight")
assert outw.size == d * C * Fq, f"pre_encode.out.weight {outw.shape} != d*C*Fq {d}*{C}*{Fq}"
# (c, f') flatten -> engine [f'][c]: reshape(d, C, Fq).transpose(0,2,1).reshape(d, Fq*C).
# NO xscale fold: this model has none (COHERE-TSTT-FORMAT.md).
put("sub.out.w", outw.reshape(d, C, Fq).transpose(0, 2, 1).reshape(d, Fq * C), True)
put("sub.out.b", tarr(pre + "out.bias"))

qscale = 1.0 / math.sqrt(hd)  # fold 2: attention scale into q (exact fp32 multiply)

for i in range(L):
    p, o = f"enc.blocks.{i}.", f"l{i}."

    def lin(dst, src, scale=1.0, bias=True):
        """Linear weight[/bias] from GGUF `src` -> output `dst`.{w,b}; `scale` pre-multiplies rows."""
        W = tarr(p + src + ".weight") * scale
        b = (tarr(p + src + ".bias") * scale) if bias else np.zeros(W.shape[0], np.float32)
        put(dst + ".w", W, True)
        put(dst + ".b", b)

    def ffn_packed(dst, src):
        """SwiGLU gate||up packed (rev 4): ONE [2*dff][d] weight + stacked [2*dff] bias, the gate
        rows above the up rows, so a single GEMM feeds the engine's packed-layout swiglu kernel
        (out[t][c] = silu(gate[t][c]) * up[t][c])."""
        W = np.vstack([tarr(p + src + ".gate_proj.weight"), tarr(p + src + ".up_proj.weight")])
        b = np.concatenate([tarr(p + src + ".gate_proj.bias"), tarr(p + src + ".up_proj.bias")])
        put(dst + ".gu.w", W, True)
        put(dst + ".gu.b", b)

    put(o + "norm_ff1.w", tarr(p + "norm_ff1.weight"))
    ffn_packed(o + "ff1", "ff1")
    # fold 3: the macaron branch scale rides the down rows (weights AND bias), never the runtime.
    lin(o + "ff1.down", "ff1.down_proj", scale=0.5)
    put(o + "norm_attn.w", tarr(p + "norm_attn.weight"))
    put(o + "attn.q.w", tarr(p + "attn.linear_q.weight") * qscale, True)  # ONLY q is scaled
    put(o + "attn.k.w", tarr(p + "attn.linear_k.weight"), True)
    put(o + "attn.v.w", tarr(p + "attn.linear_v.weight"), True)
    lin(o + "attn.o", "attn.linear_out")
    put(o + "attn.qn.w", tarr(p + "attn.q_norm.weight"))
    put(o + "attn.kn.w", tarr(p + "attn.k_norm.weight"))
    put(o + "norm_conv.w", tarr(p + "norm_conv.weight"))
    lin(o + "conv.pw1", "conv.pointwise1")
    # fold 1: BatchNorm into the depthwise conv (single-site, exactly the doc's formula).
    dwb = tarr(p + "conv.depthwise.bias")  # conv_bias: true in this checkpoint
    dww = tarr(p + "conv.depthwise.weight")
    assert dww.shape == (d, 1, ksz), f"depthwise.weight {dww.shape} != torch [d,1,{ksz}]"
    s = tarr(p + "conv.bn.weight") / np.sqrt(tarr(p + "conv.bn.running_var") + bn_eps)
    put(o + "conv.dw.w", (dww.reshape(d, ksz) * s[:, None]).T)  # engine [k][c]; f32
    put(o + "conv.dw.b", (-tarr(p + "conv.bn.running_mean") + dwb) * s + tarr(p + "conv.bn.bias"))
    lin(o + "conv.pw2", "conv.pointwise2")
    put(o + "norm_ff2.w", tarr(p + "norm_ff2.weight"))
    ffn_packed(o + "ff2", "ff2")
    lin(o + "ff2.down", "ff2.down_proj", scale=0.5)  # fold 3
    # cohere_v2 blocks end at ff2: NO per-block output norm exists.

put("enc.final.w", tarr("enc.final_norm.weight"))
put("encdec.w", tarr("enc_dec_proj.weight"), True)  # no bias in this model

for i in range(DL):
    p, o = f"dec.blocks.{i}.", f"d{i}."
    put(o + "ns.w", tarr(p + "norm_self.weight"))
    put(o + "sq.w", tarr(p + "self_attn.q.weight"), True)      # [H*hd][D]
    put(o + "sk.w", tarr(p + "self_attn.k.weight"), True)      # [Hkv*hd][D]  (GQA)
    put(o + "sv.w", tarr(p + "self_attn.v.weight"), True)
    put(o + "so.w", tarr(p + "self_attn.out.weight"), True)    # [D][H*hd]
    put(o + "sqn.w", tarr(p + "self_attn.q_norm.weight"))
    put(o + "skn.w", tarr(p + "self_attn.k_norm.weight"))
    put(o + "nc.w", tarr(p + "norm_cross.weight"))
    put(o + "cq.w", tarr(p + "cross_attn.q.weight"), True)      # cross is full MHA (no GQA)
    put(o + "ck.w", tarr(p + "cross_attn.k.weight"), True)
    put(o + "cv.w", tarr(p + "cross_attn.v.weight"), True)
    put(o + "co.w", tarr(p + "cross_attn.out.weight"), True)
    put(o + "cqn.w", tarr(p + "cross_attn.q_norm.weight"))
    put(o + "ckn.w", tarr(p + "cross_attn.k_norm.weight"))
    put(o + "nf.w", tarr(p + "norm_ff.weight"))
    # SwiGLU MLP, bias-free: gate||up packed as one [2*d_ff][D] weight (rev 4), like the encoder.
    put(o + "fgu.w", np.vstack([tarr(p + "ffn.gate_proj.weight"), tarr(p + "ffn.up_proj.weight")]), True)
    put(o + "fd.w", tarr(p + "ffn.down_proj.weight"), True)

put("dec.final.w", tarr("dec.final_norm.weight"))              # a norm: stays f32
put("dec.embed.w", tarr("dec.embed.token.weight"), True)       # tied LM head [V][D]

# Everything in the source that we did not map must be a dropped-on-purpose tensor.
unmapped = [n for n in TENSORS if n not in CONSUMED]
assert all(n.startswith("ts.") for n in unmapped), f"unmapped non-ts tensors: {unmapped}"


# ------------------------------------------------------------------ doc shape check
def doc_shapes():
    """Expected (shape) per docs/COHERE-TSTT-FORMAT.md's tensor table, keyed by name."""
    S = {"fe.window": (400,), "fe.fb": (128, 257),
         "sub.conv0.w": (9, C), "sub.conv0.b": (C,), "sub.out.w": (d, Fq * C), "sub.out.b": (d,),
         "enc.final.w": (d,), "encdec.w": (D, d), "dec.final.w": (D,), "dec.embed.w": (V, D)}
    for o in ("2", "3"):
        S[f"sub.dw{o}.w"] = (9, C); S[f"sub.dw{o}.b"] = (C,)
        S[f"sub.pw{o}.w"] = (C, C); S[f"sub.pw{o}.b"] = (C,)
    for i in range(L):
        o = f"l{i}."
        for n in ("norm_ff1", "norm_attn", "norm_conv", "norm_ff2"):
            S[o + n + ".w"] = (d,)
        for f in ("ff1", "ff2"):
            S[o + f + ".gu.w"] = (2 * dff, d); S[o + f + ".gu.b"] = (2 * dff,)  # packed gate||up (rev 4)
            S[o + f + ".down.w"] = (d, dff); S[o + f + ".down.b"] = (d,)
        for x in ("q", "k", "v"):
            S[o + f"attn.{x}.w"] = (d, d)
        S[o + "attn.o.w"] = (d, d); S[o + "attn.o.b"] = (d,)
        S[o + "attn.qn.w"] = (hd,); S[o + "attn.kn.w"] = (hd,)
        S[o + "conv.pw1.w"] = (2 * d, d); S[o + "conv.pw1.b"] = (2 * d,)
        S[o + "conv.dw.w"] = (ksz, d); S[o + "conv.dw.b"] = (d,)
        S[o + "conv.pw2.w"] = (d, d); S[o + "conv.pw2.b"] = (d,)
    for i in range(DL):
        o = f"d{i}."
        for n in ("ns", "nc", "nf"):
            S[o + n + ".w"] = (D,)
        S[o + "sq.w"] = (DH * dhd, D); S[o + "so.w"] = (D, DH * dhd)
        S[o + "sk.w"] = S[o + "sv.w"] = (DKV * dhd, D)
        S[o + "sqn.w"] = S[o + "skn.w"] = (dhd,)
        for x in ("cq", "ck", "cv"):
            S[o + x + ".w"] = (CH * dhd, D)
        S[o + "co.w"] = (D, CH * dhd)
        S[o + "cqn.w"] = S[o + "ckn.w"] = (dhd,)
        S[o + "fgu.w"] = (2 * dffd, D); S[o + "fd.w"] = (D, dffd)  # packed gate||up (rev 4) + down
    return S


DOC = doc_shapes()
for name, (a, _q) in T.items():
    want = DOC.get(name)
    assert want is not None, f"{name}: not in the doc's tensor table"
    assert a.shape == want, f"{name}: found shape {a.shape}, doc says {want}"
missing = set(DOC) - set(T)
assert not missing, f"doc tensors not written: {sorted(missing)}"


# ------------------------------------------------------------------ aed.cfg
cb = struct.pack("<B", 1)  # version
cb += struct.pack("<6I", DL, D, DH, DKV, dhd, dffd)
cb += struct.pack("<2f", dec_eps, dec_theta)
cb += struct.pack("<I", dec_max_pos)
cb += struct.pack("<I2fI", hd, enc_eps, enc_theta, enc_max_pos)
cb += struct.pack("<5I", V, start_id, eos_id, pad_id, gen_max)
cb += struct.pack("<2B", 0, len(prefix_ids))  # pad_reflect 0: constant zero padding
for x in prefix_ids:
    cb += struct.pack("<I", x)
cb += struct.pack("<B", len(style_names))
for n, tid in zip(style_names, style_ids):
    nb = n.encode("utf-8")
    assert 1 <= len(nb) <= 255, f"style name too long: {n!r}"
    cb += struct.pack("<B", len(nb)) + nb + struct.pack("<I", tid)
cb += struct.pack("<B", len(lang_codes))
for c, tid in zip(lang_codes, lang_ids):
    nb = c.encode("utf-8")
    assert 1 <= len(nb) <= 255, f"language code too long: {c!r}"
    cb += struct.pack("<B", len(nb)) + nb + struct.pack("<I", tid)
cb += struct.pack("<IB", auto_id, default_style_index)


# ------------------------------------------------------------------ quantization
def q8(W):
    """Per-channel int8: absmax/127 scale per row, round-half-even (np.round), clip -127..127.

    Returns (int8 [N][K], f32 scale [N][1], group=K) -- group == K so check_entry's
    per-channel branch accepts it and the scale blob is exactly N*4 bytes.
    """
    s = np.abs(W).max(1, keepdims=True) / 127.0; s[s == 0] = 1
    return np.clip(np.round(W / s), -127, 127).astype(np.int8), s.astype(np.float32), W.shape[1]


# ------------------------------------------------------------------ write (tools/convert.py mechanics)
hp = [L, d, H, dff, ksz, NMEL, kv("stt.frontend.n_fft"), kv("stt.frontend.hop_length"),
      kv("stt.frontend.win_length"), V, V, C, 0, 1, 0, 0]
entries, blobs = [], []
off = 0


def add_blob(b):
    """Append blob `b` at the next 64-byte boundary; returns its data-relative offset."""
    global off
    off = (off + 63) & ~63
    start = off
    blobs.append((start, b))
    off += len(b)
    return start


stats = {"f32": 0, "i8": 0}
for name, (a, quant) in T.items():
    if quant and args.quant == "q8" and not any(s in name for s in keep):
        qv, s, G = q8(a)
        assert G == a.shape[1] and a.shape[1] % 16 == 0, f"{name}: bad q8 group {G}"
        stats["i8"] += a.size
        o1 = add_blob(qv.tobytes()); o2 = add_blob(s.tobytes())
        entries.append((name, 1, a.shape, G, o1, qv.nbytes, o2, s.nbytes))
    else:
        stats["f32"] += a.size
        o1 = add_blob(a.tobytes())
        entries.append((name, 0, a.shape, 0, o1, a.nbytes, 0, 0))
o1 = add_blob(vb)
entries.append(("vocab", 3, (len(vb),), 0, o1, len(vb), 0, 0))
o1 = add_blob(cb)
entries.append(("aed.cfg", 3, (len(cb),), 0, o1, len(cb), 0, 0))

hdr = struct.pack("<4sII16I", b"TSTT", 4, len(entries), *hp)
base = (len(hdr) + 128 * len(entries) + 63) & ~63
with open(args.out, "wb") as f:
    f.write(hdr)
    for name, dt, shape, G, o1, n1, o2, n2 in entries:
        sh = list(shape) + [1] * (4 - len(shape))
        f.write(struct.pack("<64sII4III QQQQ".replace(" ", ""), name.encode(), dt, len(shape), *sh, G, 0,
                            base + o1, n1, (base + o2) if n2 else 0, n2))
    f.write(b"\0" * (base - f.tell()))
    for start, b in blobs:
        f.write(b"\0" * (base + start - f.tell())); f.write(b)


# ------------------------------------------------------------------ validate (mirror src/model.c check_entry)
def validate(path):
    """Re-open `path` and check what the engine's loader checks, then parse aed.cfg back.

    - magic/version/n_tensors, every directory entry's nbytes == dtype*elements,
      64-byte data/scale alignment, i8 group == K with a [N][1] f32 scale blob
      (src/model.c check_entry), vocab NUL-piece count == vocab_size,
      aed.cfg round-trips to the values read from the GGUF.
    Returns nothing; any violation raises.
    """
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        h = f.read(76)
        magic, ver, n = struct.unpack("<4sII", h[:12])
        assert magic == b"TSTT" and ver == 4, f"bad magic/version {magic}/{ver}"
        hpv = struct.unpack("<16I", h[12:])
        assert hpv == tuple(hp), "hparams changed under us"
        assert n == len(entries)
        f.seek(76)
        vb_off = cfg_off = None
        for _ in range(n):
            e = f.read(128)
            nm, dt, ndim, s0, s1, s2, s3, G, _pad, o1, n1, o2, n2 = struct.unpack("<64sII4IIIQQQQ", e)
            assert b"\0" in nm, f"{nm[:64]}: name not NUL-terminated"
            name = nm.split(b"\0", 1)[0].decode()
            assert 0 <= dt <= 4 and 1 <= ndim <= 4, f"{name}: bad dtype/ndim {dt}/{ndim}"
            sh = (s0, s1, s2, s3)[:ndim]
            el = 1
            for x in sh:
                assert 1 <= x <= (1 << 24), f"{name}: bad shape {sh}"
                el *= x
                assert el <= (1 << 32), f"{name}: too many elements"
            want = {0: 4 * el, 1: el, 3: el}[dt]
            assert n1 == want, f"{name}: nbytes {n1} != {want} implied by dtype {dt} and shape {sh}"
            assert o1 % 64 == 0 and o1 + n1 <= size, f"{name}: bad data block"
            if dt == 1:
                assert ndim == 2 and G >= 16 and G % 16 == 0 and sh[1] % G == 0, \
                    f"{name}: bad quantized shape/group (K={sh[1]} G={G})"
                assert n2 == sh[0] * (sh[1] // G) * 4 and o2 % 64 == 0 and o2 + n2 <= size, \
                    f"{name}: bad scale block"
                assert G == sh[1], f"{name}: engine wants per-channel (G==K), got G={G}"
            if name == "vocab":
                vb_off, vb_n = o1, n1
            if name == "aed.cfg":
                cfg_off, cfg_n = o1, n1
        f.seek(vb_off)
        blob = f.read(vb_n)
        assert blob.count(b"\0") == V, "vocab piece count != vocab_size"
        assert blob == vb, "vocab blob differs from what was written"
        f.seek(cfg_off)
        got = f.read(cfg_n)

    # aed.cfg parse-back, in the doc's byte order, compared against the GGUF values.
    # take() advances a single cursor; take_bytes() consumes raw name/code bytes.
    o = 0

    def take(fmt):
        nonlocal o
        v = struct.unpack_from("<" + fmt, got, o)
        o += struct.calcsize("<" + fmt)
        return v

    def take_bytes(n):
        nonlocal o
        b = got[o:o + n]
        o += n
        return b

    assert take("B")[0] == 1, "aed.cfg version"
    dl, dd, dh, dkvh, dhd_, dff_ = take("6I")
    deps, dtheta = take("2f")
    dmax = take("I")[0]
    ehd, eeps, etheta, emax = take("I2fI")
    vv, st, eos, pad, gmax = take("5I")
    pr, npre = take("2B")
    assert (dl, dd, dh, dkvh, dhd_, dff_) == (DL, D, DH, DKV, dhd, dffd), "dec dims"
    assert (deps, dtheta, dmax) == (dec_eps, dec_theta, dec_max_pos), "dec eps/theta/max_pos"
    assert (ehd, eeps, etheta, emax) == (hd, enc_eps, enc_theta, enc_max_pos), "enc head cfg"
    assert (vv, st, eos, pad, gmax) == (V, start_id, eos_id, pad_id, gen_max), "ids"
    assert pr == 0 and npre == len(prefix_ids) and list(take(f"{npre}I")) == prefix_ids, "prefix"
    styles_rt = []
    for _ in range(take("B")[0]):
        ln = take("B")[0]
        styles_rt.append((take_bytes(ln).decode("utf-8"), take("I")[0]))
    langs_rt = []
    for _ in range(take("B")[0]):
        ln = take("B")[0]
        langs_rt.append((take_bytes(ln).decode("utf-8"), take("I")[0]))
    auto_back, dflt_back = take("IB")
    assert styles_rt == list(zip(style_names, style_ids)), "styles round-trip failed"
    assert langs_rt == list(zip(lang_codes, lang_ids)), "languages round-trip failed"
    assert (auto_back, dflt_back) == (auto_id, default_style_index), "auto/default-style round-trip failed"
    assert o == len(cb), "aed.cfg trailing bytes"
    return {"dec": (dl, dd, dh, dkvh, dhd_, dff_), "dec_eps": deps, "dec_theta": dtheta,
            "dec_max_pos": dmax, "enc_hd": ehd, "enc_eps": eeps, "enc_theta": etheta,
            "enc_max_pos": emax, "ids": (st, eos, pad, gmax), "prefix": prefix_ids,
            "styles": styles_rt, "n_langs": len(langs_rt), "auto": auto_back,
            "default_style": dflt_back}


back = validate(args.out)
print(f"wrote {args.out}: {len(entries)} tensors ({len(T)} + vocab + aed.cfg), "
      f"params f32={stats['f32']} i8={stats['i8']}, {os.path.getsize(args.out) / 1e6:.2f} MB")
print(f"input dtypes: {dict(SRC_DTYPES)}; dropped {len(unmapped)} ts.* tensors")
print(f"vocab: {V} pieces, {n_control} empty (control), {n_byte} byte, "
      f"{V - n_control - n_byte} other, {len(vb)} bytes")
c = back
print(f"aed.cfg: dec {c['dec'][0]}x{c['dec'][1]} heads {c['dec'][2]}/kv{c['dec'][3]} hd{c['dec'][4]} "
      f"ff{c['dec'][5]}, eps {c['dec_eps']:g}, theta {c['dec_theta']:g}, max_pos {c['dec_max_pos']}; "
      f"enc hd {c['enc_hd']} eps {c['enc_eps']:g} theta {c['enc_theta']:g} max_pos {c['enc_max_pos']}")
print(f"          prompt prefix {len(c['prefix'])} ids {c['prefix']}, styles {c['styles']}, "
      f"{c['n_langs']} languages (auto id {c['auto']}), default style index {c['default_style']}, "
      f"start/eos/pad/gen_max {c['ids']}")
print("validate: OK (magic v4, all nbytes/alignments/groups per check_entry, vocab pieces == vocab_size, cfg round-trips)")
