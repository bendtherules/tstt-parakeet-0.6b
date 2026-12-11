"""Convert a NeMo Conformer-CTC checkpoint into a single flat .tstt file for the C engine.
Supported: stt_en_conformer_ctc_small ('striding' x4 subsampling) and FastConformer ('dw_striding' x8, e.g.
parakeet-tdt_ctc-110m: its auxiliary CTC head always, and with --tdt also its TDT head).

  python tools/convert.py models/nemo out.tstt --quant f32|f16|q8|q4 [--group 32] [--fold-ln] [--tdt]
  python tools/convert.py --gguf model.gguf out.tstt [...]   (parakeet.cpp-schema GGUF source: verbatim
                                                              NeMo tensor names + parakeet.* KVs; same mapping)

Format (little endian), all tensor data 64-byte aligned so it can be mmap'd and used in place:
  header   : 'TSTT' u32 version, u32 n_tensors, u32 hparams[16]
  directory: n_tensors x { char name[64]; u32 dtype; u32 ndim; u32 shape[4]; u32 group; u32 pad;
                           u64 offset; u64 nbytes; u64 scale_offset; u64 scale_nbytes }   (128 bytes)
  data     : tensors
dtype 0 = f32; 1 = i8 (row-major [N][K], f32 scale per (row, group of `group` along K));
      2 = q4 (two signed 4-bit values per byte, low nibble first, f16 scale per (row, group)); the engine
      unpacks q4 to i8 at load. dtype 3 = raw bytes (vocab: NUL-separated pieces). dtype 4 = f16 (IEEE half; --quant f16
      stores every matrix-multiply weight as f16, the rest stays f32; older engines (readers before dtype 4) reject such files; current ones widen to f32 at load when the CPU has no FP16 arithmetic).

hparams[11] = subsampling conv channels C, hparams[13] = subsampling type (0 striding x4, C == d; 1 dw_striding x8).
Version 1: CTC head only, hparams[14] = hparams[15] = 0. Version 2 (--tdt, hybrid TDT/CTC checkpoints): also a TDT head,
hparams[14] = prediction-network hidden size H, hparams[15] = joint hidden size J, and the tensors
  tdt.cfg   bytes [max_symbols, n_durations, durations...]   (greedy decoding settings from the checkpoint config)
  tdt.gx    [V+1][4H]  embedding @ W_ih^T + b_ih + b_hh: LSTM input-gate pre-activations per previous token (row V,
                       the blank/padding row, is the start-of-sequence input: zero embedding -> biases only)
  tdt.whh.w [4H][H]    LSTM recurrent weights (gate order i, f, g, o as PyTorch)
  tdt.pred.{w,b} [J][H], tdt.enc.{w,b} [J][d], tdt.out.{w,b} [V+1+n_durations][J]   (joint network)
The TDT matrices are int8 per-channel in q8 and q4 files (they are small and run with one row at a time).
The version-1 output is unchanged by the TDT support (byte-identical files without --tdt).
Exact (fp32) folds done here: xscale sqrt(d) into pre_encode.out (only if the model uses xscaling), BatchNorm into depthwise conv,
0.5 macaron factor into ffn linear2, 1/sqrt(d_k) into linear_q and pos_bias_u/v.
Optional --fold-ln folds LayerNorm gamma/beta into the following linear layer(s).
"""
import argparse, math, struct
import numpy as np, torch, yaml

ap = argparse.ArgumentParser()
ap.add_argument("nemo_dir", nargs="?", help="NeMo model dir (model_config.yaml + model_weights.ckpt)")
ap.add_argument("out")
ap.add_argument("--gguf", default="",
                help="read tensors + config from a parakeet.cpp-schema GGUF instead of a NeMo dir")
ap.add_argument("--quant", choices=["f32", "f16", "q8", "q4"], default="f32")
ap.add_argument("--group", type=int, default=32,
                help="q4 group size along K. A matrix whose K is not a multiple of it is stored with group 16 instead "
                     "(this model: K=176 and K=1584 -> group 16 for q/k/v/out/pos/FFN-in/pointwise/conv2); every such "
                     "fallback is printed, and --strict-group turns it into an error")
ap.add_argument("--strict-group", action="store_true", help="fail instead of falling back to group 16")
ap.add_argument("--fold-ln", action="store_true")
ap.add_argument("--keep-f32", default="", help="comma-separated name substrings to keep in f32")
ap.add_argument("--gptq", default="", help="with --quant q4: calibration TSV (dev data!) -> GPTQ rounding")
ap.add_argument("--gptq-utts", type=int, default=128)
ap.add_argument("--gptq-f32-hessian", action="store_true", help="accumulate GPTQ Hessians in float32 (less memory)")
ap.add_argument("--keep-q8", default="", help="with --quant q4: comma-separated name substrings to store as int8 instead")
ap.add_argument("--tdt", action="store_true", help="hybrid TDT/CTC checkpoints: also write the TDT head (format version 2)")
args = ap.parse_args()


def load_gguf(path):
    """Build a NeMo-shaped cfg dict + verbatim-name tensor dict from a parakeet.cpp GGUF.

    The GGUF is metadata-driven (upstream docs/conversion.md): every config
    value is a ``parakeet.*`` KV and tensor names are the NeMo state_dict keys,
    so the mapping below (which reads ``sd[...]`` by those names) is shared
    with the NeMo-directory source. GGUF stores dimensions reversed relative
    to numpy/NeMo, so 2-D+ tensors are transposed back. Returns
    ``(cfg, sd, vocab)``. Fails loudly when a required KV is absent (an
    incomplete converter run must not silently default).
    """
    import gguf
    r = gguf.GGUFReader(path)
    kv = {k: r.fields[k].contents() for k in r.fields}

    def g(key):
        if key not in kv:
            raise SystemExit(f"{path}: missing KV {key}")
        return kv[key]

    sr = int(g("parakeet.preprocessor.sample_rate"))
    d = int(g("parakeet.encoder.d_model"))
    ff = int(g("parakeet.encoder.ff_dim"))
    subs = int(g("parakeet.encoder.subsampling_factor"))
    cfg = {
        "encoder": {
            "d_model": d, "n_heads": int(g("parakeet.encoder.n_heads")),
            "n_layers": int(g("parakeet.encoder.n_layers")),
            "conv_kernel_size": int(g("parakeet.encoder.conv_kernel")),
            "conv_norm_type": str(g("parakeet.encoder.conv_norm_type")),
            "subsampling": {4: "striding", 8: "dw_striding"}[subs],
            "subsampling_factor": subs,
            "subsampling_conv_channels": int(g("parakeet.encoder.subsampling_conv_channels")),
            "self_attention_model": "rel_pos", "att_context_size": [-1, -1],
            "causal_downsampling": False,
            "xscaling": bool(g("parakeet.encoder.xscaling")),
            "use_bias": bool(g("parakeet.encoder.use_bias")),
            "ff_expansion_factor": ff // d,
        },
        "preprocessor": {
            "n_fft": int(g("parakeet.preprocessor.n_fft")),
            "window_size": int(g("parakeet.preprocessor.win_length")) / sr,
            "window_stride": int(g("parakeet.preprocessor.hop_length")) / sr,
            "normalize": str(g("parakeet.preprocessor.normalize")), "frame_splicing": 1,
            "features": int(g("parakeet.preprocessor.n_mels")),
        },
    }
    vocab = [str(x) for x in g("parakeet.tokenizer.pieces")]
    durations = [int(x) for x in g("parakeet.tdt.durations")]
    cfg["joint"] = {"vocabulary": vocab,
                    "jointnet": {"activation": str(g("parakeet.joint.activation")),
                                 "joint_hidden": int(g("parakeet.joint.joint_hidden"))}}
    cfg["decoder"] = {"prednet": {"pred_hidden": int(g("parakeet.decoder.pred_hidden")),
                                  "pred_rnn_layers": int(g("parakeet.decoder.pred_rnn_layers"))},
                      "blank_as_pad": True}
    cfg["decoding"] = {"model_type": "tdt", "durations": durations,
                       "greedy": {"max_symbols": int(g("parakeet.decoding.max_symbols"))}}
    cfg["model_defaults"] = {"tdt_durations": durations}
    sd = {}
    for t in r.tensors:
        # gguf's Tensor.data already returns numpy/NeMo orientation (the package
        # reverses the GGUF ne-dimension order internally); no transpose here.
        sd[t.name] = np.asarray(t.data).astype(np.float32, copy=False)
    return cfg, sd, vocab


if args.gguf:
    cfg, sd, GGUF_VOCAB = load_gguf(args.gguf)
else:
    GGUF_VOCAB = None
    assert args.nemo_dir, "need a NeMo directory or --gguf"
    cfg = yaml.safe_load(open(f"{args.nemo_dir}/model_config.yaml"))
    sd = {k: v.float().numpy().astype(np.float32) for k, v in
          torch.load(f"{args.nemo_dir}/model_weights.ckpt", map_location="cpu", weights_only=True).items()
          if not k.endswith("num_batches_tracked")}
e = cfg["encoder"]; d, H, L, K = e["d_model"], e["n_heads"], e["n_layers"], e["conv_kernel_size"]
dk = d // H
SUBT = {"striding": 0, "dw_striding": 1}[e.get("subsampling", "striding")]
assert e.get("subsampling_factor") == (4, 8)[SUBT], "unsupported subsampling factor"
assert e.get("self_attention_model", "rel_pos") == "rel_pos" and list(e.get("att_context_size", [-1, -1])) == [-1, -1]
assert e.get("conv_norm_type", "batch_norm") == "batch_norm" and not e.get("causal_downsampling", False)
C = e["subsampling_conv_channels"] if SUBT else d
pp = cfg["preprocessor"]  # front-end constants the engine implements (frontend.c)
# The bin count is a model property (80 for parakeet-tdt_ctc-110m, 128 for parakeet-tdt-0.6b-v2) and is stored in
# hparams[5]; the engine sizes its front end from that. Everything else is fixed by the engine's implementation.
assert (pp["n_fft"], pp["window_size"], pp["window_stride"], pp["normalize"], pp.get("frame_splicing", 1)) \
    == (512, 0.025, 0.01, "per_feature", 1), "unsupported preprocessor"
NMEL = pp["features"]
assert 8 <= NMEL <= 128 and NMEL % 8 == 0, f"unsupported mel bins {NMEL}"
if GGUF_VOCAB is not None:
    # GGUF: arch detection happened in the parakeet.cpp converter; the pieces
    # KV is the single vocabulary source (TDT-only checkpoints carry no CTC head).
    HYB, vocab = False, list(GGUF_VOCAB)
else:
    HYB = bool(cfg.get("aux_ctc", {}).get("decoder", {}).get("vocabulary"))  # real hybrid: CTC head in ctc_decoder.*
    # Where the vocabulary lives: the CTC head of a hybrid, the CTC decoder of a CTC-only model, or the joint of a
    # TDT-only checkpoint like parakeet-tdt-0.6b-v2 (its RNNTDecoder has only vocab_size, and aux_ctc is an empty stub).
    vsrc = cfg["aux_ctc"]["decoder"] if HYB else cfg["decoder"]
    if "vocabulary" not in vsrc:
        vsrc = cfg["joint"]
    vocab = list(vsrc["vocabulary"])
keep = [s for s in args.keep_f32.split(",") if s]
keep8 = [s for s in args.keep_q8.split(",") if s]

T = {}  # name -> (array, quantizable)
def put(name, a, q=False): T[name] = (np.ascontiguousarray(a, dtype=np.float32), q)

put("fe.window", sd["preprocessor.featurizer.window"])
put("fe.fb", sd["preprocessor.featurizer.fb"][0])                      # (NMEL, 257)
pre = "encoder.pre_encode."
put("sub.conv0.w", sd[pre + "conv.0.weight"].reshape(C, 9).T)  # stored [kh*3+kw][c]
put("sub.conv0.b", sd[pre + "conv.0.bias"])
if SUBT == 0:
    # conv2 weight permuted to [cout][kh][kw][cin] so im2col copies contiguous channel runs (activations are [t][f][c])
    put("sub.conv2.w", sd[pre + "conv.2.weight"].transpose(0, 2, 3, 1).reshape(d, 9 * d), True)
    put("sub.conv2.b", sd[pre + "conv.2.bias"])
else:  # two [depthwise 3x3 stride 2 -> pointwise 1x1 -> ReLU] stages
    for dw, pw, o in ((2, 3, "2"), (5, 6, "3")):
        put(f"sub.dw{o}.w", sd[pre + f"conv.{dw}.weight"].reshape(C, 9).T)  # [kh*3+kw][c]
        put(f"sub.dw{o}.b", sd[pre + f"conv.{dw}.bias"])
        put(f"sub.pw{o}.w", sd[pre + f"conv.{pw}.weight"].reshape(C, C), True)
        put(f"sub.pw{o}.b", sd[pre + f"conv.{pw}.bias"])
xs = math.sqrt(d) if e.get("xscaling", True) else 1.0
# NeMo flattens (c, f') as c*F'+f'; engine produces [f'][c], so permute input index to f'*C+c
Fq = NMEL // (4, 8)[SUBT]
put("sub.out.w", (sd[pre + "out.weight"] * xs).reshape(d, C, Fq).transpose(0, 2, 1).reshape(d, Fq * C), True)
put("sub.out.b", sd[pre + "out.bias"] * xs)

def ln_fold(W, b, g, beta):  # y = W (g*xhat + beta) + b
    return W * g[None, :], b + W @ beta

for i in range(L):
    p = f"encoder.layers.{i}."; o = f"l{i}."
    g = lambda n: sd[p + n]
    def lin(dst, src, ln=None, scale=1.0, bias=True):
        W = g(src + ".weight"); W = W.reshape(W.shape[0], -1) * scale
        # use_bias: false checkpoints (parakeet-tdt-0.6b-v2) have no .bias tensor at all
        bk = p + src + ".bias"
        b = (sd[bk] * scale) if (bias and bk in sd) else np.zeros(W.shape[0], np.float32)
        if ln is not None and args.fold_ln:
            W, b = ln_fold(W, b, g(ln + ".weight"), g(ln + ".bias"))
        put(dst + ".w", W, True); put(dst + ".b", b)
    def norm(dst, src, foldable):
        if not (foldable and args.fold_ln):
            put(dst + ".g", g(src + ".weight")); put(dst + ".b", g(src + ".bias"))
    for f in ("1", "2"):
        norm(o + f"ffn{f}.ln", f"norm_feed_forward{f}", True)
        lin(o + f"ffn{f}.l1", f"feed_forward{f}.linear1", ln=f"norm_feed_forward{f}")
        lin(o + f"ffn{f}.l2", f"feed_forward{f}.linear2", scale=0.5)
    norm(o + "att.ln", "norm_self_att", True)
    lin(o + "att.q", "self_attn.linear_q", ln="norm_self_att", scale=1 / math.sqrt(dk))
    lin(o + "att.k", "self_attn.linear_k", ln="norm_self_att")
    lin(o + "att.v", "self_attn.linear_v", ln="norm_self_att")
    lin(o + "att.o", "self_attn.linear_out")
    put(o + "att.pos.w", g("self_attn.linear_pos.weight"), True)
    put(o + "att.u", g("self_attn.pos_bias_u") / math.sqrt(dk))
    put(o + "att.v_bias", g("self_attn.pos_bias_v") / math.sqrt(dk))
    norm(o + "conv.ln", "norm_conv", True)
    lin(o + "conv.pw1", "conv.pointwise_conv1", ln="norm_conv")
    s = g("conv.batch_norm.weight") / np.sqrt(g("conv.batch_norm.running_var") + 1e-5)
    put(o + "conv.dw.w", (g("conv.depthwise_conv.weight").reshape(d, K) * s[:, None]).T)  # stored [k][c]
    dwb = sd.get(p + "conv.depthwise_conv.bias")  # absent when the encoder has use_bias: false
    put(o + "conv.dw.b", (-g("conv.batch_norm.running_mean") + (dwb if dwb is not None else 0)) * s
        + g("conv.batch_norm.bias"))
    lin(o + "conv.pw2", "conv.pointwise_conv2")
    norm(o + "out.ln", "norm_out", False)
hd = "ctc_decoder." if HYB else "decoder."
if HYB:
    put("dec.w", sd[hd + "decoder_layers.0.weight"].reshape(len(vocab) + 1, d), True)
    put("dec.b", sd[hd + "decoder_layers.0.bias"])
else:
    # TDT-only checkpoint (no CTC head). The engine's format always carries a CTC matrix and TDT decoding never
    # reads it, so it is written as zeros: correct, and a stray CTC decode gives blank rather than noise.
    put("dec.w", np.zeros((len(vocab) + 1, d), np.float32), True)
    put("dec.b", np.zeros(len(vocab) + 1, np.float32))

TDT_H = TDT_J = 0
if args.tdt:
    assert "joint" in cfg, "--tdt needs a checkpoint with a joint network"
    jc, pc = cfg["joint"], cfg["decoder"]["prednet"]
    assert list(jc["vocabulary"]) == vocab and cfg["decoder"].get("blank_as_pad", True)
    NL = int(pc.get("pred_rnn_layers", 1))
    assert NL in (1, 2) and jc["jointnet"]["activation"] == "relu" and cfg["decoding"]["model_type"] == "tdt"
    durs = [int(x) for x in cfg["decoding"]["durations"]]
    assert durs == list(cfg["model_defaults"].get("tdt_durations", durs)) and all(0 <= x <= 255 for x in durs)
    msym = int(cfg["decoding"]["greedy"]["max_symbols"])
    TDT_H, TDT_J = pc["pred_hidden"], jc["jointnet"]["joint_hidden"]
    V1 = len(vocab) + 1
    emb = sd["decoder.prediction.embed.weight"].astype(np.float64)        # (V+1, H); row V (blank) is the zero pad
    assert emb.shape == (V1, TDT_H) and not emb[-1].any()
    lstm = "decoder.prediction.dec_rnn.lstm."
    gx = emb @ sd[lstm + "weight_ih_l0"].astype(np.float64).T + sd[lstm + "bias_ih_l0"] + sd[lstm + "bias_hh_l0"]
    put("tdt.gx", gx, True)
    put("tdt.whh.w", sd[lstm + "weight_hh_l0"], True)
    if NL == 2:  # layer 2 takes layer 1's hidden state, so it is a plain [4H][H] matrix, not a token table
        put("tdt.l2.gx.w", sd[lstm + "weight_ih_l1"], True)
        put("tdt.l2.gx.b", sd[lstm + "bias_ih_l1"] + sd[lstm + "bias_hh_l1"])
        put("tdt.l2.whh.w", sd[lstm + "weight_hh_l1"], True)
    for dst, src in (("pred", "pred"), ("enc", "enc"), ("out", "joint_net.2")):
        put(f"tdt.{dst}.w", sd[f"joint.{src}.weight"], True); put(f"tdt.{dst}.b", sd[f"joint.{src}.bias"])
    assert T["tdt.out.w"][0].shape == (V1 + len(durs), TDT_J)

# ------------------------------------------------------------------ quantization
def q8(W):
    s = np.abs(W).max(1, keepdims=True) / 127.0; s[s == 0] = 1
    return np.clip(np.round(W / s), -127, 127).astype(np.int8), s.astype(np.float32), W.shape[1]

FALLBACK = []
def pick_group(name, Kd, G):
    if Kd % G == 0: return G
    if args.strict_group: raise SystemExit(f"{name}: K={Kd} is not a multiple of --group {G} (--strict-group)")
    if Kd % 16: raise SystemExit(f"{name}: K={Kd} is not a multiple of 16")
    FALLBACK.append((name, Kd)); return 16

def q4(W, G, name=""):
    N, Kd = W.shape
    G = pick_group(name, Kd, G)
    Wg = W.reshape(N, Kd // G, G)
    amax = np.abs(Wg).max(2, keepdims=True); amax[amax == 0] = 1e-8
    best_s, best_e = None, None
    for f in np.linspace(0.70, 1.0, 16):  # per-group MSE-optimal clipping search
        s = (amax * f / 7.0).astype(np.float16).astype(np.float32)
        e = ((np.clip(np.round(Wg / s), -8, 7) * s - Wg) ** 2).sum(2, keepdims=True)
        if best_e is None: best_s, best_e = s, e
        else:
            m = e < best_e; best_s = np.where(m, s, best_s); best_e = np.where(m, e, best_e)
    qv = np.clip(np.round(Wg / best_s), -8, 7).astype(np.int8).reshape(N, Kd)
    lo, hi = (qv[:, 0::2] & 0xF).astype(np.uint8), (qv[:, 1::2] & 0xF).astype(np.uint8)
    return (lo | (hi << 4)).astype(np.uint8), best_s.reshape(N, Kd // G).astype(np.float16), G

HESS = {}
if args.gptq and args.quant == "q4":
    import sys as _s, os as _o
    _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))
    import gptq as GP
    HESS = GP.collect_hessians(args.nemo_dir, args.gptq, n_utts=args.gptq_utts, fold_ln=args.fold_ln,
                               f32=args.gptq_f32_hessian)
    print(f"GPTQ: collected {len(HESS)} Hessians from {args.gptq_utts} utterances of {args.gptq}")

def q4_any(name, W, G):
    if name in HESS:
        G = pick_group(name, W.shape[1], G)
        qv, s = GP.gptq_q4(W, HESS[name].numpy(), G)
        lo, hi = (qv[:, 0::2] & 0xF).astype(np.uint8), (qv[:, 1::2] & 0xF).astype(np.uint8)
        return (lo | (hi << 4)).astype(np.uint8), s, G
    return q4(W, G, name)

# ------------------------------------------------------------------ write
hp = [L, d, H, e["ff_expansion_factor"] * d, K, NMEL, 512, 160, 400, len(vocab), len(vocab), C,
      1 if args.fold_ln else 0, SUBT, TDT_H, TDT_J]
entries, blobs = [], []
off = 0
def add_blob(b):
    global off
    off = (off + 63) & ~63; start = off; blobs.append((start, b)); off += len(b); return start

stats = {"f32": 0, "f16": 0, "i8": 0, "q4": 0}
for name, (a, quant) in T.items():
    if quant and args.quant == "f16" and not any(s in name for s in keep):
        h = a.astype(np.float16)
        assert np.isfinite(h).all(), f"{name}: f16 overflow"
        stats["f16"] += a.size
        o1 = add_blob(h.tobytes()); entries.append((name, 4, a.shape, 0, o1, h.nbytes, 0, 0))
    elif quant and args.quant != "f32" and not any(s in name for s in keep):
        if args.quant == "q8" or any(s in name for s in keep8) or name.startswith("tdt."):
            qv, s, G = q8(a); dt = 1
        else:
            qv, s, G = q4_any(name, a, args.group); dt = 2
        stats["i8" if dt == 1 else "q4"] += a.size
        o1 = add_blob(qv.tobytes()); o2 = add_blob(s.tobytes())
        entries.append((name, dt, a.shape, G, o1, qv.nbytes, o2, s.nbytes))
    else:
        stats["f32"] += a.size
        o1 = add_blob(a.tobytes()); entries.append((name, 0, a.shape, 0, o1, a.nbytes, 0, 0))
vb = b"\0".join(t.encode() for t in vocab) + b"\0"
o1 = add_blob(vb); entries.append(("vocab", 3, (len(vb),), 0, o1, len(vb), 0, 0))
if args.tdt:
    cb = bytes([msym, len(durs)] + durs)
    o1 = add_blob(cb); entries.append(("tdt.cfg", 3, (len(cb),), 0, o1, len(cb), 0, 0))

hdr = struct.pack("<4sII16I", b"TSTT", 2 if args.tdt else 1, len(entries), *hp)
dir_size = 128 * len(entries)
base = (len(hdr) + dir_size + 63) & ~63
with open(args.out, "wb") as f:
    f.write(hdr)
    for name, dt, shape, G, o1, n1, o2, n2 in entries:
        sh = list(shape) + [1] * (4 - len(shape))
        f.write(struct.pack("<64sII4III QQQQ".replace(" ", ""), name.encode(), dt, len(shape), *sh, G, 0,
                            base + o1, n1, (base + o2) if n2 else 0, n2))
    f.write(b"\0" * (base - f.tell()))
    for start, b in blobs:
        f.write(b"\0" * (base + start - f.tell())); f.write(b)
if FALLBACK:
    ks = sorted({k for _, k in FALLBACK})
    print(f"NOTE: {len(FALLBACK)} int4 matrices use group 16 because K in {ks} is not a multiple of --group {args.group}:"
          f" {', '.join(n for n, _ in FALLBACK[:6])}{', ...' if len(FALLBACK) > 6 else ''}")
print(f"wrote {args.out}: {len(entries)} tensors, params f32={stats['f32']} f16={stats['f16']} i8={stats['i8']} q4={stats['q4']}, "
      f"{(base + off) / 1e6:.2f} MB")
