"""GPTQ (Frantar et al. 2022) for the 4-bit per-group weights, used by tools/convert.py --gptq CALIB.tsv.

Collects, with the PyTorch reference, the input second-moment matrix H = sum x x^T of every quantized matrix *in the
converter's layout* (LayerNorm-folded inputs are the un-affined normalized x; conv2 inputs are im2col patches in
[kh][kw][cin] order; sub.out inputs in [f][c] order). Calibrate on dev data only, never on test sets.
"""
import math, os, sys
import numpy as np, soundfile as sf, torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ref"))
import conformer_ref as R


@torch.no_grad()
def collect_hessians(nemo_dir, calib_tsv, n_utts=128, fold_ln=True, conv2_row_frac=0.1, seed=0, f32=False):
    """f32=True accumulates H in float32 (half the memory; used for the 110M model on an 8 GB machine)."""
    m = R.load(nemo_dir)
    torch.set_num_threads(max(1, os.cpu_count() // 2))
    H, hooks = {}, []
    g = torch.Generator().manual_seed(seed)

    def acc(name, x):
        x = x.reshape(-1, x.shape[-1])
        x = x.float() if f32 else x.double()
        H[name] = H.get(name, 0) + x.t() @ x

    def ln_hook(names):
        def f(mod, inp, out):
            x = inp[0]
            xh = F.layer_norm(x, x.shape[-1:], None, None, mod.eps) if fold_ln else out
            for n in names: acc(n, xh)
        return f

    def in_hook(name, transform=None):
        def f(mod, inp, out):
            x = inp[0]
            acc(name, transform(x) if transform else x)
        return f

    enc = m.encoder
    # subsampling
    def conv2_patches(x):  # x (1, C, T1, F1) -> patches (rows, 9*C) ordered [kh][kw][cin]
        C = x.shape[1]
        p = F.unfold(x, 3, padding=1, stride=2)[0].t()  # (L, C*9) ordered (cin, kh, kw)
        p = p.reshape(-1, C, 9).transpose(1, 2).reshape(-1, 9 * C)
        keep = torch.rand(p.shape[0], generator=g) < conv2_row_frac
        return p[keep]
    if isinstance(enc.pre_encode, R.DwStridingSubsampling):  # FastConformer: pointwise 1x1 convs conv[3], conv[6]
        chan_rows = lambda x: x[0].permute(1, 2, 0).reshape(-1, x.shape[1])  # (1, C, T, F) -> (T*F, C)
        hooks.append(enc.pre_encode.conv[3].register_forward_hook(in_hook("sub.pw2.w", chan_rows)))
        hooks.append(enc.pre_encode.conv[6].register_forward_hook(in_hook("sub.pw3.w", chan_rows)))
        Csub = enc.pre_encode.conv[0].out_channels
    else:
        hooks.append(enc.pre_encode.conv[2].register_forward_hook(in_hook("sub.conv2.w", conv2_patches)))
        Csub = enc.d
    def sub_out_perm(x):  # (1, T, C*F2) in c*F2+f order -> f*C+c
        C = Csub; F2 = x.shape[-1] // C
        return x.reshape(-1, C, F2).transpose(1, 2).reshape(-1, C * F2)
    hooks.append(enc.pre_encode.out.register_forward_hook(in_hook("sub.out.w", sub_out_perm)))
    for i, L in enumerate(enc.layers):
        o = f"l{i}."
        for f_, ffn, norm in (("1", L.feed_forward1, L.norm_feed_forward1), ("2", L.feed_forward2, L.norm_feed_forward2)):
            hooks.append(norm.register_forward_hook(ln_hook([o + f"ffn{f_}.l1.w"])))
            hooks.append(ffn.linear2.register_forward_hook(in_hook(o + f"ffn{f_}.l2.w")))
        hooks.append(L.norm_self_att.register_forward_hook(ln_hook([o + "att.q.w", o + "att.k.w", o + "att.v.w"])))
        hooks.append(L.self_attn.linear_out.register_forward_hook(in_hook(o + "att.o.w")))
        hooks.append(L.self_attn.linear_pos.register_forward_hook(in_hook(o + "att.pos.w")))
        hooks.append(L.norm_conv.register_forward_hook(ln_hook([o + "conv.pw1.w"])))
        hooks.append(L.conv.pointwise_conv2.register_forward_hook(in_hook(o + "conv.pw2.w", lambda x: x[0].t())))
    hooks.append(m.head().decoder_layers[0].register_forward_hook(in_hook("dec.w", lambda x: x[0].t())))
    n = 0
    for line in open(calib_tsv):
        if n >= n_utts:
            break
        path = line.split("\t")[1]
        a, _ = sf.read(path, dtype="int16")
        m(torch.from_numpy(a.astype(np.float32) / 32768.0))
        n += 1
    for h in hooks:
        h.remove()
    if not fold_ln:
        raise NotImplementedError("GPTQ path assumes --fold-ln")
    return H


def gptq_q4(W, H, G, damp=0.01, block=128):
    """W (N, K) float32 numpy, H (K, K). Returns int8 values in [-8, 7] (N, K) and float16 scales (N, K//G)."""
    W = torch.tensor(W, dtype=torch.float64).clone()
    H = torch.tensor(H, dtype=torch.float64).clone()
    N, K = W.shape
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    H = (H + H.t()) / 2
    for attempt in range(4):  # float32-accumulated Hessians can be slightly indefinite: retry with 10x the damping
        Hd = H + damp * (10 ** attempt) * torch.mean(torch.diag(H)) * torch.eye(K, dtype=torch.float64)
        try:
            Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(Hd)), upper=True)
            break
        except torch._C._LinAlgError:
            if attempt == 3:
                raise
            print(f"GPTQ: H not positive definite (K={K}), damping x{10 ** (attempt + 1)}")
    assert block % G == 0 and K % G == 0
    Q = torch.zeros(N, K, dtype=torch.int8)
    S = torch.zeros(N, K // G, dtype=torch.float64)
    for b0 in range(0, K, block):
        b1 = min(b0 + block, K)
        W1 = W[:, b0:b1].clone(); E1 = torch.zeros_like(W1); Hi = Hinv[b0:b1, b0:b1]
        for j in range(b1 - b0):
            c = b0 + j
            if c % G == 0:  # this group's scale from the current error-updated weights (block is a multiple of G)
                grp = W1[:, j:j + G]
                amax = grp.abs().amax(1).clamp_min(1e-8)
                best, beste = None, None
                for f in np.linspace(0.70, 1.0, 16):
                    s = torch.tensor((amax * f / 7.0).numpy().astype(np.float16).astype(np.float64))
                    e = ((torch.clamp(torch.round(grp / s[:, None]), -8, 7) * s[:, None] - grp) ** 2).sum(1)
                    if best is None: best, beste = s, e
                    else: mk = e < beste; best = torch.where(mk, s, best); beste = torch.where(mk, e, beste)
                S[:, c // G] = best
            s = S[:, c // G]
            w = W1[:, j]
            q = torch.clamp(torch.round(w / s), -8, 7)
            Q[:, c] = q.to(torch.int8)
            err = (w - q * s) / Hi[j, j]
            W1[:, j:] -= err[:, None] * Hi[j, j:][None, :]
            E1[:, j] = err
        W[:, b1:] -= E1 @ Hinv[b0:b1, b1:]
    return Q.numpy(), S.numpy().astype(np.float16)
