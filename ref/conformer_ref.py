"""Minimal plain-PyTorch re-implementation of NVIDIA NeMo stt_en_conformer_ctc_small (inference only).
Also FastConformer hybrid TDT/CTC (e.g. parakeet-tdt_ctc-110m): dw_striding x8 subsampling, optional xscaling, the
auxiliary CTC head under ctc_decoder.*, and the TDT head (prediction LSTM decoder.*, joint.*) with NeMo's greedy TDT
decoding (tdt_greedy).

Written from NeMo 2.4.0 source (features.py, conformer_encoder.py, multi_head_attention.py,
conformer_modules.py, subsampling.py, conv_asr.py); TDT from NeMo main (rnnt.py RNNTDecoder / RNNTJoint,
rnnt_greedy_decoding.py GreedyTDTInfer._greedy_decode, transducer_decoding/tdt_label_looping.py). Loads the .nemo state dict with strict=True.
Batch size 1, full context, no masking needed.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml


# ---------------------------------------------------------------- front-end
class Featurizer(nn.Module):
    """NeMo FilterbankFeatures with the model's config (no dither, pad_to=0, per_feature norm)."""

    def __init__(self, nmel=80):
        super().__init__()
        self.register_buffer("window", torch.zeros(400))  # hann periodic=False (from checkpoint)
        self.register_buffer("fb", torch.zeros(1, nmel, 257))  # slaney mel (from checkpoint); nmel from the config
        self.n_fft, self.hop, self.win = 512, 160, 400

    def forward(self, x):  # x: float32 (L,) in [-1, 1]
        L = x.shape[0]
        T = L // self.hop + 1  # get_seq_len with center padding
        x = torch.cat((x[:1], x[1:] - 0.97 * x[:-1]))
        s = torch.stft(x[None], n_fft=self.n_fft, hop_length=self.hop, win_length=self.win,
                       center=True, window=self.window, return_complex=True)  # pad_mode=reflect
        p = torch.view_as_real(s).pow(2).sum(-1).sqrt().pow(2.0)  # NeMo: sqrt then pow(mag_power)
        m = torch.log(torch.matmul(self.fb, p) + 2 ** -24)[0]  # (80, T)
        m = m[:, :T]
        mean = m.mean(dim=1, keepdim=True)
        std = torch.sqrt(((m - mean) ** 2).sum(dim=1, keepdim=True) / (T - 1)) + 1e-5
        return (m - mean) / std


# ---------------------------------------------------------------- encoder
class ConvSubsampling(nn.Module):
    def __init__(self, d=176, feat_in=80):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(1, d, 3, 2, 1), nn.ReLU(), nn.Conv2d(d, d, 3, 2, 1), nn.ReLU())
        self.out = nn.Linear(d * (feat_in // 4), d)

    def forward(self, x):  # (T, 80)
        x = self.conv(x[None, None])  # (1, C, T', F')
        b, c, t, f = x.shape
        return self.out(x.transpose(1, 2).reshape(b, t, c * f))[0]  # (T', d)


class DwStridingSubsampling(nn.Module):
    """NeMo ConvSubsampling 'dw_striding' (FastConformer): Conv2d(1,C,3,s2,p1), ReLU, then twice
    [depthwise Conv2d(C,C,3,s2,p1,groups=C), pointwise Conv2d(C,C,1), ReLU]; Linear(C*F/8 -> d)."""
    def __init__(self, d, C, feat_in=80):  # feat_in = mel bins; the Linear input is C * feat_in / 8
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(1, C, 3, 2, 1), nn.ReLU(),
                                  nn.Conv2d(C, C, 3, 2, 1, groups=C), nn.Conv2d(C, C, 1), nn.ReLU(),
                                  nn.Conv2d(C, C, 3, 2, 1, groups=C), nn.Conv2d(C, C, 1), nn.ReLU())
        self.out = nn.Linear(C * (feat_in // 8), d)

    def forward(self, x):  # (T, 80)
        x = self.conv(x[None, None])
        b, c, t, f = x.shape
        return self.out(x.transpose(1, 2).reshape(b, t, c * f))[0]


class FFN(nn.Module):
    def __init__(self, d, dff):
        super().__init__()
        self.linear1, self.linear2 = nn.Linear(d, dff), nn.Linear(dff, d)

    def forward(self, x):
        return self.linear2(F.silu(self.linear1(x)))


class ConvModule(nn.Module):
    def __init__(self, d, k=31):
        super().__init__()
        self.pointwise_conv1 = nn.Conv1d(d, 2 * d, 1)
        self.depthwise_conv = nn.Conv1d(d, d, k, padding=(k - 1) // 2, groups=d)
        self.batch_norm = nn.BatchNorm1d(d)
        self.pointwise_conv2 = nn.Conv1d(d, d, 1)

    def forward(self, x):  # (T, d)
        x = x.t()[None]
        x = F.glu(self.pointwise_conv1(x), dim=1)
        x = F.silu(self.batch_norm(self.depthwise_conv(x)))
        return self.pointwise_conv2(x)[0].t()


class RelPosMHA(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h, self.dk = h, d // h
        self.linear_q, self.linear_k, self.linear_v, self.linear_out = (nn.Linear(d, d) for _ in range(4))
        self.linear_pos = nn.Linear(d, d, bias=False)
        self.pos_bias_u = nn.Parameter(torch.zeros(h, self.dk))
        self.pos_bias_v = nn.Parameter(torch.zeros(h, self.dk))

    @staticmethod
    def rel_shift(x):  # verbatim NeMo
        b, h, qlen, pos_len = x.size()
        x = F.pad(x, pad=(1, 0))
        x = x.view(b, h, -1, qlen)
        return x[:, :, 1:].view(b, h, qlen, pos_len)

    def forward(self, x, pos_emb):  # x (T, d), pos_emb (2T-1, d)
        T = x.shape[0]
        q = self.linear_q(x).view(T, self.h, self.dk)
        k = self.linear_k(x).view(T, self.h, self.dk).transpose(0, 1)
        v = self.linear_v(x).view(T, self.h, self.dk).transpose(0, 1)
        p = self.linear_pos(pos_emb).view(-1, self.h, self.dk).transpose(0, 1)
        qu = (q + self.pos_bias_u).transpose(0, 1)
        qv = (q + self.pos_bias_v).transpose(0, 1)
        ac = qu @ k.transpose(-2, -1)
        bd = self.rel_shift((qv @ p.transpose(-2, -1))[None])[0][:, :, :T]
        att = torch.softmax((ac + bd) / math.sqrt(self.dk), dim=-1)
        return self.linear_out((att @ v).transpose(0, 1).reshape(T, -1))


class ConformerLayer(nn.Module):
    def __init__(self, d, h, dff, k):
        super().__init__()
        self.norm_feed_forward1, self.feed_forward1 = nn.LayerNorm(d), FFN(d, dff)
        self.norm_conv, self.conv = nn.LayerNorm(d), ConvModule(d, k)
        self.norm_self_att, self.self_attn = nn.LayerNorm(d), RelPosMHA(d, h)
        self.norm_feed_forward2, self.feed_forward2 = nn.LayerNorm(d), FFN(d, dff)
        self.norm_out = nn.LayerNorm(d)

    def forward(self, x, pos_emb):
        x = x + 0.5 * self.feed_forward1(self.norm_feed_forward1(x))
        x = x + self.self_attn(self.norm_self_att(x), pos_emb)
        x = x + self.conv(self.norm_conv(x))
        x = x + 0.5 * self.feed_forward2(self.norm_feed_forward2(x))
        return self.norm_out(x)


def rel_pos_emb(T, d):
    """NeMo RelPositionalEncoding: positions T-1 ... -(T-1), interleaved sin/cos."""
    pos = torch.arange(T - 1, -T, -1, dtype=torch.float32)[:, None]
    div = torch.exp(torch.arange(0, d, 2, dtype=torch.float32) * -(math.log(10000.0) / d))
    pe = torch.zeros(2 * T - 1, d)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


class Encoder(nn.Module):
    def __init__(self, n_layers=16, d=176, h=4, ff=4, k=31, subsampling="striding", C=None, xscaling=True, feat_in=80):
        super().__init__()
        self.d = d
        self.xscale = math.sqrt(d) if xscaling else 1.0
        if subsampling == "striding":
            self.pre_encode = ConvSubsampling(d)
        elif subsampling == "dw_striding":
            self.pre_encode = DwStridingSubsampling(d, C, feat_in)
        else:
            raise ValueError(f"unsupported subsampling {subsampling}")
        self.layers = nn.ModuleList(ConformerLayer(d, h, ff * d, k) for _ in range(n_layers))


class Decoder(nn.Module):
    def __init__(self, d=176, n_classes=1025):
        super().__init__()
        self.decoder_layers = nn.Sequential(nn.Conv1d(d, n_classes, 1))


class Prediction(nn.Module):
    """NeMo RNNTDecoder (blank_as_pad): embedding (vocab + 1 rows, the blank row is padding = zeros), 1-layer LSTM."""
    def __init__(self, V, H, layers=1):
        super().__init__()
        self.prediction = nn.ModuleDict({"embed": nn.Embedding(V + 1, H, padding_idx=V), "dec_rnn": nn.Module()})
        self.prediction["dec_rnn"].lstm = nn.LSTM(H, H, layers)

    def step(self, label, state):
        """label None = start of sequence (NeMo feeds a zero vector); state None = zero state. Returns (g, state)."""
        H = self.prediction["embed"].embedding_dim
        y = torch.zeros(1, 1, H) if label is None else self.prediction["embed"](torch.tensor([[label]]))
        g, state = self.prediction["dec_rnn"].lstm(y, state)
        return g[0, 0], state


class Joint(nn.Module):
    """NeMo RNNTJoint: relu(enc(f) + pred(g)) -> Linear(joint_hidden -> vocab + 1 + n_durations)."""
    def __init__(self, d, H, J, n_out):
        super().__init__()
        self.enc, self.pred = nn.Linear(d, J), nn.Linear(H, J)
        self.joint_net = nn.Sequential(nn.ReLU(), nn.Dropout(0.0), nn.Linear(J, n_out))

    def forward(self, f, g):
        return self.joint_net(self.enc(f) + self.pred(g))


class ConformerCTC(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        e = cfg["encoder"]
        self.hybrid = "aux_ctc" in cfg  # hybrid TDT/RNNT+CTC: use the auxiliary CTC head (ctc_decoder.*)
        # TDT-only checkpoints (SraVaani-1.5, parakeet-tdt) have no CTC head: their vocabulary is in cfg["joint"].
        self.tdt_only = not self.hybrid and "vocabulary" not in cfg["decoder"]
        dec_cfg = cfg["aux_ctc"]["decoder"] if self.hybrid else (cfg["joint"] if self.tdt_only else cfg["decoder"])
        self.vocab = list(dec_cfg["vocabulary"])
        self.blank = len(self.vocab)
        self.preprocessor = nn.Module()
        nmel = cfg["preprocessor"]["features"]  # 80 for parakeet-tdt_ctc-110m, 128 for SraVaani-1.5
        self.preprocessor.featurizer = Featurizer(nmel)
        assert e.get("subsampling_factor", 4) == {"striding": 4, "dw_striding": 8}[e.get("subsampling", "striding")]
        self.encoder = Encoder(e["n_layers"], e["d_model"], e["n_heads"], e["ff_expansion_factor"], e["conv_kernel_size"],
                               e.get("subsampling", "striding"), e.get("subsampling_conv_channels"), e.get("xscaling", True), nmel)
        dec = Decoder(e["d_model"], self.blank + 1)
        if self.hybrid:
            self.ctc_decoder = dec
            jc, pc = cfg["joint"], cfg["decoder"]["prednet"]
            assert list(jc["vocabulary"]) == self.vocab and cfg["decoder"].get("blank_as_pad", True)
            assert pc.get("pred_rnn_layers", 1) == 1 and jc["jointnet"]["activation"] == "relu"
            self.durations = list(cfg["model_defaults"]["tdt_durations"])
            self.max_symbols = cfg["decoding"]["greedy"]["max_symbols"]
            H, J = pc["pred_hidden"], jc["jointnet"]["joint_hidden"]
            self.decoder = Prediction(self.blank, H)
            self.joint = Joint(e["d_model"], H, J, self.blank + 1 + len(self.durations))
        elif self.tdt_only:
            jc, pc = cfg["joint"], cfg["decoder"]["prednet"]
            self.durations = list(cfg["model_defaults"]["tdt_durations"])
            self.max_symbols = cfg["decoding"]["greedy"]["max_symbols"]
            H, J = pc["pred_hidden"], jc["jointnet"]["joint_hidden"]
            self.decoder = Prediction(self.blank, H)
            self.joint = Joint(e["d_model"], H, J, self.blank + 1 + len(self.durations))
        else:
            self.decoder = dec

    def head(self):
        return self.ctc_decoder if self.hybrid else self.decoder

    @torch.no_grad()
    def forward(self, audio=None, mel=None, dump=None):
        """audio: float32 (L,) in [-1,1]; or mel (80, T). Returns log-probs (T', 1025).
        If dump is a dict, intermediate activations are stored in it."""
        if mel is None:
            mel = self.preprocessor.featurizer(audio)
        if dump is not None:
            dump["mel"] = mel
        x = self.encoder.pre_encode(mel.t()) * self.encoder.xscale
        if dump is not None:
            dump["sub"] = x
        pe = rel_pos_emb(x.shape[0], self.encoder.d)
        for i, layer in enumerate(self.encoder.layers):
            x = layer(x, pe)
            if dump is not None:
                dump[f"l{i:02d}"] = x
        if self.tdt_only:
            return None  # TDT-only: the encoder output is what tdt_greedy needs; there is no CTC logits head
        logits = self.head().decoder_layers(x.t()[None])[0].t()
        if dump is not None:
            dump["logits"] = logits
        return torch.log_softmax(logits, dim=-1)

    @torch.no_grad()
    def tdt_greedy(self, enc):
        """NeMo GreedyTDTInfer._greedy_decode for one utterance (blank = len(vocab), SOS = zero input and state).
        enc: encoder output (T', d). Returns token ids. Equivalent to the default greedy_batch (label-looping) decoder:
        a blank with duration 0 advances one frame (label looping forces it; the frame loop gets there by repeating the
        identical blank step until max_symbols), and max_symbols zero-duration steps on one frame force one frame."""
        T, nd = enc.shape[0], len(self.durations)
        out, state, last = [], None, None
        t = 0
        while t < T:
            f = enc[t]
            symbols, skip = 0, 0
            while symbols < self.max_symbols:
                g, state_new = self.decoder.step(last, state)
                logits = self.joint(f, g)
                k = int(logits[:-nd].argmax())
                skip = self.durations[int(logits[-nd:].argmax())]
                if k != self.blank:
                    out.append(k)
                    state, last = state_new, k
                symbols += 1
                t += skip
                if skip != 0:
                    break
            if skip == 0:  # symbol budget ran out on a zero-duration prediction
                t += 1
        return out

    def detok(self, ids):
        return "".join(self.vocab[i] for i in ids).replace("▁", " ").strip()

    @torch.no_grad()
    def encode(self, audio):
        """Encoder output (T', d) for float32 audio (L,)."""
        d = {}
        self(audio, dump=d)
        return d[f"l{len(self.encoder.layers) - 1:02d}"]

    def greedy(self, logp):
        ids = logp.argmax(-1).tolist()
        out, prev = [], None
        for i in ids:
            if i != prev and i != self.blank:
                out.append(i)
            prev = i
        return "".join(self.vocab[i] for i in out).replace("▁", " ").strip()


def load(nemo_dir):
    cfg = yaml.safe_load(open(f"{nemo_dir}/model_config.yaml"))
    m = ConformerCTC(cfg)
    sd = torch.load(f"{nemo_dir}/model_weights.ckpt", map_location="cpu", weights_only=True)
    # num_batches_tracked is unused at inference; encoder.pos_enc.pe is the NeMo relative-position table, which
    # this reference computes itself (rel_pos_emb), so it is not a parameter here.
    sd = {k: v for k, v in sd.items() if not k.endswith("num_batches_tracked") and k != "encoder.pos_enc.pe"}
    m.load_state_dict(sd, strict=True)
    return m.eval()
