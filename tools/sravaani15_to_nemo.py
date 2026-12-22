"""Build a NeMo-style directory (model_config.yaml + model_weights.ckpt) from the SraVaani-1.5
TorchScript export, so tools/convert.py can read it.

Input: the downloaded model-asr.fp16.ts, preproc.pt, tokenizer.model (all read-only).
Output: <out_dir>/model_config.yaml and <out_dir>/model_weights.ckpt.
Mapping: decoder_joint.decoder.* -> decoder.*, decoder_joint.joint.* -> joint.*,
preprocessor window/fb taken from preproc.pt. Encoder names are already NeMo names.
Architecture values are read from tensor shapes (17 layers, 8 heads, conv kernel 9, 256 subsampling channels).
"""
import sys, torch, yaml, sentencepiece as spm

SRC = "/code/whistle-android/models/indic/sravaani-1.5-src"
OUT = sys.argv[1]

m = torch.jit.load(f"{SRC}/model-asr.fp16.ts", map_location="cpu")
sd_ts = {k: v for k, v in m.state_dict().items() if not k.endswith("num_batches_tracked")}
pre = torch.load(f"{SRC}/preproc.pt", map_location="cpu", weights_only=False)
p = pre["params"]

ckpt = {}
for k, v in sd_ts.items():
    if k.startswith("decoder_joint.decoder."):
        ckpt["decoder." + k[len("decoder_joint.decoder."):]] = v.float()
    elif k.startswith("decoder_joint.joint."):
        ckpt["joint." + k[len("decoder_joint.joint."):]] = v.float()
    else:
        ckpt[k] = v.float()
ckpt["preprocessor.featurizer.window"] = pre["window"].float()
ckpt["preprocessor.featurizer.fb"] = pre["fb"].float()
torch.save(ckpt, f"{OUT}/model_weights.ckpt")

sp = spm.SentencePieceProcessor(model_file=f"{SRC}/tokenizer.model")
vocab = [sp.id_to_piece(i) for i in range(sp.get_piece_size())]
assert len(vocab) == 16384
durations = [0, 1, 2, 3, 4]

cfg = {
    "encoder": {
        "d_model": 1024, "n_heads": 8, "n_layers": 17, "conv_kernel_size": 9,
        "ff_expansion_factor": 4, "subsampling": "dw_striding", "subsampling_factor": 8,
        "subsampling_conv_channels": 256, "self_attention_model": "rel_pos",
        "att_context_size": [-1, -1], "conv_norm_type": "batch_norm", "causal_downsampling": False,
    },
    "preprocessor": {
        "n_fft": p["n_fft"], "window_size": p["win_length"] / 16000, "window_stride": p["hop_length"] / 16000,
        "normalize": "per_feature", "features": 128, "frame_splicing": 1,
    },
    "decoder": {
        "prednet": {"pred_hidden": 640, "pred_rnn_layers": 1},
        "blank_as_pad": True,
    },
    "joint": {
        "vocabulary": vocab,
        "jointnet": {"joint_hidden": 640, "activation": "relu"},
    },
    "decoding": {
        "model_type": "tdt", "durations": durations,
        "greedy": {"max_symbols": 10},
    },
    "model_defaults": {"tdt_durations": durations},
}
with open(f"{OUT}/model_config.yaml", "w") as f:
    yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
print("wrote", len(ckpt), "tensors and config to", OUT)
