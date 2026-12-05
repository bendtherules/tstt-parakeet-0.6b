"""Layer-by-layer activation parity: C engine (--dump) vs PyTorch reference.
Usage: python tools/parity.py "BINARY [engine flags]" MODEL.tstt wav [wav...]   (TSTT_NEMO=dir: reference checkpoint,
default models/nemo; e.g. TSTT_NEMO=models/pk110/nemo for parakeet-tdt_ctc-110m)   -> table of max abs err and max abs err / max|ref|"""
import os, subprocess, sys, tempfile
import numpy as np, soundfile as sf, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ref"))
import conformer_ref as R

torch.set_num_threads(1)
binary, model, wavs = sys.argv[1], sys.argv[2], sys.argv[3:]
m = R.load(os.environ.get("TSTT_NEMO", "models/nemo"))
names = ["mel", "sub"] + [f"l{i:02d}" for i in range(len(m.encoder.layers))] + ["logits"]
worst = {n: [0.0, 0.0, 0.0] for n in names}
same = 0
for w in wavs:
    a, _ = sf.read(w, dtype="int16")
    d = {}
    lp = m(torch.from_numpy(a.astype(np.float32) / 32768.0), dump=d)
    with tempfile.TemporaryDirectory() as td:
        hyp = subprocess.run(binary.split() + ["-m", model, "--dump", td, w], capture_output=True, text=True, check=True).stdout.strip()
        for n in names:
            ref = d[n].numpy()
            ref = ref.T if n == "mel" else ref
            c = np.fromfile(os.path.join(td, n + ".f32"), dtype=np.float32).reshape(ref.shape)
            e = float(np.abs(c - ref).max())
            worst[n][0] = max(worst[n][0], e)
            worst[n][1] = max(worst[n][1], e / float(np.abs(ref).max()))
            worst[n][2] = max(worst[n][2], float(np.sqrt(((c - ref) ** 2).mean() / (ref ** 2).mean())))
    same += hyp == m.greedy(lp)
print(f"{'tensor':8s} {'max_abs_err':>12s} {'err/max|ref|':>12s} {'rms_err/rms':>12s}   (worst over files)")
for n in names:
    print(f"{n:8s} {worst[n][0]:12.3e} {worst[n][1]:12.3e} {worst[n][2]:12.3e}")
print(f"identical transcripts: {same}/{len(wavs)}")
