"""TDT decoding parity: C engine vs the PyTorch reference (ref/conformer_ref.py, NeMo's greedy TDT loop ported).
Usage: python tools/tdt_parity.py "BINARY [engine flags]" MODEL.tstt (wav... | -l list.tsv) [--e2e]
  (TSTT_NEMO=dir: reference checkpoint, default models/pk110/nemo)
For every file the C engine runs with --dump; the reference TDT decoder is then run on the C engine's own encoder output
(last layer dump), which isolates the decoder (prediction LSTM, joint, greedy loop) from encoder float noise.
--e2e also runs the full PyTorch reference (front-end + encoder + decoder) and compares with that.
Prints the files whose transcripts differ and the identity counts."""
import os, subprocess, sys, tempfile
import numpy as np, soundfile as sf, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ref"))
import conformer_ref as R

torch.set_num_threads(1)
args = sys.argv[1:]
e2e = "--e2e" in args
args = [a for a in args if a != "--e2e"]
binary, model, rest = args[0], args[1], args[2:]
if rest and rest[0] == "-l":
    wavs = [l.rstrip("\n").split("\t")[1] for l in open(rest[1])]
else:
    wavs = rest
m = R.load(os.environ.get("TSTT_NEMO", "models/pk110/nemo"))
last = f"l{len(m.encoder.layers) - 1:02d}"
d = m.encoder.d
same_dec = same_e2e = 0
for w in wavs:
    with tempfile.TemporaryDirectory() as td:
        hyp = subprocess.run(binary.split() + ["-m", model, "--dump", td, w], capture_output=True, text=True,
                             check=True).stdout.rstrip("\n")
        enc = torch.from_numpy(np.fromfile(os.path.join(td, last + ".f32"), dtype=np.float32).reshape(-1, d))
    ref_dec = m.detok(m.tdt_greedy(enc))
    same_dec += hyp == ref_dec
    if hyp != ref_dec:
        print(f"{os.path.basename(w)}: decoder differs\n  C  : {hyp}\n  ref: {ref_dec}")
    if e2e:
        a, _ = sf.read(w, dtype="int16")
        ref = m.detok(m.tdt_greedy(m.encode(torch.from_numpy(a.astype(np.float32) / 32768.0))))
        same_e2e += hyp == ref
        if hyp != ref:
            print(f"{os.path.basename(w)}: end-to-end differs\n  C  : {hyp}\n  ref: {ref}")
print(f"identical transcripts, reference decoder on the C encoder output: {same_dec}/{len(wavs)}")
if e2e:
    print(f"identical transcripts, full reference: {same_e2e}/{len(wavs)}")
