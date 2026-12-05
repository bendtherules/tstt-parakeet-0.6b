"""Builds the idle demo of the web app: web/demo/dictation.m4a + web/demo/demo.json.

  python web/tools/make_demo.py DICTATION.wav ENGINE_WORDS.json [--end 21.5]

DICTATION.wav: the synthetic (TTS) doctor dictation recorded for the launch film. ENGINE_WORDS.json: tstt's own
output for it, [{word, t_appear, line_id, ...}], where t_appear is the time at which the engine first printed the word
when run on every 40 ms prefix of each line (Accurate model, build/tstt; nothing edited). The page replays those words
at those times. demo.json also carries 16 band levels per 40 ms frame of the audio so the cube moves with the voice
even when the clip is muted. Needs numpy + soundfile, and macOS afconvert for the AAC encode (Safari, Chrome and
Firefox all decode AAC in .m4a).
"""
import argparse
import json
import os
import subprocess
import tempfile

import numpy as np
import soundfile as sf

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "demo")

ap = argparse.ArgumentParser()
ap.add_argument("wav")
ap.add_argument("words")
ap.add_argument("--end", type=float, default=21.5, help="clip length in seconds (the demo loops)")
a = ap.parse_args()
os.makedirs(OUT, exist_ok=True)

x, sr = sf.read(a.wav, dtype="float32", always_2d=True)
x = x.mean(1)[: int(a.end * sr)]
fade = int(0.3 * sr)
x[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)

with tempfile.TemporaryDirectory() as tmp:
    w = os.path.join(tmp, "mono.wav")
    sf.write(w, x, sr, subtype="PCM_16")
    subprocess.run(["afconvert", "-f", "m4af", "-d", "aac@24000", "-b", "40000", "-c", "1", w,
                    os.path.join(OUT, "dictation.m4a")], check=True)

# 16 log-spaced bands, 100 Hz - 7 kHz, 40 ms hop, as one digit 0-9 each
hop, n = int(0.04 * sr), 2048
edges = np.geomspace(100, 7000, 17)
freqs = np.fft.rfftfreq(n, 1 / sr)
win = np.hanning(n)
frames = []
for i in range(0, len(x), hop):
    seg = x[i:i + n]
    seg = np.pad(seg, (0, n - len(seg)))
    p = np.abs(np.fft.rfft(seg * win)) ** 2
    frames.append([10 * np.log10(p[(freqs >= lo) & (freqs < hi)].mean() + 1e-12) for lo, hi in zip(edges, edges[1:])])
db = np.array(frames)
lo, hi = np.percentile(db, 30), np.percentile(db, 99.5)
q = np.clip((db - lo) / (hi - lo), 0, 1)
bands = "".join("".join(str(min(9, int(v * 10))) for v in row) for row in q)

words = json.load(open(a.words))
lines, cur = [], None
for wd in words:
    if wd["line_id"] != cur:
        cur = wd["line_id"]
        lines.append([])
    lines[-1].append([wd["word"], round(wd["t_appear"], 3)])
json.dump({"duration": a.end, "hop": 0.04, "nbands": 16, "bands": bands, "lines": lines,
           "source": "Unedited tstt output (Accurate model) for a synthetic voice; words shown at the time the engine "
                     "first produced them"}, open(os.path.join(OUT, "demo.json"), "w"), separators=(",", ":"))
print("wrote", OUT, os.path.getsize(os.path.join(OUT, "dictation.m4a")), "bytes m4a,",
      os.path.getsize(os.path.join(OUT, "demo.json")), "bytes json")
