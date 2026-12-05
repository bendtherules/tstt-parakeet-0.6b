"""The C segmenter of `tstt serve` (cli/segmenter.c) must cut exactly where demo/segmenter.py does.

For several streams (LibriSpeech speech with gaps if data/ is present, continuous speech that hits the 20 s cut,
synthetic tones / clicks / noise / clipping) and several chunk sizes, compares, chunk by chunk:
  * every finished segment (start, end, reason),
  * what a partial would decode after each chunk (has_speech, version, segment start, length),
  * the end-of-stream stats (total samples, peak level, noise floor),
  * the offline (file) segmentation.
Needs numpy (skips otherwise). Run by tests/run_tests.sh, or:  python3 tests/test_segmenter_parity.py [build/test_serve]
"""
import os
import subprocess
import sys
import tempfile

try:
    import numpy as np
except ImportError:
    print("skip segmenter parity (no numpy)")
    sys.exit(0)

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ENGINE, "demo"))
from segmenter import SR, Segmenter, segment_offline  # noqa: E402

BIN = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ENGINE, "build", "test_serve")


def python_dump(x, chunk):
    s = Segmenter()
    out = []
    for i in range(0, len(x), chunk):
        for g in s.feed(x[i:i + chunk]):
            out.append(f"final {g['start']} {g['end']} {g['reason']}")
        out.append(f"state {int(s.has_speech)} {s.version} {s.seg_start} {len(s.frames) * 320}")
    last = s.flush()
    if last is not None:
        out.append(f"final {last['start']} {last['end']} {last['reason']}")
    out.append(f"stats {s.total_samples} {s.peak_db:.6f} {s.floor:.6f}")
    out.append("offline")
    for g in segment_offline(x):
        out.append(f"final {g['start']} {g['end']} {g['reason']}")
    return out


def streams():
    rng = np.random.default_rng(7)
    t = np.arange(SR * 45) / SR
    out = {}
    room = (rng.standard_normal(len(t)) * 3e-4).astype(np.float32)
    tone = room.copy()
    for a, b in [(1, 3), (3.4, 4.0), (5, 29), (30, 30.1), (31, 44)]:
        m = (t >= a) & (t < b)
        tone[m] += (0.2 * np.sin(2 * np.pi * 220 * t[m]) * (1 + 0.5 * np.sin(2 * np.pi * 3 * t[m]))).astype(np.float32)
    out["tones + 24 s burst"] = tone
    clicks = room.copy()
    clicks[rng.integers(0, len(t), 300)] = 0.9
    out["clicks"] = clicks
    out["silence"] = np.zeros(SR * 5, np.float32)
    out["loud noise, clipped"] = np.clip(rng.standard_normal(SR * 30).astype(np.float32), -1, 1)
    ramp = (rng.standard_normal(SR * 40) * np.linspace(1e-4, 0.3, SR * 40)).astype(np.float32)
    out["noise ramp (floor tracking)"] = ramp
    tsv = os.path.join(ENGINE, "data/librispeech/test-clean.tsv")
    if os.path.exists(tsv):
        sys.path.insert(0, os.path.join(ENGINE, "demo", "tests"))
        try:
            from test_stream import build_audio
            out["librispeech, gaps"] = np.clip(build_audio(8, 1.5, 3, False)[0], -1, 1).astype(np.float32)
            out["librispeech, continuous"] = np.clip(build_audio(6, 1.5, 4, True)[0], -1, 1).astype(np.float32)
        except ImportError as e:  # soundfile / jiwer missing
            print(f"(no LibriSpeech streams: {e})")
    return out


def main():
    fails = n = 0
    with tempfile.TemporaryDirectory() as tmp:
        for name, x in streams().items():
            f = os.path.join(tmp, "x.f32")
            x.astype("<f4").tofile(f)
            for chunk in (800, 320, 1, 4000, 12345) if len(x) <= SR * 50 else (800, 12345):
                if chunk == 1 and len(x) > SR * 6:
                    continue  # Python is slow per sample; 1-sample chunks run on the short stream only
                c = subprocess.run([BIN, "--segdump", f, str(chunk)], capture_output=True, text=True, check=True).stdout.split("\n")
                c = [l for l in c if l]
                p = python_dump(x, chunk)
                n += 1
                cuts = sum(1 for l in p if l.startswith("final"))
                if c != p:
                    fails += 1
                    i = next((k for k in range(min(len(c), len(p))) if c[k] != p[k]), min(len(c), len(p)))
                    print(f"FAIL {name}, chunk {chunk}: line {i}: C {c[i] if i < len(c) else None!r} vs "
                          f"Python {p[i] if i < len(p) else None!r}")
                else:
                    print(f"ok   {name}, chunk {chunk}: {cuts} cuts, {len(p)} lines identical")
    print(f"segmenter parity: {n - fails}/{n} identical")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
