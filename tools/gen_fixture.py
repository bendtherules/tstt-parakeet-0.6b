"""Build the SraVaani port fixture from the FLEURS parquet files.

Deterministic by construction: fixed row indices reproduce the same clips, so
the parity gates in docs/SRAVANI-1.0-PORT.md never need committed audio.
Re-run after a fresh download of the FLEURS parquets or when adding rows.

Usage:
  python tools/gen_fixture.py [--dir models-test] [--bn 12] [--hi 6] [--en 3]

Writes, under <dir>/clips/:
  {bn,hi,en}-<i>.wav  16 kHz mono PCM16. FLEURS ships float32 WAV bytes; the
                      engine (and the untalk app mic) speak PCM16, and the
                      pre-port survey proved PCM16 == float32 transcripts, so
                      PCM16 is the canonical fixture format.
  ground-truth.tsv    <clip path>TAB<FLEURS transcription>, one row per clip.
  bn-long.wav         bn-0..bn-5 concatenated with 0.4 s silence gaps; the
                      long-form sanity clip (~74 s).

Edge cases:
  - A parquet with fewer rows than requested fails loudly (IndexError from
    pyarrow) rather than silently writing a short fixture.
  - Audio blobs that are already PCM16 pass through unchanged; float32/float64
    samples are clipped to [-1, 1] and scaled by 32768 before conversion.
"""

import argparse
import os

import numpy as np
import pyarrow.parquet as pq
from scipy.io import wavfile

LANGS = [
    ("bn", "fleurs-bn_in-test.parquet"),
    ("hi", "fleurs-hi_in-test.parquet"),
    ("en", "fleurs-en_us-test.parquet"),
]


def decode_wav(blob):
    """Decode in-memory WAV bytes to (sample_rate, samples), keeping PCM16 as is.

    bytes -> (int sr, np.int16 | np.float32 array). Mirrors scipy's reader for
    the two encodings FLEURS mixes: IEEE float32 and PCM16.
    """
    import io

    sr, data = wavfile.read(io.BytesIO(blob))
    return sr, data


def to_pcm16(data):
    """Normalize samples to int16: float [-1, 1] is scaled and clipped; int16
    passes through untouched. Returns a contiguous int16 array."""
    if data.dtype == np.int16:
        return data
    if data.dtype in (np.float32, np.float64):
        return np.clip(data * 32768.0, -32768, 32767).astype(np.int16)
    raise ValueError(f"unsupported sample dtype {data.dtype}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="models-test", help="fixture root (contains the parquets)")
    ap.add_argument("--bn", type=int, default=12)
    ap.add_argument("--hi", type=int, default=6)
    ap.add_argument("--en", type=int, default=3)
    ap.add_argument("--long-from", type=int, default=6, help="bn-0..bn-<n-1> feed bn-long")
    args = ap.parse_args()

    rows = {"bn": args.bn, "hi": args.hi, "en": args.en}
    clips_dir = os.path.join(args.dir, "clips")
    os.makedirs(clips_dir, exist_ok=True)

    manifest = []
    bn_wavs = []
    for tag, parquet in LANGS:
        path = os.path.join(args.dir, parquet)
        table = pq.read_table(path, columns=["audio", "transcription"])
        n = rows[tag]
        if table.num_rows < n:
            raise SystemExit(f"{parquet}: only {table.num_rows} rows, need {n}")
        for i in range(n):
            sr, data = decode_wav(table.column("audio")[i].as_py()["bytes"])
            if sr != 16000:
                raise SystemExit(f"{parquet} row {i}: sample rate {sr}, expected 16000")
            pcm = to_pcm16(data)
            name = f"{tag}-{i}.wav"
            out = os.path.join(clips_dir, name)
            wavfile.write(out, 16000, pcm)
            manifest.append((f"clips/{name}", table.column("transcription")[i].as_py()))
            if tag == "bn" and i < args.long_from:
                bn_wavs.append(pcm)
        print(f"{tag}: {n} clips from {parquet}")

    with open(os.path.join(clips_dir, "ground-truth.tsv"), "w") as f:
        for clip, ref in manifest:
            f.write(f"{clip}\t{ref}\n")

    if bn_wavs:
        gap = np.zeros(int(0.4 * 16000), dtype=np.int16)
        parts = []
        for w in bn_wavs:
            parts.extend([w, gap])
        long = np.concatenate(parts[:-1])
        wavfile.write(os.path.join(clips_dir, "bn-long.wav"), 16000, long)
        print(f"bn-long.wav: {long.shape[0] / 16000:.1f} s")

    print(f"fixture written to {clips_dir} ({len(manifest)} clips + bn-long)")


if __name__ == "__main__":
    main()
