"""Parity harness for the SraVaani port (docs/SRAVANI-1.0-PORT.md).

The port's oracle is the official TorchScript checkpoint
(ARTPARK-IISc/SraVaani-1.0, `model-asr.fp16.ts`) loaded through its own
transformers wrapper (`trust_remote_code`; on CPU the wrapper widens the fp16
weights to f32 losslessly — see modeling_sravaani._ensure_loaded).

Subcommands:
  oracle   run the official model over WAVs -> TSV on stdout
           (`<clip basename>TAB<text>`); with --features/--features-out also
           dump one clip's reference mel features (.npy, shape [T, 128]) for
           the frontend audit.
  compare  word-diff two TSVs produced from the same clip set (Phase 0 gate:
           official oracle vs the GGUF mirror through parakeet.cpp; Phase 3
           gate: oracle vs the tstt engine).

Usage:
  python tools/sravaani_parity.py oracle models-test/sravaani-hf \
      models-test/clips/bn-0.wav models-test/clips/hi-0.wav \
      > models-test/clips/hyps-oracle.tsv

  python tools/sravaani_parity.py oracle models-test/sravaani-hf \
      --features models-test/clips/bn-0.wav --features-out models-test/ref-mel.npy

  python tools/sravaani_parity.py compare \
      models-test/clips/hyps-oracle.tsv models-test/clips/hyps-engine.tsv

Diff normalization: NFC, lowercase, punctuation -> space, collapse whitespace;
then word-level Levenshtein. Identical transcripts print one summary line.

Edge cases:
  - transformers' dynamic import needs the custom .py files beside
    `model-asr.fp16.ts` / `preproc.pt` / `tokenizer.model`; a local directory
    is used as-is. If AutoModel's loader cannot cope with the wrapper's
    relative import, the loader falls back to a synthetic package rooted at
    the directory (works for any directory name).
  - TSV keys are clip basenames; comparing TSVs from different clip sets
    reports the mismatched keys instead of guessing.
  - An empty transcript is identical only to another empty transcript.
"""

import argparse
import os
import sys
import unicodedata

import numpy as np


def load_oracle(model_dir):
    """Load the official SraVaani model from a local directory.

    Tries transformers' dynamic loader first (config.json's auto_map ->
    SraVaaniTDTModel, trust_remote_code). Falls back to importing
    modeling_sravaani as a member of a synthetic package so its relative
    `from .configuration_sravaani import ...` resolves even when the directory
    name is not a valid Python identifier (e.g. "sravaani-hf").
    """
    model_dir = os.path.abspath(model_dir)
    try:
        from transformers import AutoModel
        return AutoModel.from_pretrained(model_dir, trust_remote_code=True)
    except Exception as e:
        sys.stderr.write(f"oracle: AutoModel load failed ({e}); using package import\n")

    import importlib
    import types

    pkg_name = "_sravaani_local"
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [model_dir]
    sys.modules[pkg_name] = pkg
    mod = importlib.import_module(f"{pkg_name}.modeling_sravaani")
    return mod.SraVaaniTDTModel.from_pretrained(model_dir)


def run_oracle(args):
    """Run the oracle over WAVs; print `<basename>TAB<text>` per clip.

    With --features, additionally save the reference mel for that one clip
    (shape [T, 128] to match the engine's `--dump mel.f32` orientation).
    """
    import torch

    model = load_oracle(args.model_dir)
    model.eval()

    if args.features:
        # The wrapper keeps _read_audio/_resample as module-level helpers, not
        # methods; reach them through the module the class was loaded from.
        mod = sys.modules[model.__class__.__module__]
        wav, sr = mod._read_audio(args.features)  # noqa: SLF001 - intentional reuse
        if sr != model.config.sample_rate:
            wav = mod._resample(wav, sr, model.config.sample_rate)  # noqa: SLF001
        feats, seq_len = model.extract_features(
            wav.unsqueeze(0), torch.tensor([wav.shape[0]]))
        mel = feats[0].transpose(0, 1).contiguous().numpy()  # [T, 128]
        np.save(args.features_out, mel)
        sys.stderr.write(
            f"oracle: mel {mel.shape} saved to {args.features_out} (seq_len {int(seq_len[0])})\n")

    hyps = model.transcribe(args.wavs, return_hypotheses=True)
    for wav, hyp in zip(args.wavs, hyps):
        print(f"{os.path.basename(wav)}\t{hyp.text}")


def read_tsv(path):
    """Read `<key>TAB<text>` rows; later rows win. Missing file is an error."""
    rows = {}
    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            key, _, text = line.partition("\t")
            rows[key] = text
    return rows


def norm_words(text):
    """NFC + lowercase + punctuation-to-space + collapse; returns word list."""
    text = unicodedata.normalize("NFC", text).lower()
    text = "".join(" " if unicodedata.category(ch).startswith("P") else ch for ch in text)
    return text.split()


def edit_distance(a, b):
    """Word-level Levenshtein (2-row DP); general over sequences."""
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, wa in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, wb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (wa != wb))
        prev = cur
    return prev[-1]


def run_compare(args):
    """Word-diff two transcript TSVs and print per-clip differences + summary.

    The summary line is the gate number: identical clips and total word error
    percentage over the reference words (Phase 0/3 gates use 99% agreement).
    """
    ref = read_tsv(args.a)
    hyp = read_tsv(args.b)
    missing = sorted(set(ref) ^ set(hyp))
    for key in missing:
        side = "only in A" if key in ref else "only in B"
        print(f"{key}: {side} - not compared")

    keys = sorted(set(ref) & set(hyp))
    total_words = total_err = identical = 0
    for key in keys:
        r, h = norm_words(ref[key]), norm_words(hyp[key])
        err = edit_distance(r, h)
        total_words += len(r)
        total_err += err
        if err == 0:
            identical += 1
            continue
        print(f"{key}: {err} word edits / {len(r)} ref words")
        print(f"  ref: {' '.join(r)}")
        print(f"  hyp: {' '.join(h)}")

    n = max(len(keys), 1)
    pct = 100.0 * total_err / max(total_words, 1)
    print(f"summary: {identical}/{n} clips identical, {pct:.2f}% word error "
          f"({total_err}/{total_words} words)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    o = sub.add_parser("oracle", help="run the official model on WAVs")
    o.add_argument("model_dir", help="local directory with the model-asr.fp16.ts bundle")
    o.add_argument("wavs", nargs="+")
    o.add_argument("--features", default="", help="WAV to dump reference mel for")
    o.add_argument("--features-out", default="", help=".npy output for --features")
    o.set_defaults(func=run_oracle)

    c = sub.add_parser("compare", help="word-diff two transcript TSVs")
    c.add_argument("a")
    c.add_argument("b")
    c.set_defaults(func=run_compare)

    args = ap.parse_args()
    if args.cmd == "oracle" and args.features and not args.features_out:
        ap.error("--features requires --features-out")
    args.func(args)


if __name__ == "__main__":
    main()
