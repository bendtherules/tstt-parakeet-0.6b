"""Transcribe wav files with the official SraVaani-1.5 TorchScript model (the reference oracle).

Input: a list of wav paths on argv (sorted order is the caller's job).
Output: one transcript per line on stdout, in the same order as the inputs.
Uses the model's own remote code from the downloaded repo, so no conversion is involved.
"""
import sys, torch
from transformers import AutoModel

REPO = "/code/whistle-android/models/indic/sravaani-1.5-src"
model = AutoModel.from_pretrained(REPO, trust_remote_code=True).eval()
files = sys.argv[1:]
hyps = model.transcribe(files, batch_size=1, return_hypotheses=True)
for h in hyps:
    print(h.text.replace("\n", " "))
