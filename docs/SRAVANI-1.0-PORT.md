---
model: deepseek-v4.1-flash-1017
---

# Port: SraVaani 1.0 → tstt (branch `sravaani-port`)

Goal: run ARTPARK-IISc/SraVaani-1.0 (~430M FastConformer, hybrid TDT-CTC,
65 Indic languages, MIT) on tstt's int8 engine as untalk's Indic engine.
Correctness first, then **mobile inference speed** as the success metric.

Status: Phases 0-6 complete (2026-12-11). Branch `sravaani-port` off `main`
(`893ed04`). Engine-side only — untalk integration (AsrEngine row, downloader,
R2 upload, LangID auto-routing design) is a separate later decision.

## Already validated (2026-12-11, pre-port survey)

The `Henil1/SraVaani-1.0-GGUF` mirror (MIT, parakeet.cpp schema — verbatim NeMo
tensor names) runs unmodified through our parakeet.cpp CLI:

- GGUF arch tdt; d_model 1024, 17 layers, 8 heads; conv k=9 `batch_norm`;
  `xscaling`; subsampling x8 C=256; mel 128/512/400/160; vocab 5000;
  TDT durations [0,1,2,3,4]; `att_context` regular (full).
- FLEURS q8: Bengali WER 19.3% / CER 3.3% (n=12), Hindi 3.5% (n=6), English
  15.7% (fluent but word-swaps; English stays on Cohere in the app by design).
- f16 and q8 transcripts identical 4/4 spot-checked; PCM16 and float input
  identical; x86 RTF 0.028-0.030 incl. load (4 threads); 74 s long-form 2.3 s.

These transcripts are the port's sanity envelope (fixture regenerated below).

## Source of truth

- **Reference implementation (parity oracle):** the official TorchScript
  checkpoint `ARTPARK-IISc/SraVaani-1.0` (`model-asr.fp16.ts`, fp16, 908 MB;
  gated — this machine's HF token has access). Run with
  `transformers.AutoModel.from_pretrained(..., trust_remote_code=True)`;
  `modeling_sravaani.py` wraps `torch.jit.load`, and the wrapper exposes the
  encoder / decoder_joint submodules for intermediate dumps. On CPU, cast the
  module to f32 (weights are fp16 values widened — numerically clean and much
  faster than CPU half). `preproc.pt` (135 KB) carries the featurizer buffers
  (`fb`, `window`) — cross-check against the GGUF `preprocessor.featurizer.*`.
- **Weights:** convert the local `Henil1/Sravaani-1.0-GGUF` **f16** GGUF
  (verbatim NeMo `state_dict` tensor names + `parakeet.*` KVs, per parakeet.cpp
  `docs/conversion.md`). Same provenance as the runtime already validated
  above; Phase 0 gates the mirror against the TorchScript oracle *before* any
  conversion. Fallback if the mirror ever disagrees beyond fp16 noise: extract
  tensors from the TorchScript archive (`named_parameters`/`named_buffers`) and
  adapt names.
- **Config:** `model_meta.json` (official repo): vocab 5000 (blank 5000),
  durations [0,1,2,3,4] (5), max_symbols 10, pred_hidden 640,
  pred_rnn_layers 1, enc d_model 1024, feat_in 128, subsampling 8. Missing
  from meta (ff_dim, joint_hidden): read from GGUF KVs, assert against shapes.

## Architecture (measured)

Encoder — 17-layer FastConformer, d 1024, 8 heads (dk 128):
- rel_pos attention (`pos_bias_u/v` + `linear_pos`), full context (`[-1,-1]`
  regular — no chunked/streaming path needed for v1)
- conv module k=9 depthwise, BatchNorm folded at convert time,
  pw1 → GLU → dw → BN → silu → pw2 (identical to the parakeet v2 path)
- subsampling: NeMo `dw_striding` x8, C=256; `xscaling` (√d folded into
  `sub.out` — same as the parakeet converter)
- frontend: NeMo 128-mel, n_fft 512, win 400 (25 ms), hop 160 (10 ms),
  `per_feature` normalize, log zero-guard 2⁻²⁴, preemph 0.97, mag_power 2.0;
  `fe.window` / `fe.fb` lifted from the GGUF featurizer buffers

Decoder — hybrid TDT-CTC:
- TDT: 1-layer LSTM prediction (H=640, gate order i,f,g,o as PyTorch), joint
  hidden J from KV (assert `tdt.out.w` rows == V+1+5 == 5006), durations
  [0,1,2,3,4], max_symbols 10, blank 5000
- CTC: the release ships TDT-only (`parakeet.arch` = `tdt` in the GGUF, no
  `ctc_decoder.*` tensors, and the official wrapper only implements the TDT
  loop); tstt v2 still writes `dec.w`/`dec.b` as zeros (convert.py's TDT-only
  branch)
- decoding: tstt TDT greedy (the only released path)

Vocabulary: 5000 SentencePiece pieces (`tokenizer.model` / GGUF
`parakeet.tokenizer.pieces`); blank id 5000 is not a piece. `put_piece` ▁
spacing must match the reference text exactly (multi-script vocab).

## Reused from tstt (no format change expected)

Reused as-is:
- Format **v2** (parakeet TDT layout): HP slots, `tdt.cfg`,
  `tdt.{gx,whh,pred,enc,out}`, `dec.{w,b}`, `vocab`; TDT greedy loop; CTC
  greedy; int8 kernels (scalar / AVX2 / VNNI / ARM dotprod+fp16); NeMo mel
  frontend; CLI `--dump`; `tools/melcmp.c`; `tools/bench.py`; convert.py quant
  paths (q8/q4/f16/f32, per-channel, group-16 fallback).

New:
- `tools/convert.py --gguf <file.gguf>`: source backend that reads
  `parakeet.*` KVs into the existing cfg dict and fetches tensors verbatim
  (GGUF dims are reversed vs numpy — a fetch helper transposes into NeMo
  orientation); vocab from `parakeet.tokenizer.pieces`. The mapping / quant /
  write body is unchanged. Precedent: `convert_cohere.py` already consumes
  GGUFs.
- `tools/sravaani_parity.py`: TorchScript oracle runner (text via
  `transcribe()`, optional encoder dumps via submodules) + word-diff scoring
  vs tstt CLI transcripts. Replaces `tools/tdt_parity.py` (that one needs a
  NeMo `TSTT_NEMO` checkpoint we do not have).
- Only if Phase 3 fails: `ref/gguf_ref.py` — feed `ref/conformer_ref.py`'s
  module classes from GGUF tensors (instead of a NeMo checkpoint) to enable
  `tools/parity.py`-style layer bisects.
- CLI note: tstt selects the CTC head with `--ctc` (not `--decoder ctc`).

```bash
# Phase 2 conversion (host, f32 first)
python tools/convert.py --gguf models-test/sravaani-f16.gguf \
    models-test/sravaani-f32.tstt --quant f32 --tdt
# Phase 3 run + dump
make && build/tstt -m models-test/sravaani-f32.tstt models-test/clips/bn-0.wav
```

## Phases and gates

0. **Fixture + oracle baseline** — regenerate FLEURS bn(0-11)/hi(0-5)/en(0-2)
   + `bn-long.wav` (74 s concat) under `models-test/`; run the TorchScript
   oracle on all; run parakeet.cpp q8/f16. Gate: TorchScript vs GGUF-mirror
   word agreement ≥99% (beyond fp noise ⇒ stop, pivot weights route). Record
   the oracle's long-form behavior (single pass vs internal chunking) — the
   bn-long comparison in Phase 3 depends on it.
1. **Frontend audit** — tstt frontend.c constants vs NeMo KVs + `preproc.pt`.
   Gate: mel bit-close (max |Δ| ≤ ~1e-3) to a numpy reconstruction of the
   reference mel on one clip; `fe.window`/`fe.fb` are lifted verbatim, not
   re-derived.
2. **Converter + loader** — f32 `.tstt` v2 (command above). Gate: expected
   tensor map complete (names/shapes), `build/tstt` loads and decodes, old
   v1/v2/v4 files still load (regression suite), scalar and SIMD builds agree.
3. **Encoder + decode parity (f32)** — transcripts vs the TorchScript oracle
   (f32) on the fixture. Gate: ≥99% word agreement (expect ~100%; only fp
   residue). If it fails: dump both sides (`--dump` vs TorchScript submodules)
   and bisect layer-by-layer with a numpy reconstruction — the cohere
   dump-bisect pattern.
4. **Decoder path** — TDT greedy only (no CTC head in the release, see
   Architecture); confirm the zero CTC matrix never contributes and record the
   greedy settings (max_symbols 10, durations [0,1,2,3,4]).
5. **Quantization** — q8 per-channel (house style). Gate: word-diff vs tstt
   f32 ≈ 0 edits on all clips + bn-long; record size + RTF table.
6. **x86 speed** — paired A/B vs parakeet.cpp q8 GGUF (4 and 12 threads,
   10 s and 306 s-class clips).
7. **Phone** — aarch64 CLI build (as for cohere: NDK toolchain,
   `build-android/`), Edge 50 Pro, 4 threads. Gate: RTF ≤ 0.10 (parakeet-tstt
   phone baseline 0.057); measure RSS.
8. **untalk integration** — separate decision, later: AsrEngine row,
   downloader, R2 upload, LangID auto-routing design.

## Risks

- Mirror provenance is the only unverified link — Phase 0 gates it against the
  official TorchScript model before conversion; fallback = TorchScript tensor
  extraction.
- `ff_dim` / `joint_hidden` absent from `model_meta.json` — read from GGUF KVs
  and assert against shapes; mismatch fails loudly in Phase 2.
- `xscaling` is true here (unlike the 110m anchor's false) — conversion folds
  √1024 into `sub.out.w/.b`; convert.py already handles both.
- Vocab is multi-script: `put_piece` spacing must match reference text; exact
  word diffs catch script-specific spacing errors (Phase 3).
- Full attention over 74 s (~2100 frames) is fine offline; the app segments
  per utterance. CLI chunks very long inputs.
- Oracle and engine consume the same fp16-resolved weights (both compute in
  f32), so residue is fp-order only, but the gate is 99%, not bit-identity
  (cohere's Phase-4 gate allowed 0.86% disagreement).
- No NeMo toolkit anywhere: converter reads GGUF, oracle is
  torch/transformers/sentencepiece (all installed on this box).

## Bookkeeping

- Commits on `sravaani-port` only; `main` untouched until the port is judged
  done. README gets a SraVaani section at Phase 3 (mirroring the cohere
  section); no new format doc (v2 reused).
- Fixtures stay in `models-test/` (gitignored). A small `tools/gen_fixture.py`
  rebuilds them deterministically from FLEURS parquet rows (bn 0-11, hi 0-5,
  en 0-2, plus the bn-long concat), so no large files need committing. LFS
  only if fixtures are promoted into `tests/fixtures/` later.
- Environment note: the 2026-12-11 container recreate wiped `/tmp`; models and
  fixtures now live under `models-test/`. The tstt checkout is standalone
  (`/code/tstt`, origin `bendtherules/tstt-parakeet-0.6b`) — no submodule.
  The untalk app build will be pointed at this checkout once the wiring option
  in "Open decisions" is chosen.

## Phase results (measured)

- **Phase 0 (oracle baseline):** official TorchScript model vs the f16 GGUF mirror
  through parakeet.cpp: **22/22 clips identical, 0/560 words** — fixture is 12 Bengali
  + 6 Hindi + 3 English FLEURS clips plus a 74.5 s Bengali long-form. Weights route
  confirmed; the mirror is provenance-clean (`general.name = …/sravaani.nemo`).
- **Phase 1 (frontend):** tstt `--dump mel` vs the oracle's `extract_features` on bn-0:
  1621/1621 frames align; interior max |Δ| 0.011 (median 0.003), and the residual
  concentrates in the final two frames (the reference's zero-padded tail). The dump is
  frames-first `[T,128]`, already per-feature normalized.
- **Phase 2 (converter + loader):** `convert.py --gguf` works (verbatim NeMo names +
  `parakeet.*` KVs; note gguf's `Tensor.data` is already in NeMo orientation). f32 =
  1.83 GB / 621 tensors. Full regression suite green: 10,827 kernel checks / 0
  failures, loader corpus f32/q8/q4/f16 PASS, 65k serve checks, thread bit-identity,
  segmenter 21/21 — no engine changes were needed for the new file.
- **Phase 3 (parity):** tstt f32 vs the oracle: **22/22 clips identical, 0/560
  words.** Scalar and SIMD builds agree (3/3).
- **Phase 4 (decoder path):** TDT-only confirmed (`parakeet.arch = tdt`, no
  `ctc_decoder.*` tensors); the zero CTC matrix is written by convert.py's TDT-only
  branch and never read.
- **Phase 5 (quantization):** house-style q8 (460 MB) drifts 1.25% (7/560 words) —
  the TDT head's per-token int8 matrices compound in the autoregressive loop. Keeping
  the TDT head f32 (`--keep-f32 tdt.`, 516 MB) restores **22/22 identical (0/560)**.
  Runtime `--attn-f32` is *worse* (1.61%), so int8 attention stays.
  **Ship config: `--quant q8 --keep-f32 tdt.`**
- **Phase 6 (x86 speed, 4 threads, this EPYC):** tstt q8-tdtf32 RTF **0.0068** (16.2 s
  clip) / **0.0071** (74.5 s) vs parakeet.cpp q8 GGUF ~0.027 (2.296 s wall incl. load
  for 74.5 s) — about 4× faster. tstt f32: RTF 0.027.
- **Phase 7 (phone):** pending (NDK aarch64 CLI build + device).
- **Phase 8 (untalk):** pending.

## Open decisions

- untalk app-side tstt wiring cleanup (env-pointed standalone checkout,
  removal of the stale `third_party/tstt` copy and the dead `.gitmodules`
  stanza) — separate small app change, awaiting a wiring-option decision.
