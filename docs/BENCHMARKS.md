# Benchmarks

The headline numbers, how they were measured, and what they do **not** show. Everything here is CPU-only.

- [Same model, four engines (x86 desktop)](#same-model-four-engines-x86-desktop)
- [Accuracy (LibriSpeech)](#accuracy-librispeech)
- [Tiny model (13M)](#tiny-model-13m)
- [Apple M2](#apple-m2)
- [WebAssembly](#webassembly)
- [Size and load time](#size-and-load-time)
- [Methodology](#methodology)
- [Caveats](#caveats)
- [Reproduce the tstt numbers](#reproduce-the-tstt-numbers)

## Same model, four engines (x86 desktop)

Every engine runs the **same checkpoint**, NVIDIA's
[`parakeet-tdt_ctc-110m`](https://huggingface.co/nvidia/parakeet-tdt_ctc-110m) (FastConformer, 114M parameters),
with 8-bit weights and the **TDT** decoder head, on the same machine.

**Machine:** Intel Core Ultra 7 265K, WSL2 Ubuntu 24.04 on Windows 11 (8 vCPUs, all on P-cores), gcc 13.3. AVX2,
FMA, F16C and AVX-VNNI; no AVX-512. No GPU was used.

### One CPU core

| Engine | Weights | RTF, 1 thread | Time for 1 hour of audio | Peak memory, 35 s clip |
|---|---|---:|---:|---:|
| **tstt** | int8 | **0.0068** | **~25 s** | **131 MiB** ¹ |
| ONNX Runtime 1.28.2 (via sherpa-onnx 2.0.3, native C API) | int8 | 0.01305 | ~47 s | 427 MiB ² |
| transcribe.cpp 0.5.2 (ggml) | Q8_0 | 0.0360 ² | ~2 min 10 s | 415 MiB ² |
| parakeet.cpp (ggml) | q8_0 | 0.0375 ² | ~2 min 15 s | 356 MiB ² |

RTF (real-time factor) is compute time divided by audio duration; "time for 1 hour" is 3,600 s × RTF. Medians of 3
runs over 1,319.5 s of LibriSpeech audio (see [Methodology](#methodology)).

1. **131 MiB is from the build just before the final speed round.** The final engine (the one that runs at 0.0068)
   keeps a cache of the attention's quantized position rows by default, which adds about 7 MiB on this clip:
   **138 MiB** by default, **130 MiB** with `--no-pos-cache` (identical transcripts, about 5% slower).
2. **The ggml engines and the memory column of ONNX Runtime were measured in an earlier pass** on the same machine,
   with the same files, audio and protocol, not in the same pass as the final tstt build. Same-pass factors are
   below.

So at one thread, tstt is **1.9× ONNX Runtime** (same pass) and about **5× the ggml engines** (earlier pass; against
the tstt build of that earlier pass the factor was 2.0×, and the speedups since then are tstt's own).

Memory values are MiB (2²⁰ bytes), from `/usr/bin/time -v`; the launch film rounds them as "MB".

### More threads

Same pass as the final tstt build, except the ggml rows (earlier pass).

| Engine | Head | 1 thread | 4 threads | 8 threads |
|---|---|---:|---:|---:|
| **tstt** int8 | TDT | **0.00680** | **0.00235** | **0.00175** |
| **tstt** int8 | CTC | **0.00647** | **0.00214** | **0.00153** |
| ONNX Runtime int8 | TDT | 0.01305 | – ³ | – ³ |
| ONNX Runtime int8 | CTC | 0.01253 | 0.00746 | 0.00736 |
| transcribe.cpp Q8_0 (earlier pass) | TDT | 0.0360 | 0.01072 | 0.0110 |
| parakeet.cpp q8_0 (earlier pass) | TDT | 0.0375 | 0.01172 | – |
| parakeet.cpp q8_0 (earlier pass) | CTC | 0.0353 | 0.01094 | 0.00816 |

3. sherpa-onnx's TDT pipeline runs three ONNX Runtime sessions, each with its own thread pool; with more than one
   thread they oversubscribe the 8 vCPUs (780% CPU at `num_threads=4`), so that number would not be fair. The CTC
   row (one session) is the fair multi-thread figure for ONNX Runtime.

tstt is 3.5× ONNX Runtime at 4 threads and 4.8× at 8 (CTC vs CTC). The 8-thread column is indicative: every engine
competes with the host for the 8 vCPUs.

### Long audio (one 300.7 s file, 1 thread)

| Engine | Peak memory |
|---|---:|
| **tstt** int8 TDT | **249 MiB** |
| transcribe.cpp Q8_0 (switches to a 256-frame local attention window above 20.5 s) | 1,074 MiB |
| ONNX Runtime int8 TDT | 3,086 MiB |
| parakeet.cpp q8_0 (full attention) | 4,322 MiB |

The other engines are from the earlier pass. tstt has no chunking yet and its attention cost is O(T²), so its RTF on
this 5-minute file is about 2.3× its short-utterance RTF (0.0418 vs 0.0181, both from the earlier pass). Split long recordings
at silences (see the [README](../README.md#limitations)).

## Accuracy (LibriSpeech)

Corpus-level word error rate on the **full** LibriSpeech test-clean (2,620 utterances, 5.4 h) and test-other (2,939
utterances, 5.3 h), after Whisper's `EnglishTextNormalizer` on reference and hypothesis (the normalizer of the Open
ASR leaderboard).

| Model | Engine | Weights | Head | test-clean | test-other |
|---|---|---|---|---:|---:|
| **Accurate** (parakeet-tdt_ctc-110m) | tstt | int8 | TDT | **2.40** (M2: 2.37) | **5.30** (M2: 5.27) |
| Accurate | tstt | fp32 | TDT | 2.35 | 5.19 |
| Accurate | tstt | f16 (M2) | TDT | 2.36 | 5.20 |
| Accurate | tstt | int4 GPTQ | TDT | 2.49 (M2: 2.52) | 5.43 (M2: 5.46) |
| Accurate | tstt | int8 | CTC (`--ctc`) | 2.92 | 5.93 |
| Accurate | ONNX Runtime | int8 | TDT | 2.48 | 5.33 |
| Accurate | transcribe.cpp | Q8_0 | TDT | 2.37 | 5.20 |
| Accurate | parakeet.cpp | q8_0 | TDT | 2.36 | 5.19 |
| **Tiny** (stt_en_conformer_ctc_small) | tstt | int8 | CTC | **3.49** | **7.89** |
| Tiny | tstt | fp32 | CTC | 3.48 | 7.82 |
| Tiny | tstt | int4 GPTQ | CTC | 3.91 | 8.61 |

- **fp32 matches the reference.** tstt fp32 transcripts of the Tiny model are identical to a PyTorch
  re-implementation that loads NVIDIA's checkpoint on all 5,559 utterances, and the Accurate model's fp32 TDT WER
  matches NVIDIA's published 2.36 / 5.20 to within 0.01. Without the normalizer (lowercase, punctuation stripped)
  Tiny fp32 scores 3.67 / 8.09, against 3.7 / 8.1 on NVIDIA's model card.
- **int8 costs little:** +0.05 / +0.11 (Accurate, x86) and +0.01 / +0.07 (Tiny).
- **Different CPUs give slightly different int8 transcripts** (15–20% of utterances differ by a word or a
  punctuation mark between the M2 and the x86 desktop), at the same WER. The integer matrix products are exact on
  every CPU, but the float code around them (front end, LayerNorm, softmax) rounds differently with and without FMA,
  and re-quantizing the activations amplifies that. The same happens to every int8 engine measured. On one machine,
  tstt's output is bit-identical for any thread count.
- The CTC head of the Accurate checkpoint is NVIDIA's auxiliary head; the TDT head is the one to use (default).

## Tiny model (13M)

NVIDIA [`stt_en_conformer_ctc_small`](https://huggingface.co/nvidia/stt_en_conformer_ctc_small), int8. The other
engines above cannot run it (they support FastConformer only), so there is no same-model comparison here.

| Machine | RTF 1 thread | 4 threads | 8 threads | 1 hour of audio, 1 thread | Peak memory, 35 s |
|---|---:|---:|---:|---:|---:|
| Core Ultra 7 265K (x86, final build) | **0.00340** | 0.00135 | 0.00105 | ~12 s | 36 MiB (31 MiB with `--no-pos-cache`) |
| Apple M2 (earlier build) | 0.0053 | 0.0022 | – | ~19 s | 30 MiB |

The model file is 13.9 MB (8.6 MB at int4).

## Apple M2

Apple M2 MacBook (4 performance + 4 efficiency cores, 8 GB), macOS, Apple clang, the `neon+dotprod+fp16` kernel
table. **These passes are older and noisier than the x86 ones:** the machine was shared with other work (load
average 2–9, swap in use), and the tstt build is from before the final speed round. That round was x86-focused; on
the M2 it reduced retired instructions by 5–7% at 1 thread, with bit-identical output.

Same 110M checkpoint, 8-bit, TDT, 1 thread unless noted:

| Engine | RTF 1 thread | RTF 4 threads (median) | Peak memory, 35 s clip |
|---|---:|---:|---:|
| **tstt** int8 | **0.0128** | **0.0050** | **128 MiB** |
| tstt f16 (f16 GEMM on the M2's FP16 arithmetic) | 0.0296 | 0.0119 | 232 MiB |
| ONNX Runtime int8 (sherpa-onnx, Python process) | 0.0199 | – | 580 MiB ⁴ |
| transcribe.cpp Q8_0 | 0.0432 | 0.0231 | 341 MiB |
| parakeet.cpp q8_0 | 0.0435 | 0.0274 | – |

4. Includes the Python interpreter and numpy; a native process would be smaller.

The ggml engines were built two ways on Apple silicon; the faster configuration is shown (`GGML_NATIVE=OFF`, which
keeps ggml's tinyBLAS path; the default `-mcpu=native` build with i8mm was 1.5× slower here). transcribe.cpp on the
M2's **GPU** (Metal) ran at 0.0094, which tstt on 4 CPU threads beats (0.0050).

## WebAssembly

The full engine compiled to WebAssembly (WASI), single-threaded, run in **Node** (Tiny model, int8, earlier build):

| Host | Build | RTF | vs native |
|---|---|---:|---:|
| Apple M2, Node 24 | relaxed SIMD | 0.0129 | ~2.4× slower |
| Apple M2, Node 24 | SIMD128 | 0.0266 | |
| Core Ultra 7 265K, Node on Windows | SIMD128 | 0.0185 | ~2.2× slower |

WASM transcripts are identical across hosts and builds, and the fp32 WASM build matches the PyTorch reference on all
5,559 LibriSpeech test utterances. The browser build (web app, both models, optional threads) is measured in [WEB.md](WEB.md#numbers).

## Size and load time

| | tstt | ONNX Runtime (sherpa-onnx) | transcribe.cpp | parakeet.cpp |
|---|---:|---:|---:|---:|
| Binary, stripped (x86-64, gcc 13) | **309 KB** (libc + libm only) | 27 KB driver + 5.8 MB + 27.0 MB | 4.65 MB + libstdc++ | 2.97 MB + libstdc++, libgomp |
| Binary, stripped (arm64, Apple clang) | **235 KB** | | | |
| Load, Accurate int8 | **0.6 ms** ⁵ | ~500 ms | 51 ms | 78–92 ms |
| Model file, Accurate 8-bit | 117 MB | 137 MB | 135 MB | 178 MB |

5. tstt memory-maps the model, so "load" is the map plus validation; pages are read in during the first
   transcription (about 0.5 s more on a cold cache). 0.6 ms is with row sums stored in the file
   (`tools/add_rowsums.py`); a plain file loads in about 8 ms on AVX-VNNI CPUs, which compute them at load.

## Methodology

- **Audio.** Speed: a fixed subset of 200 utterances (100 random from each LibriSpeech test set, seed 0; 1,319.5 s).
  Accuracy: the full test sets. Peak memory: the longest test-clean utterance (35.0 s, `4507-16021-0047`).
- **Speed.** Each engine is one process that loads the model once and transcribes the list; only the transcription
  is timed (each engine's own feature extraction included, model load and WAV reading excluded). Engines run
  round-robin (run 1 of every engine, then run 2, ...), 3 runs, median reported, warm page cache. On the x86 machine
  run-to-run spread was ≤ 2% at 1 and 4 threads.
- **Threads.** "1 thread" means each engine's own thread setting = 1 (tstt `-t 1`, ONNX Runtime intra/inter-op 1,
  ggml `n_threads` 1), checked at 99–100% CPU.
- **Builds.**
  - tstt: plain `make` (`-O3`, no `-march`; kernels for every instruction set, picked at run time: `avx2+vnni` on
    the 265K), model files converted by `tools/convert.py --quant q8 --fold-ln --tdt` plus `tools/add_rowsums.py`.
  - ONNX Runtime: sherpa-onnx 2.0.3's C API with its bundled ONNX Runtime 1.28.2, in a native process, on the int8
    ONNX exports of the same checkpoint published by sherpa-onnx.
  - ggml engines: mudler/parakeet.cpp @ 01abde8 and handy-computer/transcribe.cpp @ af4ea6d (0.5.2), CMake Release,
    static, `GGML_NATIVE=ON`, BLAS and GPU backends off, driven through their public C/C++ APIs.
- **Memory.** Peak resident set size from `/usr/bin/time -v` (Linux) or `-l` (macOS), one process that loads the
  model and transcribes the 35 s clip; one run.
- **Correctness.** Every speed-up to tstt was checked to leave the int8 transcripts of all 5,559 test utterances
  byte-identical, at 1 and 8 threads on the x86 machine and 1 and 4 on the M2.

## Caveats

- **The ggml engines were measured in an earlier pass** than the final tstt build (same machine, files, audio and
  protocol). The ONNX Runtime speed numbers are from the same pass as the final tstt build.
- **One x86 CPU and one Mac.** Nothing here was measured on a phone, a Raspberry Pi, an AMD CPU, an AVX2-only CPU,
  or native Windows. On CPUs without AVX-VNNI tstt uses its AVX2 kernels: on the 265K, forcing them (`--no-vnni`)
  made the Accurate model 1.9× slower.
- **WSL2.** The x86 numbers are from WSL2, not bare-metal Linux. The 8 vCPUs ran on P-cores (checked from the Windows
  host), and pinning made no difference.
- **LibriSpeech is read speech.** Conversational, noisy and telephone audio give much higher error rates for every
  model here.
- **The drivers for the third-party engines are not included in this repository.** The tstt numbers can be
  reproduced with the tools below.

## Reproduce the tstt numbers

```sh
uv pip install -p .venv/bin/python jiwer whisper-normalizer soundfile
# LibriSpeech test sets -> data/librispeech/{test-clean,test-other}.tsv + 16 kHz WAVs
for s in test-clean test-other; do
  curl -sL https://www.openslr.org/resources/12/$s.tar.gz | .venv/bin/python tools/prep_librispeech.py data/librispeech $s
done

.venv/bin/python tools/bench.py acc   models/accurate.q8.tstt          # WER, full test sets
.venv/bin/python tools/bench.py speed models/accurate.q8rs.tstt        # RTF, median of 3 (idle machine!)
.venv/bin/python tools/bench.py speed models/accurate.q8rs.tstt -t 4
.venv/bin/python tools/bench.py rss   models/accurate.q8rs.tstt        # peak memory, 35 s clip
```

`build/tstt` prints a timing line (`load … ms, audio … s, compute … s, RTF …`) on stderr for every run, and
`build/bench_gemm` measures the matrix kernels alone (`make build/bench_gemm`).
