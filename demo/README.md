# Live transcription demo (pseudo-streaming)

```sh
demo/run.sh          # builds build/libtstt.dylib, starts the server on 127.0.0.1:8765, opens the browser
```

Click **Record** and talk. The current utterance appears in grey and is rewritten every ~250 ms. After 700 ms of
silence, or 20 s of speech, it turns black and a new utterance starts. **Transcribe a file…** runs any audio file the
browser can decode through the same path. The model dropdown lists `models/*.tstt` (q8 is the default).

Options: `PORT=9000 demo/run.sh`, `NO_BROWSER=1 demo/run.sh`, and server flags, e.g.
`demo/run.sh --interval-ms 300 --silence-ms 800 --max-seg-s 25`.

**For the web app:** the web app's "Local app" tab (https://spelabs-ai.github.io/tstt/) uses the native local app,
`tstt serve` (`cli/serve.c`): the same protocol and segmenter in C, in the `tstt` binary, no Python. Users install it
with one line (see the README, "Local app"); from a clone, `make && build/tstt serve`, or `demo/run.sh --web`, which
runs that. `server.py` still serves this demo page and still works for the web app too (`demo/server.py --web`);
both accept the same flags (`--allow-origin ORIGIN`, `--interval-ms`, `--silence-ms`, `--max-seg-s`). See
[docs/WEB.md](../docs/WEB.md).

## How it works

```
mic --getUserMedia--> AudioWorklet (web/worklet.js: windowed-sinc resample to 16 kHz, 50 ms chunks)
    --WebSocket ws://127.0.0.1:PORT/ws, float32--> server.py
        segmenter.py: energy VAD (adaptive noise floor) cuts utterances (700 ms silence / 20 s max)
        every 250 ms: re-decode the whole current utterance -> "partial"; at an endpoint: decode -> "final"
        tstt.py: ctypes -> build/libtstt.dylib (tstt_transcribe on in-memory samples), one engine thread
```

The model (NVIDIA Conformer-CTC Small) is offline: it has full-context attention and per-utterance mel
normalization, so true chunk-by-chunk streaming is not possible with it. Re-decoding a few seconds of audio costs
only tens of milliseconds (int8 RTF ≈ 0.005), so re-decoding the utterance is cheap. The 20 s cap bounds the cost of
each decode. A true streaming model is on the roadmap.

Files: `server.py` (HTTP + WebSocket on one port, protocol in its docstring), `segmenter.py`, `tstt.py` (ctypes
binding), `static/` (page; its microphone worklet is `web/worklet.js`, shared with the web app), `run.sh`, `tests/`.

## Tests

```sh
.venv/bin/python demo/tests/test_stream.py               # WebSocket path, real-time pace, ~60 s
.venv/bin/python demo/tests/test_stream.py --continuous  # back-to-back speech: hits the 20 s cut
.venv/bin/python demo/tests/test_browser.py              # headless Chrome with a WAV as fake microphone
node demo/tests/test_resampler.mjs                       # AudioWorklet resampler
```

The tests cover the WebSocket protocol, segmentation and the resampler; a real microphone in a real browser still
needs a human. Measured on an Apple M2 with the 13M int8 model: a partial result appears about 0.1 s after the
audio, and a final one about 0.75 s after you stop speaking (mostly the 700 ms silence timeout).

Dependencies: `numpy` and `websockets` in `.venv` (run.sh installs them with uv if they are missing). The tests also
use `soundfile` and `jiwer`, which the benchmark harness already needs. The page uses no external scripts.
