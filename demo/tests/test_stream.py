"""End-to-end test of the demo server path, no browser or microphone needed.

Builds a recording from LibriSpeech test-clean utterances separated by near-silent gaps, starts demo/server.py on a
free localhost port, and streams the audio over the same WebSocket protocol the page uses, at real-time pace in
50 ms chunks (like the AudioWorklet). Checks that partials appear before each final, that every utterance is
finalized, that the joined finals are identical to decoding the same segments offline, and close to the offline
per-utterance transcripts. Then sends the same audio through
the "file" path. Reports partial decode time, audio->text lag, time to first word and end-of-speech->final latency.

  .venv/bin/python demo/tests/test_stream.py                       # q8, 6 utterances, real time (~60 s)
  .venv/bin/python demo/tests/test_stream.py --model ctc_small.f32.tstt --pace 0   # as fast as possible
  .venv/bin/python demo/tests/test_stream.py --continuous          # no gaps: exercises the max-length cut
  .venv/bin/python demo/tests/test_stream.py --server native       # the same checks against `build/tstt serve`
Both servers report their resident memory (idle after start, and the peak during the run, sampled every 50 ms).
Exit status 0 = all checks passed.
"""
import argparse
import asyncio
import bisect
import json
import os
import random
import re
import socket
import subprocess
import sys
import threading
import time

import jiwer
import numpy as np
import soundfile as sf
from websockets.asyncio.client import connect

HERE = os.path.dirname(os.path.abspath(__file__))
DEMO = os.path.dirname(HERE)
ENGINE = os.path.dirname(DEMO)
sys.path.insert(0, DEMO)
import tstt  # noqa: E402
from segmenter import segment_offline  # noqa: E402

SR = 16000


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z' ]", " ", s.lower())).strip()


def build_audio(n, gap_s, seed, continuous, min_s=3.0, max_s=12.0):
    rows = [l.rstrip("\n").split("\t") for l in open(os.path.join(ENGINE, "data/librispeech/test-clean.tsv"))]
    rows = [r for r in rows if min_s * SR <= int(r[2]) <= max_s * SR]
    rng = random.Random(seed)
    pick = rng.sample(rows, n)
    noise = np.random.default_rng(seed)
    pieces, utts, pos = [], [], 0

    def gap(sec):
        nonlocal pos
        g = (noise.standard_normal(int(sec * SR)) * 3e-4).astype(np.float32)  # about -70 dBFS room noise
        pieces.append(g)
        pos += len(g)

    gap(0.5)
    for i, (uid, path, _, ref) in enumerate(pick):
        a, sr = sf.read(path, dtype="float32")
        assert sr == SR
        utts.append({"id": uid, "start": pos, "end": pos + len(a), "ref": ref.lower(), "audio": a})
        pieces.append(a)
        pos += len(a)
        if not continuous or i == n - 1:
            gap(gap_s if not continuous else 1.0)
    return np.concatenate(pieces), utts


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class RssSampler:
    """Resident set size of a process (ps, KiB -> MiB), sampled in a thread: idle value at start, peak while running."""

    def __init__(self, pid):
        self.pid, self.peak, self.stop = pid, 0.0, False
        self.idle = self.read()
        self.t = threading.Thread(target=self.run, daemon=True)
        self.t.start()

    def read(self):
        try:
            return int(subprocess.run(["ps", "-o", "rss=", "-p", str(self.pid)], capture_output=True, text=True).stdout) / 1024
        except ValueError:
            return 0.0

    def run(self):
        while not self.stop:
            self.peak = max(self.peak, self.read())
            time.sleep(0.05)

    def done(self):
        self.stop = True
        self.t.join()
        return round(self.idle, 1), round(self.peak, 1)


def pct(xs, q):
    return round(float(np.percentile(xs, q)), 1) if len(xs) else None


async def stream(port, audio, model, pace, chunk):
    msgs, sent_n, sent_t = [], [], []
    async with connect(f"ws://127.0.0.1:{port}/ws", max_size=None) as ws:
        hello = json.loads(await ws.recv())
        assert model in hello["models"], hello
        await ws.send(json.dumps({"type": "start", "model": model}))
        done = asyncio.Event()

        async def receiver():
            async for m in ws:
                d = json.loads(m)
                d["_t"] = time.perf_counter()
                msgs.append(d)
                if d["type"] == "stopped":
                    done.set()
                    return

        rx = asyncio.create_task(receiver())
        t0 = time.perf_counter()
        for i in range(0, len(audio), chunk):
            if pace > 0:
                delay = t0 + (i + chunk) / SR / pace - time.perf_counter()  # a chunk is sent when it is "recorded"
                if delay > 0:
                    await asyncio.sleep(delay)
            await ws.send(audio[i:i + chunk].astype("<f4").tobytes())
            sent_n.append(min(i + chunk, len(audio)))
            sent_t.append(time.perf_counter())
        await ws.send(json.dumps({"type": "stop"}))
        await asyncio.wait_for(done.wait(), 60)
        await rx
    return msgs, sent_n, sent_t


async def two_recordings(port, audio, model, chunk):
    """One connection: record, stop, Clear (reset), record again. Segment ids must keep increasing, or the page
    would drop the second recording's partials as stale."""
    rounds = []
    async with connect(f"ws://127.0.0.1:{port}/ws", max_size=None) as ws:
        await ws.recv()
        for r in range(2):
            if r:
                await ws.send(json.dumps({"type": "reset"}))
            await ws.send(json.dumps({"type": "start", "model": model}))
            msgs = []

            async def rx():
                async for m in ws:
                    d = json.loads(m)
                    msgs.append(d)
                    if d["type"] == "stopped":
                        return

            task = asyncio.create_task(rx())
            t0 = time.perf_counter()
            for i in range(0, len(audio), chunk):  # twice real time
                await asyncio.sleep(max(0.0, t0 + (i + chunk) / SR / 2 - time.perf_counter()))
                await ws.send(audio[i:i + chunk].astype("<f4").tobytes())
            await ws.send(json.dumps({"type": "stop"}))
            await asyncio.wait_for(task, 60)
            rounds.append(msgs)
    return rounds


async def file_mode(port, audio, model):
    out = []
    async with connect(f"ws://127.0.0.1:{port}/ws", max_size=None) as ws:
        await ws.recv()
        t = time.perf_counter()
        await ws.send(json.dumps({"type": "file", "name": "test.wav", "model": model}))
        await ws.send(audio.astype("<f4").tobytes())
        async for m in ws:
            d = json.loads(m)
            out.append(d)
            if d["type"] in ("file_done", "error"):
                break
    return out, (time.perf_counter() - t) * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ctc_small.q8.tstt")
    ap.add_argument("--utts", type=int, default=8)
    ap.add_argument("--gap", type=float, default=1.5)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--pace", type=float, default=1.0, help="1 = real time, 0 = as fast as possible")
    ap.add_argument("--chunk-ms", type=float, default=50)
    ap.add_argument("--continuous", action="store_true", help="no gaps between utterances")
    ap.add_argument("--max-wer", type=float, default=0.10,
                    help="allowed WER of live finals vs offline transcripts of the bare utterances (segment padding "
                         "changes a few rare words: about 2-5%% measured)")
    ap.add_argument("--save-wav", help="also write the test recording here (16 kHz PCM16)")
    ap.add_argument("--server-args", default="", help="extra flags for the server")
    ap.add_argument("--server", choices=["python", "native"], default="python",
                    help="python: demo/server.py; native: build/tstt serve (the local app binary)")
    ap.add_argument("--tstt", default=os.path.join(ENGINE, "build", "tstt"), help="binary for --server native")
    ap.add_argument("--json-out", help="also write the results here")
    a = ap.parse_args()

    audio, utts = build_audio(a.utts, a.gap, a.seed, a.continuous)
    if a.save_wav:
        sf.write(a.save_wav, audio, SR, subtype="PCM_16")
    m = tstt.Model(os.path.join(ENGINE, "models", a.model))
    offline = [m.transcribe(u["audio"]) for u in utts]
    # the same utterances cut from the test recording with 0.3 s of its room noise on each side, as the segmenter's
    # pre-roll/tail does: the per-utterance mel normalization makes the model slightly sensitive to such padding
    pad = int(0.3 * SR)
    offline_pad = [m.transcribe(audio[max(0, u["start"] - pad):u["end"] + pad]) for u in utts]
    # exact reference: the segmenter is deterministic (20 ms frames from stream start), so live streaming must cut the
    # same segments as segmenting the whole recording offline, and give the same text
    offline_seg = [t for t in (m.transcribe(sg["audio"]) for sg in segment_offline(audio)) if t.strip()]
    offline_whole = m.transcribe(audio) if len(audio) < 60 * SR else None
    m.close()

    port = free_port()
    if a.server == "native":
        cmd, ready = [a.tstt, "serve", "--port", str(port), "--models-dir", os.path.join(ENGINE, "models")], "listening on"
    else:
        cmd, ready = [sys.executable, os.path.join(DEMO, "server.py"), "--port", str(port)], "tstt demo:"
    srv = subprocess.Popen(cmd + a.server_args.split(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        for line in srv.stdout:
            if ready in line:
                break
        else:
            raise SystemExit("server did not start")
        threading.Thread(target=lambda: [None for _ in srv.stdout], daemon=True).start()  # keep draining its log
        time.sleep(0.5)
        rss = RssSampler(srv.pid)
        msgs, sent_n, sent_t = asyncio.run(stream(port, audio, a.model, a.pace, int(a.chunk_ms * SR / 1000)))
        rss_idle, rss_peak = rss.done()
        fmsgs, file_wall = asyncio.run(file_mode(port, audio, a.model))
        rounds = asyncio.run(two_recordings(port, audio[:utts[min(1, len(utts) - 1)]["end"] + SR], a.model,
                                            int(a.chunk_ms * SR / 1000)))
    finally:
        srv.terminate()
        srv.wait()

    def sent_time(n):
        i = bisect.bisect_left(sent_n, n)
        return sent_t[min(i, len(sent_t) - 1)]

    partials = [d for d in msgs if d["type"] == "partial"]
    finals = [d for d in msgs if d["type"] == "final"]
    finals_txt = [d for d in finals if d["text"].strip()]
    lags = [(d["_t"] - sent_time(d["audio_end"])) * 1000 for d in partials]
    dec = [d["decode_ms"] for d in partials]

    # Time to first word: speech onset (as detected: segment start + the segmenter's 300 ms pre-roll) -> first partial
    # with text for that segment. Speech end -> final: the segmenter keeps 300 ms of trailing silence, so the detected
    # end of speech is audio_end - 300 ms; the final can only come silence_ms after it, plus the decode.
    first_word, end_to_final = [], []
    for f in finals_txt:
        onset = f["audio_start"] + int(0.3 * SR)
        p = next((d for d in partials if d["seg"] == f["seg"] and d["text"].strip()), None)
        if p:
            first_word.append((p["_t"] - sent_time(onset)) * 1000)
        if f["reason"] == "silence":
            end_to_final.append((f["_t"] - sent_time(f["audio_end"] - int(0.3 * SR))) * 1000)

    live = " ".join(d["text"] for d in finals_txt)
    ref_off = " ".join(offline)
    ref_pad = " ".join(offline_pad)
    ref_seg = " ".join(offline_seg)
    ref_gt = " ".join(u["ref"] for u in utts)
    ffin = [d for d in fmsgs if d["type"] == "final"]
    fdone = next((d for d in fmsgs if d["type"] == "file_done"), {})
    ftext = " ".join(d["text"] for d in ffin if d["text"].strip())

    seg_ids_with_partial = {d["seg"] for d in partials}
    finals_with_partial = sum(1 for d in finals_txt if d["seg"] in seg_ids_with_partial)
    big = [d for d in partials if d["seg_sec"] >= max(d2["seg_sec"] for d2 in partials) * 0.9] if partials else []

    r = {
        "server": a.server, "model": a.model, "pace": a.pace, "continuous": a.continuous,
        "rss_idle_mib": rss_idle, "rss_peak_live_mib": rss_peak,
        "audio_sec": round(len(audio) / SR, 2), "utterances": len(utts),
        "partials": len(partials), "finals": len(finals_txt),
        "final_reasons": {k: sum(1 for d in finals if d["reason"] == k) for k in {d["reason"] for d in finals}},
        "finals_preceded_by_partial": finals_with_partial,
        "partial_decode_ms_p50": pct(dec, 50), "partial_decode_ms_p95": pct(dec, 95),
        "partial_decode_ms_max": round(max(dec), 1) if dec else None,
        "longest_partial_seg_sec": round(max(d["seg_sec"] for d in partials), 2) if partials else None,
        "decode_ms_at_longest_seg": pct([d["decode_ms"] for d in big], 50),
        "partial_lag_ms_p50": pct(lags, 50), "partial_lag_ms_p95": pct(lags, 95),
        "partial_interval_ms_p50": pct(np.diff([d["_t"] for d in partials]) * 1000, 50) if len(partials) > 1 else None,
        "first_word_ms_p50": pct(first_word, 50), "first_word_ms_max": round(max(first_word), 1) if first_word else None,
        "speech_end_to_final_ms_p50": pct(end_to_final, 50),
        "speech_end_to_final_ms_max": round(max(end_to_final), 1) if end_to_final else None,
        "live_equals_offline_segmented": norm(live) == norm(ref_seg),
        "file_equals_offline_segmented": norm(ftext) == norm(ref_seg),
        "wer_live_vs_offline_padded": round(jiwer.wer(norm(ref_pad), norm(live)), 4),
        "wer_live_vs_offline_per_utt": round(jiwer.wer(norm(ref_off), norm(live)), 4),
        "wer_live_vs_truth": round(jiwer.wer(norm(ref_gt), norm(live)), 4),
        "wer_offline_per_utt_vs_truth": round(jiwer.wer(norm(ref_gt), norm(ref_off)), 4),
        "wer_offline_padded_vs_truth": round(jiwer.wer(norm(ref_gt), norm(ref_pad)), 4),
        "wer_offline_whole_recording_vs_truth": round(jiwer.wer(norm(ref_gt), norm(offline_whole)), 4)
        if offline_whole is not None else None,
        "file_mode_wer_vs_offline_padded": round(jiwer.wer(norm(ref_pad), norm(ftext)), 4),
        "file_mode_segments": fdone.get("segments"), "file_mode_rtf": fdone.get("rtf"),
        "file_mode_wall_ms": round(file_wall, 1),
    }
    first = [d["seg"] for d in rounds[0] if d["type"] == "final"]
    second = [d for d in rounds[1] if d["type"] in ("partial", "final")]
    r["second_recording_partials"] = sum(1 for d in second if d["type"] == "partial")
    r["segment_ids_increase_across_recordings"] = bool(first) and bool(second) and \
        min(d["seg"] for d in second) > max(first)
    print(json.dumps(r, indent=1))
    if a.json_out:
        with open(a.json_out, "w") as f:
            json.dump(r, f, indent=1)
    fails = []
    if not r["segment_ids_increase_across_recordings"] or not r["second_recording_partials"]:
        fails.append("second recording on the same connection reused segment ids or showed no partials")
    if a.pace > 0 and not partials:
        fails.append("no partials")
    if len(finals_txt) < len(utts) and not a.continuous:
        fails.append(f"{len(finals_txt)} finals < {len(utts)} utterances")
    if a.pace > 0 and finals_with_partial < len(finals_txt):
        fails.append("a final was not preceded by any partial")
    if not r["live_equals_offline_segmented"]:
        fails.append("live finals differ from offline decoding of the same segments")
    if not r["file_equals_offline_segmented"]:
        fails.append("file-mode finals differ from offline decoding of the same segments")
    if r["wer_live_vs_offline_per_utt"] > a.max_wer:
        fails.append(f"live WER vs offline per-utterance {r['wer_live_vs_offline_per_utt']} > {a.max_wer}")
    if a.continuous and "max_len" not in r["final_reasons"]:
        fails.append("continuous run never hit the max-length cut")
    if a.pace >= 1 and r["partial_lag_ms_p95"] is not None and r["partial_lag_ms_p95"] > 1000:
        fails.append(f"partial lag p95 {r['partial_lag_ms_p95']} ms > 1000")
    if fails:
        print("\n--- live finals ---\n" + live + "\n--- offline, same segments ---\n" + ref_seg)
        print("FAIL: " + "; ".join(fails))
        sys.exit(1)
    print("PASS")


if __name__ == "__main__":
    main()
