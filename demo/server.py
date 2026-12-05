"""Live pseudo-streaming transcription demo server (localhost only).

One port serves the page (static files) and the WebSocket endpoint /ws. It also serves the web app (web/, "Local
app" mode): with --web the WebSocket accepts the web app's origins (WEB_ORIGINS below), and --allow-origin adds
others. It always listens on 127.0.0.1 only, and the browser's Origin header must be on the list (a page on any other
site cannot use it). Protocol (JSON text frames + binary audio):

  server -> {"type":"hello", "models":[...], "default":name, "web_default":name, "config":{...}}
            (web_default: the model the web app asks for, the most accurate int8 model present)
  client -> {"type":"start", "model":name}            then binary frames: float32 LE, 16 kHz mono
  server -> {"type":"ready", "model":name, "info":str, "load_ms":x}
  server -> {"type":"partial", "seg":k, "text":..., "decode_ms":x, "seg_sec":x, "audio_start":n, "audio_end":n}
  server -> {"type":"final",   "seg":k, "text":..., "decode_ms":x, "seg_sec":x, "audio_start":n, "audio_end":n,
             "reason":"silence"|"max_len"|"flush"}
  (audio_start/audio_end: stream sample indices of the decoded segment, so the client can measure audio->text lag)
  client -> {"type":"stop"}                           (after its last audio frame)
  server -> {"type":"stopped", "segments":n, "audio_sec":x}
  client -> {"type":"file", "name":..., "model":name} then ONE binary frame: the whole file as float32 16 kHz
  server -> "final" messages (with "source":"file"), then {"type":"file_done", ...}
  server -> {"type":"error", "message":...}

All engine calls go through one worker thread (a model object is not thread-safe; this also serializes model loads).
Partials are never queued: the decode loop re-decodes the current segment at most every --interval-ms, and only after
the previous decode has finished.
"""
import argparse
import asyncio
import glob
import json
import logging
import mimetypes
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from websockets.asyncio.server import serve
from websockets.datastructures import Headers
from websockets.http11 import Response

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tstt  # noqa: E402
from segmenter import SR, Segmenter, segment_offline  # noqa: E402

STATIC = os.path.join(HERE, "static")
WEB = os.path.join(tstt.ENGINE_DIR, "web")
# the public web app, and its local dev server (web/serve.py, default port 8000)
WEB_ORIGINS = ["https://tstt.spelabs.ai", "https://spelabs-ai.github.io",
               "http://127.0.0.1:8000", "http://localhost:8000"]
WEB_APP_URL = "https://tstt.spelabs.ai/"
MODELS_DIR = os.path.join(tstt.ENGINE_DIR, "models")
DEFAULT_MODEL = "ctc_small.q8.tstt"
log = logging.getLogger("tstt-demo")

ENGINE = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tstt")
_models = {}


def list_models():
    names = sorted(os.path.basename(p) for p in glob.glob(os.path.join(MODELS_DIR, "*.tstt")))
    # default first, then the documented ones, then anything else
    order = [DEFAULT_MODEL, "tiny.q8.tstt", "ctc_small.q4gptq.tstt", "ctc_small.f32.tstt"]
    return [n for n in order if n in names] + [n for n in names if n not in order]


def web_model(models):
    """The model the web app uses in Local app mode: the most accurate int8 model present, else the default."""
    for pat in ("accurate.q8.tstt", "parakeet", "pk110t.q8.tstt", "pk110.q8.tstt"):
        for n in models:
            if n == pat or (pat == "parakeet" and "parakeet" in n and ".q8." in n):
                return n
    return models[0] if models else None


def _get_model(name):
    """Runs on the engine thread. name must come from list_models() (never a client-supplied path)."""
    if name not in _models:
        t = time.perf_counter()
        _models[name] = tstt.Model(os.path.join(MODELS_DIR, name))
        _models[name].load_ms = (time.perf_counter() - t) * 1000
    return _models[name]


def _decode(name, audio):
    m = _get_model(name)
    t = time.perf_counter()
    text = m.transcribe(audio)
    return text, (time.perf_counter() - t) * 1000


async def engine(fn, *args):
    return await asyncio.get_running_loop().run_in_executor(ENGINE, fn, *args)


class Session:
    def __init__(self, ws, cfg):
        self.ws, self.cfg = ws, cfg
        self.model = None
        self.seg = None
        self.jobs = asyncio.Queue()
        self.task = None
        self.n_final = 0    # non-empty finals (shown as "segments"; Clear resets it)
        self.seg_index = 0  # segment id, increases for the whole connection: the page drops partials with an id
                            # it has already finalized, so ids must never be reused (not even after Clear)
        self.mode = None  # "live" | "file" | None

    async def send(self, **msg):
        await self.ws.send(json.dumps(msg))

    def new_segmenter(self):
        c = self.cfg
        return Segmenter(silence_ms=c.silence_ms, max_seg_s=c.max_seg_s)

    # ---------------------------------------------------------------- live
    async def start(self, model):
        if self.mode == "live":
            return
        self.model = model
        self.seg = self.new_segmenter()
        self.mode = "live"
        self.jobs = asyncio.Queue()
        self.task = asyncio.create_task(self.decode_loop(self.seg, self.jobs))
        m = await engine(_get_model, model)
        await self.send(type="ready", model=model, info=m.info, load_ms=round(m.load_ms, 1))

    def audio(self, data):
        if self.mode != "live":
            return
        x = np.frombuffer(data, dtype="<f4")
        if not np.all(np.isfinite(x)):
            x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        for s in self.seg.feed(np.clip(x, -1.0, 1.0)):
            self.jobs.put_nowait(("final", s))

    async def stop(self):
        if self.mode != "live":
            await self.send(type="stopped", segments=self.n_final, audio_sec=0)
            return
        self.mode = None
        last = self.seg.flush()
        if last is not None:
            self.jobs.put_nowait(("final", last))
        self.jobs.put_nowait(("stop", None))
        await self.task  # drains finals, sends "stopped"

    async def decode_loop(self, seg, jobs):
        interval = self.cfg.interval_ms / 1000
        last_t, last_version = 0.0, -1
        while True:
            wait = max(0.0, interval - (time.perf_counter() - last_t))
            try:
                kind, s = await asyncio.wait_for(jobs.get(), timeout=wait)
            except asyncio.TimeoutError:
                kind, s = None, None
            if kind == "final":
                text, ms = await engine(_decode, self.model, s["audio"])
                dur = len(s["audio"]) / SR
                if text.strip():
                    self.n_final += 1
                await self.send(type="final", seg=self.seg_index, text=text, decode_ms=round(ms, 1),
                                seg_sec=round(dur, 3), audio_start=s["start"], audio_end=s["end"], reason=s["reason"])
                self.seg_index += 1
                last_version = -1
                continue
            if kind == "stop":
                await self.send(type="stopped", segments=self.n_final, audio_sec=round(seg.total_samples / SR, 2),
                                peak_db=round(seg.peak_db, 1), floor_db=round(seg.floor, 1))
                return
            # partial tick: only if there is speech, the audio changed, and no final is waiting
            if seg.has_speech and seg.version != last_version and jobs.empty():
                last_version = seg.version
                audio_start, audio = seg.seg_start, seg.current()
                audio_end = audio_start + len(audio)
                last_t = time.perf_counter()
                text, ms = await engine(_decode, self.model, audio)
                if jobs.empty():  # a final for this segment may have been queued meanwhile; it supersedes us
                    await self.send(type="partial", seg=self.seg_index, text=text, decode_ms=round(ms, 1),
                                    seg_sec=round(len(audio) / SR, 3), audio_start=audio_start, audio_end=audio_end)
            else:
                last_t = time.perf_counter()

    # ---------------------------------------------------------------- file
    async def transcribe_file(self, name, model, data):
        x = np.frombuffer(data, dtype="<f4")
        x = np.clip(np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0), -1.0, 1.0)
        if len(x) > tstt.MAX_SAMPLES:
            await self.send(type="error", message="file longer than 1 hour")
            return
        t0 = time.perf_counter()
        segs = await engine(lambda: segment_offline(x, silence_ms=self.cfg.silence_ms, max_seg_s=self.cfg.max_seg_s))
        total_ms = 0.0
        for s in segs:
            text, ms = await engine(_decode, model, s["audio"])
            total_ms += ms
            if text.strip():
                self.n_final += 1
                await self.send(type="final", source="file", seg=self.seg_index, text=text, decode_ms=round(ms, 1),
                                seg_sec=round(len(s["audio"]) / SR, 3), audio_end=s["end"], reason=s["reason"])
                self.seg_index += 1
        dur = len(x) / SR
        await self.send(type="file_done", name=name, audio_sec=round(dur, 2), segments=len(segs),
                        decode_ms=round(total_ms, 1), wall_ms=round((time.perf_counter() - t0) * 1000, 1),
                        rtf=round(total_ms / 1000 / dur, 4) if dur else 0)


async def handler(ws, cfg):
    sess = Session(ws, cfg)
    models = list_models()
    await sess.send(type="hello", models=models, default=models[0] if models else None, web_default=web_model(models),
                    config={"interval_ms": cfg.interval_ms, "silence_ms": cfg.silence_ms, "max_seg_s": cfg.max_seg_s})
    pending_file = None
    try:
        async for msg in ws:
            if isinstance(msg, bytes):
                if pending_file is not None:
                    name, model = pending_file
                    pending_file = None
                    await sess.transcribe_file(name, model, msg)
                else:
                    sess.audio(msg)
                continue
            try:
                m = json.loads(msg)
            except ValueError:
                await sess.send(type="error", message="bad JSON")
                continue
            t = m.get("type")
            model = m.get("model") or (models[0] if models else None)
            if t in ("start", "file") and model not in models:
                await sess.send(type="error", message=f"unknown model {model!r}")
                continue
            if t == "start":
                try:
                    await sess.start(model)
                except Exception as e:  # model failed to load
                    sess.mode = None
                    if sess.task:
                        sess.task.cancel()
                    await sess.send(type="error", message=f"could not load {model}: {e}")
            elif t == "stop":
                await sess.stop()
            elif t == "file":
                if sess.mode == "live":
                    await sess.send(type="error", message="stop recording before transcribing a file")
                else:
                    pending_file = (os.path.basename(str(m.get("name", "file"))), model)
            elif t == "reset":
                sess.n_final = 0
            else:
                await sess.send(type="error", message=f"unknown message type {t!r}")
    finally:
        if sess.task and not sess.task.done():
            sess.task.cancel()


STATIC_FILES = {"/": "index.html", "/index.html": "index.html", "/app.js": "app.js", "/style.css": "style.css",
                "/worklet.js": os.path.join(WEB, "worklet.js")}  # the mic resampler is shared with the web app


def process_request(connection, request):
    path = request.path.split("?", 1)[0]
    if path == "/ws":
        return None  # WebSocket handshake
    name = STATIC_FILES.get(path)
    if name is None:
        return connection.respond(404, "not found\n")
    with open(os.path.join(STATIC, name), "rb") as f:
        body = f.read()
    ctype = {"js": "text/javascript", "html": "text/html", "css": "text/css"}.get(name.rsplit(".", 1)[1]) \
        or mimetypes.guess_type(name)[0]
    headers = Headers([("Content-Type", f"{ctype}; charset=utf-8"), ("Content-Length", str(len(body))),
                       ("Cache-Control", "no-store"), ("Connection", "close")])
    return Response(200, "OK", headers, body)


async def main(cfg):
    host = "127.0.0.1"  # never expose beyond this machine
    origins = [f"http://127.0.0.1:{cfg.port}", f"http://localhost:{cfg.port}", None]  # None = non-browser clients
    if cfg.web:
        origins += WEB_ORIGINS
    origins += [o.rstrip("/") for o in cfg.allow_origin]
    if cfg.preload:
        names = list_models()
        m = await engine(_get_model, web_model(names) if cfg.web else names[0])
        log.info("preloaded %s (%s)", m.name, m.info)
    async with serve(lambda ws: handler(ws, cfg), host, cfg.port, process_request=process_request,
                     origins=origins, max_size=tstt.MAX_SAMPLES * 4 + 1024, compression=None) as server:
        port = server.sockets[0].getsockname()[1]
        print(f"tstt demo: http://127.0.0.1:{port}/  (Ctrl-C to stop)", flush=True)
        extra = [o for o in origins[3:]]
        if extra:
            print("tstt: also accepting the web app from " + ", ".join(extra), flush=True)
        if cfg.web:
            print(f"Open {WEB_APP_URL} and pick Local app" +
                  (f" (this server is on port {port}: open {WEB_APP_URL}?port={port})" if port != 8765 else ""), flush=True)
        await server.serve_forever()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8765)))
    ap.add_argument("--interval-ms", type=float, default=250, help="partial re-decode period")
    ap.add_argument("--silence-ms", type=float, default=700, help="silence that ends an utterance")
    ap.add_argument("--max-seg-s", type=float, default=20, help="longest segment before a forced cut")
    ap.add_argument("--no-preload", dest="preload", action="store_false")
    ap.add_argument("--models-dir", default=MODELS_DIR, help="directory of .tstt models (default: models/)")
    ap.add_argument("--web", action="store_true",
                    help="accept the web app (" + ", ".join(WEB_ORIGINS) + ") as a client")
    ap.add_argument("--allow-origin", action="append", default=[], metavar="ORIGIN",
                    help="also accept WebSocket connections from this page origin, e.g. http://127.0.0.1:9000 "
                         "(repeatable)")
    cfg = ap.parse_args()
    MODELS_DIR = cfg.models_dir
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("websockets").setLevel(logging.WARNING)
    try:
        asyncio.run(main(cfg))
    except KeyboardInterrupt:
        pass
    except OSError as e:
        sys.exit(f"tstt demo: cannot listen on 127.0.0.1:{cfg.port}: {e} (another server running? try PORT=...)")
