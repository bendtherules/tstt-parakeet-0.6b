"""End-to-end tests of the web app (web/) in headless Chrome, through Playwright. No human needed.

  python web/tests/test_web.py [--shots DIR] [--chrome-channel chrome]

Needs Playwright (pip install playwright) and Google Chrome (channel "chrome"), numpy, soundfile, jiwer, node, the
native builds (make, make shared), the WASM builds (make wasm), models/ctc_small.q8.tstt and LibriSpeech under
data/librispeech. Everything runs on 127.0.0.1: web/serve.py serves the page, demo/server.py is the local app.

Checks:
  1. page load: zero requests to anything but the page's own origin (workers and the audio worklet included);
     page weight without the model; the demo plays (words appear) and the model is NOT downloaded on open.
  2. "In browser", samples fed through the page's engine (test hook tsttWeb.transcribeSamples: same worker, segmenter
     and WASM as the microphone path, 50 ms chunks): finals identical, byte for byte, to the Node run of the same
     engine (web/tests/wasm_lib_run.mjs), for SIMD128 and relaxed SIMD; speed and model load time (first download,
     then from Cache Storage) measured. Agreement with the native engine is reported (see test_parity.py for why
     it is not always byte-identical).
  3. "In browser", fake microphone (a WAV played by Chrome's fake capture device): tap the cube, wait, tap again;
     the transcript must match the native engine's offline transcript of the same audio (WER <= 0.15). Not
     byte-identical by design: the WAV goes through Chrome's capture at 48 kHz and the page's resampler back to
     16 kHz, so the samples (and where the segmenter cuts) differ slightly from the file.
  4. "Local app", page served from a different origin than demo/server.py (stands in for GitHub Pages): first with
     the origin not allowed (the server must refuse; the page shows the setup instructions), then with
     --allow-origin: fake microphone -> transcript arrives and matches the server model's offline transcript.
  5. Accurate model (models/accurate.q8.tstt, chunked: the page fetches accurate.q8.tstt.json + .partN, which
     web/serve.py generates), with the service worker ON, as on GitHub Pages: the page becomes cross-origin isolated
     (the service worker's COOP/COEP, one reload), the threaded build runs with 4 threads, and its finals are
     byte-identical to the one-thread Node run. Then, on a server throttled to 200 Mbit/s: pick Accurate in the UI,
     tap, Cancel during the download (the previous state comes back; downloaded chunks stay cached), tap again (the
     download resumes: the cached chunks are not fetched again), listen with the fake microphone (WER vs native),
     switch back to Tiny (status line follows). Skipped if models/accurate.q8.tstt is missing.
  Chrome's command-line flags and Playwright's bypass_csp (its waits evaluate strings, which the page's CSP forbids)
  are test-only.
"""
import argparse
import asyncio
import base64
import gzip
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from urllib.parse import urlparse

import jiwer
import numpy as np
import soundfile as sf
from playwright.async_api import async_playwright

HERE = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.dirname(HERE)
ENGINE = os.path.dirname(WEB)
sys.path.insert(0, os.path.join(ENGINE, "demo"))
sys.path.insert(0, os.path.join(ENGINE, "demo", "tests"))
sys.path.insert(0, HERE)
import tstt  # noqa: E402
from test_stream import build_audio, free_port, norm  # noqa: E402
from test_parity import native_stream  # noqa: E402

MODEL = os.path.join(ENGINE, "models", "ctc_small.q8.tstt")
ACCURATE = os.path.join(ENGINE, "models", "accurate.q8.tstt")
fails = []


def check(ok, msg):
    print(("ok   " if ok else "FAIL ") + msg, flush=True)
    if not ok:
        fails.append(msg)


def start(cmd, ready):
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        if ready in line:
            return p
    raise RuntimeError(f"{cmd} did not start")


def wait_http(url):
    for _ in range(100):
        try:
            urllib.request.urlopen(url, timeout=1)
            return
        except OSError:
            time.sleep(0.1)


def node_stream(variant, f32, model=MODEL):
    r = subprocess.run(["node", "--no-warnings", os.path.join(HERE, "wasm_lib_run.mjs"), variant, model, "stream", f32],
                       capture_output=True, text=True, check=True)
    return json.loads(r.stdout)["segments"]


async def new_page(browser, w=1280, h=800, mobile=False):
    ctx = await browser.new_context(viewport={"width": w, "height": h}, bypass_csp=True, is_mobile=mobile,
                                    has_touch=mobile, device_scale_factor=2 if mobile else 1)
    reqs = []
    ctx.on("request", lambda r: reqs.append(r))
    page = await ctx.new_page()
    page.on("pageerror", lambda e: fails.append(f"page error: {e}"))
    return ctx, page, reqs


async def listen(page, sec, shot=None, phone_shot=None):
    await page.click("#cube")
    await page.wait_for_function("tsttWeb.state === 'listening' || document.getElementById('hint').classList.contains('err')",
                                 timeout=60000)
    if await page.evaluate("tsttWeb.state") != "listening":
        return {"error": await page.inner_text("#hint")}
    t0 = time.time()
    if shot:
        await page.wait_for_function("document.getElementById('lines').textContent.trim().split(/\\s+/).length > 8",
                                     timeout=sec * 1000)
        await page.screenshot(path=shot)
        if phone_shot:
            await page.set_viewport_size({"width": 390, "height": 844})
            await asyncio.sleep(1.5)
            await page.screenshot(path=phone_shot)
            await page.set_viewport_size({"width": 1280, "height": 800})
    await asyncio.sleep(max(0, sec - (time.time() - t0)))
    await page.click("#cube")
    await page.wait_for_function("tsttWeb.state === 'stopped' || tsttWeb.state === 'setup'", timeout=30000)
    return await page.evaluate("""({finals: tsttWeb.finals, hint: document.getElementById('hint').textContent,
        status: document.getElementById('status').textContent, sent: tsttWeb.sent,
        partials: tsttWeb.events.filter(e => e.type === 'partial').length,
        rate: (tsttWeb.events.find(e => e.type === 'rec_start') || {}).sampleRate,
        copy: !document.getElementById('copy').hidden})""")


async def accurate_tests(browser, base, audio, f32, b64, utts, shot, results, tmp):
    want = node_stream("relaxed", f32, ACCURATE)
    ctx, page, reqs = await new_page(browser)
    await page.goto(base + "?model=accurate")  # service worker on
    await asyncio.sleep(2.5)  # the service worker's one reload (cross-origin isolation)
    await page.wait_for_function("self.crossOriginIsolated === true", timeout=15000)
    await page.wait_for_function("!!(window.tsttWeb && tsttWeb.transcribeSamples)")
    feed = """async (b64) => { const b = Uint8Array.from(atob(b64), c => c.charCodeAt(0));
        return await tsttWeb.transcribeSamples(new Float32Array(b.buffer)); }"""
    r = await page.evaluate(feed, b64)
    th = r["info"]["threads"]
    check(r["finals"] == want, f"accurate: {len(want)} finals byte-identical to the one-thread Node run "
                               f"(page: build {r['info']['variant']}, {th} threads)")
    check(th > 1 and r["info"]["variant"].endswith("-mt"),
          "accurate: the service worker made the page cross-origin isolated and the threaded build runs")
    parts = sorted({urlparse(x.url).path for x in reqs if ".tstt.part" in x.url})
    man = [x for x in reqs if x.url.split("?")[0].endswith("accurate.q8.tstt.json")]
    check(len(parts) == 5 and man and not any(x.url.endswith("accurate.q8.tstt") for x in reqs),
          f"accurate: chunked download (manifest + {len(parts)} chunks, never the whole file)")
    hosts = {urlparse(x.url).netloc for x in reqs}
    check(len(hosts) == 1, f"accurate: no request outside the page origin ({sorted(hosts)})")
    mem = r["info"]["memory"]
    results["browser_accurate"] = {"speed_x_realtime": round(r["final_speed"], 1), "first_load_ms": round(r["load_ms"]),
                                   "threads": th, "build": r["info"]["variant"], "heap_mb": round(mem["heap"] / 1e6, 1)}
    print(f"     accurate: {r['final_speed']:.0f}x real time, {th} threads, first load {r['load_ms']:.0f} ms, "
          f"wasm heap {mem['heap'] / 1e6:.0f} MB")
    await ctx.close()

    # UI: model choice, cancel + resume, listen, switch back (throttled server so the download can be seen)
    port = free_port()
    srv = start([sys.executable, os.path.join(WEB, "serve.py"), "--port", str(port), "--throttle-mbit", "200"],
                "tstt web app")
    try:
        tbase = f"http://127.0.0.1:{port}/"
        ctx, page, reqs = await new_page(browser)
        await page.goto(tbase)
        await asyncio.sleep(2.5)  # the service worker's one reload (cross-origin isolation)
        await page.wait_for_function("self.crossOriginIsolated === true && tsttWeb.state === 'demo'", timeout=15000)
        await page.click("#models button[data-model=accurate]")
        await asyncio.sleep(0.5)
        if shot("x"):
            await page.screenshot(path=shot("accurate-choice-desktop.png"))
        hint = await page.inner_text("#hint")
        check("117 MB" in hint, f"accurate: picking it says what it costs ({hint!r})")
        await page.click("#cube")
        # wait past 30%: the first chunk (24 MiB of 117 MB, ~22%) is then complete and cached, so the resume below
        # must skip it (cancelling inside the first chunk legitimately keeps nothing)
        await page.wait_for_function("document.getElementById('hint').textContent.match(/Downloading.* ([3-9]\\d)%/)",
                                     timeout=30000)
        if shot("x"):
            await page.screenshot(path=shot("accurate-downloading-desktop.png"))
        await page.click("#cancel")
        await page.wait_for_function("tsttWeb.state === 'idle'", timeout=10000)
        hint = await page.inner_text("#hint")
        n1 = len({x.url for x in reqs if ".tstt.part" in x.url})
        check("cancelled" in hint, f"accurate: Cancel stops the download ({hint!r}, {n1} chunk requests)")
        before = len(reqs)
        r = await listen(page, len(audio) / 16000 + 2.5, shot("accurate-listening-desktop.png"),
                         shot("accurate-listening-phone.png"))
        again = {x.url for x in reqs[before:] if ".tstt.part" in x.url}
        check(len(again) < 5, f"accurate: the download resumed ({len(again)} of 5 chunks fetched again)")
        text = " ".join(r.get("finals", []))
        m = tstt.Model(ACCURATE)
        offline = " ".join(m.transcribe(u["audio"]) for u in utts)
        m.close()
        w = jiwer.wer(norm(offline), norm(text)) if text else 1.0
        check("error" not in r and w <= 0.15, f"accurate mic: transcript vs native offline WER {w:.3f} "
                                              f"({r.get('partials')} partials; {r.get('status')})")
        check("Accurate model" in r.get("status", ""), "accurate: the status line names the model")
        results["browser_accurate_mic"] = {"wer_vs_native_offline": round(w, 4), "text": text, "status": r.get("status")}
        await page.click("#models button[data-model=tiny]")
        await asyncio.sleep(0.5)
        st_line = await page.inner_text("#status")
        check("Tiny model" in st_line, f"model switch: status line shows Tiny ({st_line!r})")
        r = await page.evaluate(feed, b64)
        check(r["info"]["id"] == "tiny" and r["finals"] == node_stream("relaxed", f32),
              "model switch: Tiny loads (from the cache) and gives its own finals again")
        await ctx.close()
        if shot("x"):  # phone: the choice and a download in progress
            ctx, page, _ = await new_page(browser, 390, 844, mobile=True)
            await page.goto(tbase)
            await asyncio.sleep(2.5)  # the service worker's one reload (cross-origin isolation)
            await page.wait_for_function("self.crossOriginIsolated === true && tsttWeb.state === 'demo'", timeout=15000)
            await page.click("#models button[data-model=accurate]")
            await asyncio.sleep(0.5)
            await page.screenshot(path=shot("accurate-choice-phone.png"))
            await page.click("#cube")
            await page.wait_for_function("document.getElementById('hint').textContent.match(/Downloading.* ([3-9]\\d)%/)",
                                         timeout=30000)
            await page.screenshot(path=shot("accurate-downloading-phone.png"))
            await page.click("#cancel")
            await ctx.close()
    finally:
        srv.terminate()
        srv.wait()


async def main(a):
    tmp = tempfile.mkdtemp(prefix="tstt-web-test-")
    shots = a.shots
    if shots:
        os.makedirs(shots, exist_ok=True)
    shot = (lambda n: os.path.join(shots, n)) if shots else (lambda n: None)

    # audio: LibriSpeech test-clean utterances with quiet gaps
    audio, utts = build_audio(4, 1.5, 2, False)
    audio = np.clip(audio, -1, 1).astype(np.float32)
    f32 = os.path.join(tmp, "a.f32")
    audio.tofile(f32)
    mic_audio = np.concatenate([np.zeros(16000, np.float32), audio])
    wav = os.path.join(tmp, "speech.wav")
    sf.write(wav, mic_audio, 16000, subtype="PCM_16")
    m = tstt.Model(MODEL)
    offline_tiny = " ".join(m.transcribe(u["audio"]) for u in utts)
    native_segs = native_stream(m, audio)
    m.close()

    web_port, alt_port, app_port = free_port(), free_port(), free_port()
    web = start([sys.executable, os.path.join(WEB, "serve.py"), "--port", str(web_port)], "tstt web app")
    alt = start([sys.executable, os.path.join(WEB, "serve.py"), "--port", str(alt_port)], "tstt web app")
    base = f"http://127.0.0.1:{web_port}/"
    procs = [web, alt]
    results = {}
    try:
        async with async_playwright() as p:
            chrome_args = ["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
                           f"--use-file-for-fake-audio-capture={wav}%noloop", "--disable-features=AudioServiceSandbox",
                           "--autoplay-policy=no-user-gesture-required"]
            browser = await p.chromium.launch(channel=a.chrome_channel, headless=True, args=chrome_args)

            # ---------------------------------------------------------------- 1. page load
            ctx, page, reqs = await new_page(browser)
            await page.goto(base + "?nosw")
            await page.wait_for_function("document.getElementById('lines').textContent.trim().length > 0", timeout=10000)
            await asyncio.sleep(3)
            await page.screenshot(path=shot("idle-demo-desktop.png")) if shots else None
            hosts = {urlparse(r.url).netloc for r in reqs}
            check(hosts == {f"127.0.0.1:{web_port}"}, f"page load: requests only to its own origin ({sorted(hosts)})")
            check(not any(r.url.endswith(".tstt") for r in reqs), "page load: the model is not downloaded on open")
            check(await page.evaluate("tsttWeb.state") == "demo", "page load: the demo is playing")
            files = sorted({urlparse(r.url).path for r in reqs})
            raw = gz = 0
            for f in files:
                path = os.path.join(WEB, "index.html" if f == "/" else f.lstrip("/"))
                data = open(path, "rb").read()
                raw += len(data)
                gz += len(gzip.compress(data, 9))
            results["page_load_files"] = files
            results["page_weight_bytes"] = raw
            results["page_weight_gzip_bytes"] = gz
            print(f"     page weight on open: {raw / 1024:.0f} KiB in {len(files)} files ({gz / 1024:.0f} KiB gzipped)")
            await ctx.close()
            if shots:
                ctx, page, _ = await new_page(browser, 390, 844, mobile=True)
                await page.goto(base + "?nosw")
                await page.wait_for_function("document.getElementById('lines').textContent.trim().length > 0")
                await asyncio.sleep(3)
                await page.screenshot(path=shot("idle-demo-phone.png"))
                await ctx.close()

            # ---------------------------------------------------------------- 2. browser engine, exact
            b64 = base64.b64encode(audio.tobytes()).decode()
            for variant in ("simd128", "relaxed"):
                want = node_stream(variant, f32)
                ctx, page, reqs = await new_page(browser)
                await page.goto(base + f"?nosw&variant={variant}")
                await page.wait_for_function("!!(window.tsttWeb && tsttWeb.transcribeSamples)")
                feed = f"""async (b64) => {{ const b = Uint8Array.from(atob(b64), c => c.charCodeAt(0));
                    return await tsttWeb.transcribeSamples(new Float32Array(b.buffer)); }}"""
                r1 = await page.evaluate(feed, b64)
                # second visit: same browser profile, model from Cache Storage
                await page.reload()
                await page.wait_for_function("!!(window.tsttWeb && tsttWeb.transcribeSamples)")
                r2 = await page.evaluate(feed, b64)
                check(r1["finals"] == want, f"browser {variant}: {len(want)} finals byte-identical to the Node run of the "
                                            "same engine")
                check(r2["finals"] == want and r2["info"]["cached"], f"browser {variant}: second visit loads the model "
                                                                     "from Cache Storage, same finals")
                same_native = sum(x == y for x, y in zip(r1["finals"], native_segs))
                bounds = [(s["start"], s["end"]) for s in r1["finals"]] == [(s["start"], s["end"]) for s in native_segs]
                check(bounds, f"browser {variant}: segment boundaries identical to demo/segmenter.py "
                              f"(texts byte-identical to native: {same_native}/{len(native_segs)})")
                n_model = sum(1 for r in reqs if r.url.endswith(".tstt"))
                results[f"browser_{variant}"] = {"speed_x_realtime": round(r1["final_speed"], 1),
                                                 "speed_2nd_run": round(r2["final_speed"], 1),
                                                 "first_load_ms": round(r1["load_ms"]),
                                                 "cached_load_ms": round(r2["load_ms"]),
                                                 "model_requests": n_model, "texts_identical_to_native": same_native}
                print(f"     {variant}: {r1['final_speed']:.0f}x / {r2['final_speed']:.0f}x real time; model first load "
                      f"{r1['load_ms']:.0f} ms (download+load), cached {r2['load_ms']:.0f} ms")
                await ctx.close()

            # ---------------------------------------------------------------- 3. browser, fake microphone
            ctx, page, reqs = await new_page(browser)
            await page.goto(base + "?nosw")
            await page.wait_for_function("tsttWeb.state === 'demo'")
            r = await listen(page, len(mic_audio) / 16000 + 1.5, shot("listening-desktop.png"), shot("listening-phone.png"))
            text = " ".join(r.get("finals", []))
            w = jiwer.wer(norm(offline_tiny), norm(text)) if text else 1.0
            check("error" not in r and w <= 0.15, f"browser mic: transcript vs native offline WER {w:.3f} "
                                                  f"({r.get('partials')} partials, mic at {r.get('rate')} Hz)")
            check(r.get("copy"), "browser mic: Copy is offered after stopping")
            if shots:
                await page.screenshot(path=shot("stopped-desktop.png"))
            results["browser_mic"] = {"wer_vs_native_offline": round(w, 4), "text": text, "status": r.get("status")}
            hosts = {urlparse(x.url).netloc for x in reqs}
            check(hosts == {f"127.0.0.1:{web_port}"}, f"browser mic: no request outside the page origin ({sorted(hosts)})")
            await ctx.close()

            # ---------------------------------------------------------------- 4. local app, other origin
            origin = f"http://127.0.0.1:{alt_port}"
            app = start([sys.executable, os.path.join(ENGINE, "demo", "server.py"), "--port", str(app_port),
                         "--no-preload"], "tstt demo:")
            procs.append(app)
            ctx, page, _ = await new_page(browser)
            await page.goto(f"{origin}/?nosw&mode=local&port={app_port}")
            await asyncio.sleep(3)
            st = await page.evaluate("tsttWeb.state")
            check(st == "setup", f"local, origin not allowed: refused, page shows the setup instructions (state {st})")
            if shots:
                await page.screenshot(path=shot("local-not-running-desktop.png"))
            await ctx.close()
            app.terminate()
            app.wait()
            if shots:
                ctx, page, _ = await new_page(browser, 390, 844, mobile=True)
                await page.goto(f"{origin}/?nosw&mode=local&port={app_port}")
                await asyncio.sleep(2)
                await page.screenshot(path=shot("local-not-running-phone.png"))
                await ctx.close()

            app = start([sys.executable, os.path.join(ENGINE, "demo", "server.py"), "--port", str(app_port),
                         "--web", "--allow-origin", origin], "tstt demo:")
            procs.append(app)
            ctx, page, reqs = await new_page(browser)
            await page.goto(f"{origin}/?nosw&mode=local&port={app_port}")
            await page.wait_for_function("tsttWeb.mode === 'local' && tsttWeb.state === 'demo'", timeout=20000)
            hello_model = await page.evaluate("document.getElementById('status').textContent")
            r = await listen(page, len(mic_audio) / 16000 + 1.5, shot("local-listening-desktop.png"))
            text = " ".join(r.get("finals", []))
            model_name = (await page.evaluate("tsttWeb.model")) or ""
            mm = tstt.Model(os.path.join(ENGINE, "models", model_name)) if model_name else None
            offline = " ".join(mm.transcribe(u["audio"]) for u in utts) if mm else ""
            w = jiwer.wer(norm(offline), norm(text)) if text and offline else 1.0
            check("error" not in r and w <= 0.15, f"local app ({model_name}) from another origin: transcript vs the same "
                                                  f"model offline WER {w:.3f} ({r.get('partials')} partials)")
            hosts = {urlparse(x.url).netloc for x in reqs}
            check(hosts <= {f"127.0.0.1:{alt_port}", f"127.0.0.1:{app_port}"},
                  f"local app: requests only to the page origin and the local app ({sorted(hosts)})")
            results["local"] = {"model": model_name, "wer_vs_offline": round(w, 4), "text": text,
                                "status_idle": hello_model, "status": r.get("status")}
            await ctx.close()

            # ---------------------------------------------------------------- 5. Accurate model, chunks, threads
            if os.path.exists(ACCURATE):
                await accurate_tests(browser, base, audio, f32, b64, utts, shot, results, tmp)
            else:
                print("skip Accurate model tests: models/accurate.q8.tstt not found")
            await browser.close()
    finally:
        for pr in procs:
            pr.terminate()
            pr.wait()
        shutil.rmtree(tmp, ignore_errors=True)

    print(json.dumps(results, indent=1))
    print("--- native offline (tiny) ---\n" + offline_tiny)
    print("FAIL: " + "; ".join(fails) if fails else "PASS")
    return 1 if fails else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", help="save screenshots to this directory")
    ap.add_argument("--chrome-channel", default="chrome")
    sys.exit(asyncio.run(main(ap.parse_args())))
