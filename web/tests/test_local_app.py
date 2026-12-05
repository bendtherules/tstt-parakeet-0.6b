"""The web app's "Local app" tab against the native local app (`tstt serve`), compared with demo/server.py, in
headless Chrome (Playwright). No human needed.

  .venv/bin/python web/tests/test_local_app.py [--tstt build/tstt] [--web-port 8000] [--shots DIR]

The page is served by web/serve.py on http://127.0.0.1:8000 (one of the web app origins both servers accept by
default, like the public page), from this checkout. For each model (Tiny, Accurate):
  1. the same LibriSpeech recording is fed through the page's Local app engine (test hook tsttWeb.transcribeSamples:
     same LocalEngine and WebSocket as the microphone path, 50 ms chunks) once with `tstt serve` and once with
     demo/server.py --web: the finals (segment boundaries, reason and text) must be identical;
  2. the fake microphone (Chrome plays a WAV as the mic): tap the cube, talk, tap again; the transcript must be close
     to the model's offline transcript (WER <= 0.15; not exact, Chrome resamples the WAV to 48 kHz and back).
Plus: the page from an origin that is not allowed is refused (the page shows the setup card, which must show the
curl one-liner), and a second tab is refused while the first one is connected.
--tstt / --models-dir select the binary and models (e.g. the installed ~/.tstt/bin/tstt and ~/.tstt/models).
"""
import argparse
import asyncio
import base64
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request

import jiwer
import numpy as np
import soundfile as sf
from playwright.async_api import async_playwright

HERE = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.dirname(HERE)
ENGINE = os.path.dirname(WEB)
sys.path.insert(0, os.path.join(ENGINE, "demo"))
sys.path.insert(0, os.path.join(ENGINE, "demo", "tests"))
import tstt  # noqa: E402
from test_stream import build_audio, free_port, norm  # noqa: E402

fails = []
ONE_LINER = "curl -fsSL https://spelabs-ai.github.io/tstt/install.sh | sh"


def check(ok, msg):
    print(("ok   " if ok else "FAIL ") + msg, flush=True)
    if not ok:
        fails.append(msg)


def start(cmd, ready, env=None):
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    for line in p.stdout:
        if ready in line:
            import threading
            threading.Thread(target=lambda: [None for _ in p.stdout], daemon=True).start()
            return p
    raise RuntimeError(f"{cmd} did not start")


def stop(p):
    p.terminate()
    try:
        p.wait(10)
    except subprocess.TimeoutExpired:
        p.kill()


async def page_for(browser, url):
    ctx = await browser.new_context(viewport={"width": 1280, "height": 800}, bypass_csp=True)
    page = await ctx.new_page()
    page.on("pageerror", lambda e: fails.append(f"page error: {e}"))
    await page.goto(url)
    return ctx, page


async def listen(page, sec):
    await page.click("#cube")
    await page.wait_for_function("tsttWeb.state === 'listening' || document.getElementById('hint').classList.contains('err')",
                                 timeout=60000)
    if await page.evaluate("tsttWeb.state") != "listening":
        return {"error": await page.inner_text("#hint")}
    await asyncio.sleep(sec)
    await page.click("#cube")
    await page.wait_for_function("tsttWeb.state === 'stopped' || tsttWeb.state === 'setup'", timeout=30000)
    return await page.evaluate("""({finals: tsttWeb.finals, status: document.getElementById('status').textContent,
        partials: tsttWeb.events.filter(e => e.type === 'partial').length})""")


async def main(a):
    tmp = tempfile.mkdtemp(prefix="tstt-local-test-")
    audio, utts = build_audio(4, 1.5, 2, False)
    audio = np.clip(audio, -1, 1).astype(np.float32)
    mic_audio = np.concatenate([np.zeros(16000, np.float32), audio])
    wav = os.path.join(tmp, "speech.wav")
    sf.write(wav, mic_audio, 16000, subtype="PCM_16")
    b64 = base64.b64encode(audio.tobytes()).decode()
    src = a.models_dir or os.path.join(ENGINE, "models")
    pick = lambda *names: next((os.path.join(src, n) for n in names if os.path.exists(os.path.join(src, n))), None)  # noqa: E731
    model_files = {"Tiny": pick("tiny.q8.tstt", "ctc_small.q8.tstt"), "Accurate": pick("accurate.q8.tstt", "pk110t.q8.tstt")}

    web_port, alt_port, app_port = a.web_port, free_port(), free_port()
    page_url = f"http://127.0.0.1:{web_port}/?nosw&mode=local&port={app_port}"
    web = start([sys.executable, os.path.join(WEB, "serve.py"), "--port", str(web_port)], "tstt web app")
    alt = start([sys.executable, os.path.join(WEB, "serve.py"), "--port", str(alt_port)], "tstt web app")
    procs = [web, alt]
    results = {"binary": a.tstt, "page": f"http://127.0.0.1:{web_port}/ (web/ of this checkout)"}
    feed = """async (b64) => { const b = Uint8Array.from(atob(b64), c => c.charCodeAt(0));
        return await tsttWeb.transcribeSamples(new Float32Array(b.buffer)); }"""
    try:
        async with async_playwright() as p:
            browser = await p.chromium.launch(channel=a.chrome_channel, headless=True, args=[
                "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
                f"--use-file-for-fake-audio-capture={wav}%noloop", "--disable-features=AudioServiceSandbox",
                "--autoplay-policy=no-user-gesture-required"])

            # ------------------------------------------------ not running / origin not allowed
            ctx, page = await page_for(browser, page_url)
            await asyncio.sleep(2)
            st = await page.evaluate("tsttWeb.state")
            card = await page.inner_text("#setup")
            check(st == "setup" and ONE_LINER in card and "~/.tstt/bin/tstt serve" in card and "make && build/tstt serve" in card,
                  f"local app not running: setup card with the curl one-liner (state {st})")
            if a.shots:
                os.makedirs(a.shots, exist_ok=True)
                await page.screenshot(path=os.path.join(a.shots, "local-setup-card.png"))
                await page.set_viewport_size({"width": 390, "height": 844})
                await asyncio.sleep(0.5)
                await page.screenshot(path=os.path.join(a.shots, "local-setup-card-phone.png"))
            await ctx.close()
            ctx, page = await page_for(browser, f"http://127.0.0.1:{web_port}/?nosw&mode=local&port=9")
            await asyncio.sleep(1.5)
            check(f"--port 9" in await page.inner_text("#setup"), "?port=9: the commands on the card get --port 9")
            await ctx.close()

            for label, mf in model_files.items():
                if not mf:
                    print(f"skip {label}: no model in {src}")
                    continue
                mdir = os.path.join(tmp, label)
                os.makedirs(mdir, exist_ok=True)
                name = "tiny.q8.tstt" if label == "Tiny" else "accurate.q8.tstt"
                os.symlink(os.path.abspath(mf), os.path.join(mdir, name))
                m = tstt.Model(mf)
                offline = " ".join(m.transcribe(u["audio"]) for u in utts)
                m.close()
                runs = {}
                for server in ("native", "python"):
                    if server == "native":
                        cmd = [a.tstt, "serve", "--port", str(app_port), "--models-dir", mdir]
                        app = start(cmd, "listening on")
                    else:
                        app = start([sys.executable, os.path.join(ENGINE, "demo", "server.py"), "--port", str(app_port),
                                     "--web", "--models-dir", mdir], "tstt demo:")
                    try:
                        if server == "native" and label == "Tiny":
                            # origin not allowed: the alt page server's origin is not on the list
                            ctx, page = await page_for(browser, f"http://127.0.0.1:{alt_port}/?nosw&mode=local&port={app_port}")
                            await asyncio.sleep(3)
                            st = await page.evaluate("tsttWeb.state")
                            check(st == "setup", f"page from http://127.0.0.1:{alt_port} (not allowed): refused, setup card (state {st})")
                            await ctx.close()
                            req = urllib.request.Request(f"http://127.0.0.1:{app_port}/ws", headers={
                                "Origin": f"http://127.0.0.1:{alt_port}", "Upgrade": "websocket", "Connection": "Upgrade",
                                "Sec-WebSocket-Key": "dGhlIHNhbXBsZSBub25jZQ==", "Sec-WebSocket-Version": "13"})
                            try:
                                urllib.request.urlopen(req, timeout=5)
                                code = 200
                            except urllib.error.HTTPError as e:
                                code = e.code
                            check(code == 403, f"handshake from that origin -> HTTP {code} (want 403)")
                        ctx, page = await page_for(browser, page_url)
                        await page.wait_for_function("tsttWeb.mode === 'local' && tsttWeb.state === 'demo'", timeout=20000)
                        status_idle = await page.inner_text("#status")
                        if server == "native" and label == "Tiny":
                            ctx2, page2 = await page_for(browser, page_url)  # a second tab while the first is connected
                            await asyncio.sleep(2.5)
                            card2 = await page2.inner_text("#setup")
                            st2 = await page2.evaluate("tsttWeb.state")
                            check(st2 == "setup" and "already in use" in card2,
                                  f"second tab: refused, the card says why ({card2.splitlines()[-2] if card2 else ''!r})")
                            if a.shots:
                                await page2.screenshot(path=os.path.join(a.shots, "local-second-tab.png"))
                            await ctx2.close()
                        t0 = time.time()
                        r = await page.evaluate(feed, b64)
                        exact_s = time.time() - t0
                        await page.reload()
                        await page.wait_for_function("tsttWeb.mode === 'local' && tsttWeb.state === 'demo'", timeout=20000)
                        mic = await listen(page, len(mic_audio) / 16000 + 1.5)
                        if a.shots and server == "native":
                            await page.screenshot(path=os.path.join(a.shots, f"local-{label.lower()}-native.png"))
                        await ctx.close()
                    finally:
                        stop(app)
                    text = " ".join(mic.get("finals", []))
                    w = jiwer.wer(norm(offline), norm(text)) if text else 1.0
                    runs[server] = {"finals": r["finals"], "mic_text": text, "mic_wer_vs_offline": round(w, 4),
                                    "mic_partials": mic.get("partials"), "status_idle": status_idle,
                                    "final_speed_x": round(r["final_speed"], 1), "exact_feed_s": round(exact_s, 2)}
                    check("error" not in mic and w <= 0.15,
                          f"{label}, {server}: fake mic transcript vs offline WER {w:.3f} ({mic.get('partials')} partials)")
                nat, py = runs["native"], runs["python"]
                same = nat["finals"] == py["finals"]
                check(same and len(nat["finals"]) >= len(utts),
                      f"{label}: tstt serve finals identical to demo/server.py ({len(nat['finals'])} segments, text + "
                      f"boundaries + reasons)")
                if not same:
                    for x, y in zip(nat["finals"], py["finals"]):
                        if x != y:
                            print("   native:", x, "\n   python:", y)
                check(label.split()[0] in nat["status_idle"] or "model" in nat["status_idle"],
                      f"{label}: status line names the model ({nat['status_idle']!r})")
                results[label] = {"model_file": mf, "native": {k: v for k, v in nat.items() if k != "finals"},
                                  "python": {k: v for k, v in py.items() if k != "finals"},
                                  "finals_identical": same, "segments": len(nat["finals"]),
                                  "text": " ".join(f["text"] for f in nat["finals"])}
            await browser.close()
    finally:
        for pr in procs:
            stop(pr)
        shutil.rmtree(tmp, ignore_errors=True)
    print(json.dumps(results, indent=1))
    if a.json_out:
        json.dump(results, open(a.json_out, "w"), indent=1)
    print("FAIL: " + "; ".join(fails) if fails else "PASS")
    return 1 if fails else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tstt", default=os.path.join(ENGINE, "build", "tstt"))
    ap.add_argument("--models-dir", help="where the Tiny / Accurate models are (default: models/)")
    ap.add_argument("--web-port", type=int, default=8000)
    ap.add_argument("--shots")
    ap.add_argument("--json-out")
    ap.add_argument("--chrome-channel", default="chrome")
    sys.exit(asyncio.run(main(ap.parse_args())))
