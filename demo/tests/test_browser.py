"""Browser end-to-end test with a fake microphone (no human needed).

Starts demo/server.py, launches headless Chrome with a throwaway profile and a WAV file as the "microphone"
(--use-fake-device-for-media-stream --use-file-for-fake-audio-capture), drives the real page over the DevTools
protocol: clicks Record (as a user gesture), lets the recording play, clicks Stop, then reads the transcript and the
page's own lag measurements. This exercises getUserMedia -> AudioWorklet resampling -> WebSocket -> server -> DOM.
Then it uploads the same audio as a 44.1 kHz stereo WAV through "Transcribe a file…", and checks the error message
shown when microphone permission is denied.

  .venv/bin/python demo/tests/test_browser.py [--utts 4] [--chrome /path/to/chrome]

Everything stays on 127.0.0.1. What it cannot test: a real microphone, the browser's permission prompt UI, and other
browsers (Safari/Firefox).
"""
import argparse
import asyncio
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
from websockets.asyncio.client import connect

HERE = os.path.dirname(os.path.abspath(__file__))
DEMO = os.path.dirname(HERE)
ENGINE = os.path.dirname(DEMO)
sys.path.insert(0, DEMO)
sys.path.insert(0, HERE)
import tstt  # noqa: E402
from test_stream import build_audio, free_port, norm, pct  # noqa: E402

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


class CDP:
    def __init__(self, ws):
        self.ws, self.n = ws, 0

    async def call(self, method, **params):
        self.n += 1
        my = self.n
        await self.ws.send(json.dumps({"id": my, "method": method, "params": params}))
        while True:
            m = json.loads(await self.ws.recv())
            if m.get("id") == my:
                if "error" in m:
                    raise RuntimeError(f"{method}: {m['error']}")
                return m.get("result", {})

    async def js(self, expr, gesture=False):
        r = await self.call("Runtime.evaluate", expression=expr, returnByValue=True, awaitPromise=True,
                            userGesture=gesture)
        if "exceptionDetails" in r:
            raise RuntimeError(f"JS error in {expr!r}: {r['exceptionDetails']}")
        return r["result"].get("value")

    async def wait(self, expr, timeout=20):
        t = time.time()
        while time.time() - t < timeout:
            if await self.js(expr):
                return True
            await asyncio.sleep(0.1)
        raise TimeoutError(expr)


async def drive(cdp_port, url, rec_sec, screenshot=None, upload=None):
    pages = json.load(urllib.request.urlopen(f"http://127.0.0.1:{cdp_port}/json/list"))
    page = next(p for p in pages if p["type"] == "page")
    async with connect(page["webSocketDebuggerUrl"], max_size=None) as ws:
        c = CDP(ws)
        await c.call("Page.navigate", url=url)
        await c.wait("window.tsttDemo && tsttDemo.connected && !document.getElementById('rec').disabled")
        await c.js("document.getElementById('rec').click()", gesture=True)
        await c.wait("tsttDemo.recording", timeout=10)
        rec_rate = await c.js("tsttDemo.events.find(e => e.type === 'rec_start').sampleRate")
        if screenshot:  # mid-recording: grey partial visible
            await c.call("Emulation.setDeviceMetricsOverride", width=900, height=860, deviceScaleFactor=1, mobile=False)
            await asyncio.sleep(rec_sec * 0.55)
            await c.wait("document.getElementById('partial').textContent.length > 20", timeout=rec_sec)
            await shot(c, screenshot.replace(".png", "-recording.png"))
            await asyncio.sleep(rec_sec * 0.45)
        else:
            await asyncio.sleep(rec_sec)
        await c.js("document.getElementById('rec').click()", gesture=True)
        await c.wait("!tsttDemo.recording && !tsttDemo.busy", timeout=20)
        res = await c.js("""({final: document.getElementById('final').textContent,
            msg: document.getElementById('msg').textContent,
            sent: tsttDemo.sent, stop: tsttDemo.lastStop,
            stats: [...document.querySelectorAll('.stats b')].map(b => b.textContent),
            events: tsttDemo.events.filter(e => ['partial','final','lag'].includes(e.type))})""")
        res["mic_rate"] = rec_rate
        if screenshot:
            await shot(c, screenshot)
        if upload:  # "Transcribe a file…": browser decodes + resamples with OfflineAudioContext, server segments
            await c.js("document.getElementById('clear').click()")
            await c.call("DOM.enable")
            doc = await c.call("DOM.getDocument")
            node = await c.call("DOM.querySelector", nodeId=doc["root"]["nodeId"], selector="#file")
            await c.call("DOM.setFileInputFiles", files=[upload], nodeId=node["nodeId"])
            await c.wait("tsttDemo.events.some(e => e.type === 'file_done')", timeout=60)
            res["upload_text"] = await c.js("document.getElementById('final').textContent")
            res["upload_msg"] = await c.js("document.getElementById('msg').textContent")

        return res


async def shot(c, path):
    import base64
    r = await c.call("Page.captureScreenshot", format="png")
    with open(path, "wb") as f:
        f.write(base64.b64decode(r["data"]))


async def denied(cdp_port, url):
    """Microphone permission denied -> the page must show a clear message and not be recording."""
    pages = json.load(urllib.request.urlopen(f"http://127.0.0.1:{cdp_port}/json/list"))
    page = next(p for p in pages if p["type"] == "page")
    async with connect(page["webSocketDebuggerUrl"], max_size=None) as ws:
        c = CDP(ws)
        await c.call("Browser.setPermission", permission={"name": "microphone"}, setting="denied",
                     origin=url.rstrip("/"))
        await c.call("Page.navigate", url=url)
        await c.wait("window.tsttDemo && tsttDemo.connected && !document.getElementById('rec').disabled")
        await c.js("document.getElementById('rec').click()", gesture=True)
        await c.wait("document.getElementById('msg').classList.contains('err')", timeout=10)
        return await c.js("document.getElementById('msg').textContent"), await c.js("tsttDemo.recording")


def launch_chrome(binary, tmp, name, cdp_port, extra):
    p = subprocess.Popen([
        binary, "--headless=new", f"--remote-debugging-port={cdp_port}", "--remote-debugging-address=127.0.0.1",
        f"--user-data-dir={os.path.join(tmp, name)}", "--no-first-run", "--no-default-browser-check",
        "--disable-background-networking", "--disable-component-update", "--disable-sync", "--disable-default-apps",
        "--metrics-recording-only", "--autoplay-policy=no-user-gesture-required"] + extra + ["about:blank"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(100):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{cdp_port}/json/version", timeout=1)
            break
        except OSError:
            time.sleep(0.1)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--utts", type=int, default=4)
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--model", default="ctc_small.q8.tstt")
    ap.add_argument("--chrome", default=CHROME)
    ap.add_argument("--keep", action="store_true", help="keep the temp dir (profile, wav)")
    ap.add_argument("--screenshot", help="save page screenshots (PATH and PATH-recording.png)")
    a = ap.parse_args()
    if not os.path.exists(a.chrome):
        sys.exit(f"Chrome not found at {a.chrome} (use --chrome)")

    tmp = tempfile.mkdtemp(prefix="tstt-browser-test-")
    audio, utts = build_audio(a.utts, 1.5, a.seed, False)
    audio = np.concatenate([np.zeros(16000, np.float32), audio])  # 1 s for the page to start recording
    wav = os.path.join(tmp, "speech.wav")
    sf.write(wav, audio, 16000, subtype="PCM_16")
    # the same audio as a 44.1 kHz stereo file for the upload path (exercises decode + resample + downmix)
    upload = os.path.join(tmp, "upload-44k-stereo.wav")
    t44 = np.arange(int(len(audio) * 44100 / 16000)) * 16000 / 44100
    a44 = np.interp(t44, np.arange(len(audio)), audio).astype(np.float32)
    sf.write(upload, np.stack([a44, a44], 1), 44100, subtype="PCM_16")
    m = tstt.Model(os.path.join(ENGINE, "models", a.model))
    offline = " ".join(m.transcribe(u["audio"]) for u in utts)
    truth = " ".join(u["ref"] for u in utts)
    m.close()

    port, cdp_port = free_port(), free_port()
    srv = subprocess.Popen([sys.executable, os.path.join(DEMO, "server.py"), "--port", str(port)],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    chrome = None
    try:
        for line in srv.stdout:
            if "tstt demo:" in line:
                break
        url = f"http://127.0.0.1:{port}/"
        chrome = launch_chrome(a.chrome, tmp, "profile1", cdp_port, [
            "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
            # the macOS audio-service sandbox cannot read the WAV (the fake mic is then silent); this throwaway
            # test browser runs the audio service unsandboxed
            f"--use-file-for-fake-audio-capture={wav}%noloop", "--disable-features=AudioServiceSandbox"])
        res = asyncio.run(drive(cdp_port, url, len(audio) / 16000 + 1.0, a.screenshot, upload))
        chrome.terminate()
        chrome.wait()
        cdp_port = free_port()
        chrome = launch_chrome(a.chrome, tmp, "profile2", cdp_port, ["--use-fake-device-for-media-stream"])
        res["denied_msg"], res["denied_recording"] = asyncio.run(denied(cdp_port, url))
    finally:
        if chrome:
            chrome.terminate()
            chrome.wait()
        srv.terminate()
        srv.wait()
        if not a.keep:
            shutil.rmtree(tmp, ignore_errors=True)

    ev = res["events"]
    partials = [e for e in ev if e["type"] == "partial"]
    finals = [e for e in ev if e["type"] == "final" and (e.get("text") or "").strip()]
    lags = [e["ms"] for e in ev if e["type"] == "lag"]
    out = {
        "mic_sample_rate": res["mic_rate"], "audio_sent_sec": round(res["sent"] / 16000, 2),
        "audio_file_sec": round(len(audio) / 16000, 2),
        "partials": len(partials), "finals": len(finals),
        "page_lag_ms_p50": pct(lags, 50), "page_lag_ms_p95": pct(lags, 95),
        "partial_decode_ms_p50": pct([e["decode_ms"] for e in partials], 50),
        "wer_browser_vs_offline": round(jiwer.wer(norm(offline), norm(res["final"])), 4),
        "wer_browser_vs_truth": round(jiwer.wer(norm(truth), norm(res["final"])), 4),
        "wer_offline_vs_truth": round(jiwer.wer(norm(truth), norm(offline)), 4),
        "upload_msg": res.get("upload_msg"),
        "wer_upload_vs_offline": round(jiwer.wer(norm(offline), norm(res.get("upload_text", ""))), 4),
        "server_stop": res["stop"], "stats_panel": res["stats"], "final_msg": res["msg"],
        "denied_msg": res["denied_msg"],
    }
    print(json.dumps(out, indent=1))
    print("--- browser transcript ---\n" + res["final"] + "\n--- offline ---\n" + offline)
    fails = []
    if not partials:
        fails.append("no partials")
    if len(finals) < len(utts):
        fails.append(f"{len(finals)} finals < {len(utts)} utterances")
    if out["wer_browser_vs_offline"] > 0.15:
        fails.append(f"browser WER vs offline {out['wer_browser_vs_offline']} > 0.15")
    if out["wer_upload_vs_offline"] > 0.15:
        fails.append(f"upload WER vs offline {out['wer_upload_vs_offline']} > 0.15")
    if "blocked" not in res["denied_msg"] or res["denied_recording"]:
        fails.append("no clear message for denied microphone permission")
    print("FAIL: " + "; ".join(fails) if fails else "PASS")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
