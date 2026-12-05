"""Local dev server for the web app (stdlib only).

  python3 web/serve.py [--port 8000]      ->  http://127.0.0.1:8000/

Serves web/ at /, and /models/NAME.tstt from the repository's models/ directory, so the page's model URLs
(models/ctc_small.q8.tstt, relative to the page) resolve without copying the models into web/. Chunked models
(web/tools/split_model.py) are served on the fly: /models/NAME.tstt.json (manifest) and /models/NAME.tstt.partN are
generated from models/NAME.tstt unless those files exist in models/. Listens on 127.0.0.1 only.
--coi sends the cross-origin isolation headers (COOP/COEP) itself; without it the page gets them from its service
worker (web/sw.js), as on GitHub Pages, which cannot set headers. --throttle-mbit N limits model downloads to N Mbit/s. demo/server.py --web accepts this origin (http://127.0.0.1:8000 and http://localhost:8000) for the Local app
tab; on another port pass --allow-origin http://127.0.0.1:PORT to it.
"""
import argparse
import functools
import http.server
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools"))
import split_model  # noqa: E402

WEB = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(os.path.dirname(WEB), "models")


COI = False
THROTTLE = 0  # bytes per second for /models/*, 0 = unlimited
_manifests = {}


def _manifest(path):
    key = (path, os.path.getmtime(path))
    if key not in _manifests:
        _manifests[key] = split_model.manifest(path)
    return _manifests[key]


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, ".wasm": "application/wasm",
                      ".js": "text/javascript", ".mjs": "text/javascript", ".m4a": "audio/mp4",
                      ".tstt": "application/octet-stream", ".json": "application/json"}

    def do_GET(self):
        p = self.path.split("?", 1)[0].split("#", 1)[0]
        m = re.fullmatch(r"/models/([^/]+\.tstt)(\.json|\.part(\d+))", p)
        if m and not os.path.exists(os.path.join(MODELS, os.path.basename(p))):
            src = os.path.join(MODELS, m.group(1))
            if not os.path.exists(src):
                return self.send_error(404)
            if m.group(2) == ".json":
                body, ctype = json.dumps(_manifest(src)).encode(), "application/json"
            else:
                body, ctype = split_model.read_chunk(src, int(m.group(3))), "application/octet-stream"
                if not body:
                    return self.send_error(404)
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            return self._send(body)
        return super().do_GET()

    def copyfile(self, source, outputfile):
        if THROTTLE and self.path.startswith("/models/"):
            while True:
                b = source.read(65536)
                if not b:
                    break
                self._send(b)
        else:
            super().copyfile(source, outputfile)

    def _send(self, body):
        if not THROTTLE:
            self.wfile.write(body)
            return
        t0 = time.monotonic()
        for i in range(0, len(body), 16384):
            self.wfile.write(body[i:i + 16384])
            ahead = (i + 16384) / THROTTLE - (time.monotonic() - t0)
            if ahead > 0:
                time.sleep(ahead)

    def translate_path(self, path):
        p = path.split("?", 1)[0].split("#", 1)[0]
        if p.startswith("/models/"):
            name = os.path.basename(p)
            if name.endswith(".tstt"):
                return os.path.join(MODELS, name)
        return super().translate_path(path)

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        if COI:
            self.send_header("Cross-Origin-Opener-Policy", "same-origin")
            self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        super().end_headers()

    def log_message(self, fmt, *args):
        if os.environ.get("TSTT_SERVE_LOG"):
            super().log_message(fmt, *args)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="tstt web app dev server")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--coi", action="store_true", help="send COOP/COEP headers (cross-origin isolation)")
    ap.add_argument("--throttle-mbit", type=float, default=0, help="limit model downloads to N Mbit/s")
    a = ap.parse_args()
    COI, THROTTLE = a.coi, int(a.throttle_mbit * 1e6 / 8)
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", a.port), functools.partial(Handler, directory=WEB))
    print(f"tstt web app: http://127.0.0.1:{a.port}/  (Ctrl-C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
