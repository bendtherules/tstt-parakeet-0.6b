"""Robustness test of a running `tstt serve` (run by tests/run_tests.sh against the ASan + UBSan build).

  python3 tests/test_serve_live.py BINARY MODEL [--iters N]

Python standard library only (its own minimal WebSocket client). Starts the server on a free port, then:
  * HTTP: page, health, 404/405, bad Host, garbage, TLS hello, oversized head, slow (partial) clients;
  * handshake: origin allowlist (allowed / refused / none / --allow-origin), bad version, bad key, missing upgrade;
  * WebSocket: protocol violations must close with the right code (1002 / 1007 / 1009), bad JSON and unknown
    messages get an error and the session continues, ping/pong, fragmented messages, a second client is refused
    (1013), random and mutated frame streams, disconnects in the middle of a frame or a decode;
  * the protocol: start -> audio -> stop gives ready / stopped; file -> file_done;
then checks that the server is still alive, serves a normal session, and exits cleanly on SIGTERM with no sanitizer
report. Exit status 0 = pass.
"""
import base64
import json
import os
import random
import socket
import struct
import subprocess
import sys
import time

fails = []


def check(ok, msg):
    print(("ok   " if ok else "FAIL ") + msg, flush=True)
    if not ok:
        fails.append(msg)


class WS:
    def __init__(self, port, origin=None, timeout=10):
        self.s = socket.create_connection(("127.0.0.1", port), timeout=timeout)
        key = base64.b64encode(os.urandom(16)).decode()
        req = (f"GET /ws HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
               f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n")
        if origin:
            req += f"Origin: {origin}\r\n"
        self.s.sendall((req + "\r\n").encode())
        head = b""
        while b"\r\n\r\n" not in head:
            c = self.s.recv(1)
            if not c:
                break
            head += c
        self.status = int(head.split(b" ")[1]) if head else 0
        self.buf = b""

    def send(self, op, payload=b"", fin=True, mask=True, rsv=0):
        if isinstance(payload, str):
            payload = payload.encode()
        n = len(payload)
        h = bytes([(0x80 if fin else 0) | rsv << 4 | op])
        m = 0x80 if mask else 0
        if n < 126:
            h += bytes([m | n])
        elif n < 65536:
            h += bytes([m | 126]) + struct.pack(">H", n)
        else:
            h += bytes([m | 127]) + struct.pack(">Q", n)
        if mask:
            k = os.urandom(4)
            h += k
            payload = bytes(b ^ k[i & 3] for i, b in enumerate(payload)) if n < 1 << 16 else \
                (int.from_bytes(payload, "little") ^ int.from_bytes((k * (n // 4 + 1))[:n], "little")).to_bytes(n, "little")
        self.s.sendall(h + payload)

    def json(self, **msg):
        self.send(1, json.dumps(msg))

    def _need(self, n):
        while len(self.buf) < n:
            c = self.s.recv(65536)
            if not c:
                raise EOFError
            self.buf += c

    def recv(self):
        """-> (opcode, payload) of the next server frame; (None, None) on EOF / timeout."""
        try:
            self._need(2)
            op, n = self.buf[0] & 15, self.buf[1] & 127
            k = 2
            if n == 126:
                self._need(4); n = struct.unpack(">H", self.buf[2:4])[0]; k = 4
            elif n == 127:
                self._need(10); n = struct.unpack(">Q", self.buf[2:10])[0]; k = 10
            self._need(k + n)
            p, self.buf = self.buf[k:k + n], self.buf[k + n:]
            return op, p
        except (EOFError, OSError):
            return None, None

    def recv_json(self, until=None, limit=500):
        out = []
        for _ in range(limit):
            op, p = self.recv()
            if op is None:
                break
            if op == 8:
                out.append({"type": "_close", "code": struct.unpack(">H", p[:2])[0] if len(p) >= 2 else None})
                break
            if op == 1:
                out.append(json.loads(p))
                if until and out[-1]["type"] in until:
                    break
        return out

    def close_code(self):
        """Read until the server's close frame; its status code (None if the connection just dropped)."""
        for _ in range(100):
            op, p = self.recv()
            if op is None:
                return None
            if op == 8:
                return struct.unpack(">H", p[:2])[0] if len(p) >= 2 else 1005
        return None

    def close(self):
        try:
            self.s.close()
        except OSError:
            pass


def http(port, raw, timeout=5):
    s = socket.create_connection(("127.0.0.1", port), timeout=timeout)
    try:
        s.sendall(raw)
        data = b""
        while True:
            c = s.recv(65536)
            if not c:
                break
            data += c
    except OSError:
        pass
    finally:
        s.close()
    return int(data.split(b" ")[1]) if data.startswith(b"HTTP/1.1 ") else 0, data


def get(port, path, extra=""):
    return http(port, f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n{extra}\r\n".encode())


def audio_bytes(sec, seed=0):
    """speech-like bursts (an amplitude-modulated tone) between quiet gaps, float32 LE"""
    rnd = random.Random(seed)
    out = []
    for i in range(int(sec * 16000)):
        t = i / 16000
        on = (t % 2.0) < 1.2
        v = (0.25 * __import__("math").sin(2 * 3.14159 * 180 * t) * (0.6 + 0.4 * __import__("math").sin(2 * 3.14159 * 4 * t))
             if on else 0) + rnd.uniform(-3e-4, 3e-4)
        out.append(v)
    return struct.pack(f"<{len(out)}f", *out)


def session(port, audio, chunk=3200):
    ws = WS(port)
    hello = ws.recv_json(until={"hello"})[-1]
    ws.json(type="start", model=hello["web_default"])
    for i in range(0, len(audio), chunk):
        ws.send(2, audio[i:i + chunk])
    ws.json(type="stop")
    msgs = ws.recv_json(until={"stopped", "error"}, limit=5000)
    ws.close()
    return hello, msgs


def fuzz_one(ws, kind, rng, audio, hello):
    if kind == 0:
        ws.s.sendall(bytes(rng.getrandbits(8) for _ in range(rng.randint(1, 2000))))
    elif kind == 1:
        for _ in range(rng.randint(1, 8)):
            op = rng.choice([0, 1, 2, 8, 9, 10, 3, 15])
            pl = bytes(rng.getrandbits(8) for _ in range(rng.choice([0, 1, 5, 125, 126, 300, 70000])))
            ws.send(op, pl, fin=rng.random() < 0.8, mask=rng.random() < 0.95, rsv=rng.choice([0, 0, 0, 1]))
    elif kind == 2:
        ws.json(type="start", model=hello["web_default"])
        ws.send(2, audio[:rng.randrange(0, len(audio), 4)])
        ws.s.sendall(b"\x82\xfe\x10\x00abcd" + b"\x00" * rng.randint(0, 4000))  # a frame cut short
    else:
        ws.json(type="file", model=hello["web_default"])
        ws.send(2, audio * 3)  # disconnect while the file decodes


def main():
    binary, model = sys.argv[1], sys.argv[2]
    iters = int(sys.argv[sys.argv.index("--iters") + 1]) if "--iters" in sys.argv else 300
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    env = dict(os.environ, ASAN_OPTIONS="exitcode=86:detect_leaks=0", UBSAN_OPTIONS="halt_on_error=1:exitcode=87:print_stacktrace=1")
    log = open(os.path.join(os.path.dirname(os.path.abspath(model)), "serve-live.log"), "w+")
    srv = subprocess.Popen([binary, "serve", "--port", str(port), "--model", model, "--allow-origin", "http://127.0.0.1:9999/",
                          "--threads", "2"], stdout=log, stderr=subprocess.STDOUT, env=env)
    for _ in range(300):
        try:
            socket.create_connection(("127.0.0.1", port), timeout=1).close()
            break
        except OSError:
            time.sleep(0.05)
    rng = random.Random(1)
    audio = audio_bytes(4.0)

    # ---------------------------------------------------------------- HTTP
    st, body = get(port, "/")
    check(st == 200 and b"Local app" in body, "GET / -> 200 page")
    st, body = get(port, "/health")
    check(st == 200 and json.loads(body.split(b"\r\n\r\n", 1)[1])["ok"] is True, "GET /health -> 200 JSON")
    check(get(port, "/nope")[0] == 404, "GET /nope -> 404")
    check(http(port, f"POST / HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Length: 0\r\n\r\n".encode())[0] == 405, "POST -> 405")
    check(http(port, b"GET / HTTP/1.1\r\nHost: evil.example\r\n\r\n")[0] == 421, "Host evil.example -> 421 (DNS rebinding)")
    check(http(port, b"GET / HTTP/1.1\r\n\r\n")[0] == 421, "HTTP/1.1 without Host -> 421")
    check(http(port, b"\x16\x03\x01\x00\xa5\x01\x00\x00\xa1\x03\x03" + os.urandom(64))[0] == 400, "TLS ClientHello -> 400")
    check(http(port, b"GET / HTTP/1.1\r\nHost: 127.0.0.1\r\nX: " + b"a" * 9000 + b"\r\n\r\n")[0] == 431, "9 KB header -> 431")
    for i in range(30):
        st, _ = http(port, bytes(rng.getrandbits(8) for _ in range(rng.randint(1, 300))) + b"\r\n\r\n", timeout=3)
        if st not in (0, 400, 431):
            check(False, f"garbage request {i} -> {st}")
            break
    else:
        check(True, "30 garbage requests -> 400 / closed")
    slow = []
    for _ in range(6):  # half-sent requests: must not block anyone else
        c = socket.create_connection(("127.0.0.1", port))
        c.sendall(b"GET / HTTP/1.1\r\nHost: 127")
        slow.append(c)
    check(get(port, "/health")[0] == 200, "6 slow clients holding half a request: others are still served")

    # ---------------------------------------------------------------- handshake / origins
    for origin, want in [("https://tstt.spelabs.ai", 101), ("https://spelabs-ai.github.io", 101),
                         ("http://127.0.0.1:8000", 101), ("http://localhost:8000", 101),
                         (f"http://127.0.0.1:{port}", 101), ("http://127.0.0.1:9999", 101), (None, 101),
                         ("https://evil.example", 403), ("null", 403), ("https://tstt.spelabs.ai.evil.example", 403),
                         ("https://spelabs-ai.github.io.evil.example", 403), ("http://127.0.0.1:8001", 403),
                         ("https://TSTT.SPELABS.AI", 403), ("https://SPELABS-AI.github.io", 403)]:
        ws = WS(port, origin)
        check(ws.status == want, f"origin {origin}: {ws.status} (want {want})")
        ws.close()
        time.sleep(0.02)
    base = f"GET /ws HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
    check(http(port, (base + "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 8\r\n\r\n").encode())[0] == 426,
          "version 8 -> 426")
    check(http(port, (base + "Sec-WebSocket-Key: short\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())[0] == 400, "bad key -> 400")
    check(get(port, "/ws")[0] == 400, "GET /ws without upgrade -> 400")

    # ---------------------------------------------------------------- protocol
    hello, msgs = session(port, audio)
    types = [m["type"] for m in msgs]
    check(hello["type"] == "hello" and hello["models"] and hello["web_default"] in hello["models"] and "config" in hello,
          f"hello {hello}")
    check(types and types[0] == "ready" and types[-1] == "stopped", f"session: ready ... stopped ({len(msgs)} messages)")
    ws = WS(port)
    ws.recv_json(until={"hello"})
    ws.json(type="file", name="../../x.wav", model=hello["web_default"])
    ws.send(2, audio)
    done = ws.recv_json(until={"file_done", "error"})
    check(done and done[-1]["type"] == "file_done" and done[-1]["name"] == "x.wav" and done[-1]["audio_sec"] == 4.0,
          f"file -> file_done {done[-1] if done else None}")
    ws.json(type="stop")
    check(ws.recv_json(until={"stopped"})[-1] == {"type": "stopped", "segments": ws and done[-1] and
                                                    sum(1 for m in done if m['type'] == 'final'), "audio_sec": 0},
          "stop while idle -> stopped, audio_sec 0")
    for raw, want in [("{bad", "bad JSON"), ("[1,2]", "bad JSON"), ('"x"', "bad JSON"), ('{"type":"dance"}', "unknown message type"),
                      ('{"type":"start","model":"nope.tstt"}', "unknown model"), ('{"type":"start","model":5}', "unknown model"),
                      ('{"type":"file","model":"../../etc/passwd"}', "unknown model"), ("{}", "unknown message type")]:
        ws.send(1, raw)
        m = ws.recv_json(until={"error"})
        check(m and m[-1]["type"] == "error" and want in m[-1]["message"], f"{raw!r} -> error {m[-1]['message'] if m else None!r}")
    ws.send(2, b"abc")
    m = ws.recv_json(until={"error"})
    check(m and "multiple of 4" in m[-1]["message"], "3-byte binary frame -> error")
    ws.send(9, b"hi")
    op, p = ws.recv()
    check(op == 10 and p == b"hi", "ping -> pong")
    ws.send(1, '{"type":', fin=False)
    ws.send(9, b"x")
    ws.send(0, '"reset"}')
    op, p = ws.recv()
    check(op == 10, "fragmented text with a ping in between is accepted")
    ws2 = WS(port)
    m = ws2.recv_json()
    check(ws2.status == 101 and m and m[0]["type"] == "error" and "already in use" in m[0]["message"] and m[-1].get("code") == 1013,
          "second client -> error + close 1013")
    ws2.close()
    ws.json(type="ping?")
    check(ws.recv_json(until={"error"})[-1]["type"] == "error", "first client still connected")
    ws.send(8, struct.pack(">H", 1000))
    check(ws.close_code() == 1000, "client close 1000 -> echoed")
    ws.close()

    def violation(fn, want, what):
        ws = WS(port)
        ws.recv_json(until={"hello"})
        fn(ws)
        code = ws.close_code()
        ws.close()
        check(code == want, f"{what} -> close {code} (want {want})")

    violation(lambda w: w.send(1, '{"type":"reset"}', mask=False), 1002, "unmasked frame")
    violation(lambda w: w.send(1, "{}", rsv=4), 1002, "RSV1 bit (no compression)")
    violation(lambda w: w.send(3, "x"), 1002, "reserved opcode 3")
    violation(lambda w: w.send(9, b"x" * 126), 1002, "ping with 126-byte payload")
    violation(lambda w: w.send(9, b"x", fin=False), 1002, "fragmented ping")
    violation(lambda w: w.send(0, "x"), 1002, "continuation without a message")
    violation(lambda w: (w.send(1, "{", fin=False), w.send(1, "}")), 1002, "new message inside a fragmented one")
    violation(lambda w: w.send(1, b'{"type":"\xff"}'), 1007, "invalid UTF-8 text")
    violation(lambda w: w.send(1, "x" * 70000), 1009, "70 KB text message")
    violation(lambda w: w.s.sendall(b"\x82\xff" + struct.pack(">Q", 1 << 40) + b"abcd"), 1009, "binary frame declaring 1 TB")
    violation(lambda w: w.s.sendall(b"\x82\xff" + struct.pack(">Q", 1 << 63) + b"abcd"), 1002, "64-bit length with the top bit")
    violation(lambda w: w.send(8, b"\x03"), 1002, "close with a 1-byte payload")
    violation(lambda w: w.send(8, struct.pack(">H", 1005)), 1002, "close code 1005 on the wire")

    # random frame streams, and disconnects in the middle of frames / decodes
    t0 = time.time()
    for it in range(iters):
        ws = WS(port, timeout=5)
        h = ws.recv_json(until={"hello"})
        if not h or h[-1]["type"] != "hello":
            check(False, f"iteration {it}: no hello ({h})")
            break
        kind = it % 4
        try:
            fuzz_one(ws, kind, rng, audio, hello)
        except OSError:
            pass  # the server closed on a protocol error: expected
        ws.close()
    else:
        check(True, f"{iters} random / truncated / abandoned connections in {time.time() - t0:.1f} s")
    for c in slow:
        c.close()

    # ---------------------------------------------------------------- still healthy?
    time.sleep(0.5)
    check(srv.poll() is None, "server still running")
    hello, msgs = session(port, audio)
    check(msgs and msgs[0]["type"] == "ready" and msgs[-1]["type"] == "stopped", "a normal session still works")
    srv.terminate()
    try:
        rc = srv.wait(15)
    except subprocess.TimeoutExpired:
        srv.kill()
        rc = "timeout"
    log.seek(0)
    out = log.read()
    check(rc == 0 and "ERROR: AddressSanitizer" not in out and "runtime error" not in out,
          f"SIGTERM -> clean exit (rc {rc}), no sanitizer report")
    if rc != 0 or "Sanitizer" in out or "runtime error" in out:
        print(out[-4000:])
    print(f"serve live: {'PASS' if not fails else 'FAIL'} ({len(fails)} failures)")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
