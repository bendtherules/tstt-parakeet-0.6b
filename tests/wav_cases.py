"""Test helper: edge-case WAV files (very short, empty, odd headers)."""
import struct, sys, os, math
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
def wav(name, n, rate=16000, ch=1, bits=16, fmt=1, data_sz=None, amp=0.3, f=440.0):
    if bits == 16: pcm = b"".join(struct.pack("<h", int(32767 * amp * math.sin(2 * math.pi * f * i / rate))) for i in range(n * ch))
    else: pcm = b"".join(struct.pack("<f", amp * math.sin(2 * math.pi * f * i / rate)) for i in range(n * ch))
    ds = len(pcm) if data_sz is None else data_sz
    h = b"RIFF" + struct.pack("<I", 36 + ds & 0xffffffff) + b"WAVE" + b"fmt " + struct.pack("<IHHIIHH", 16, fmt, ch, rate, rate * ch * bits // 8, ch * bits // 8, bits) + b"data" + struct.pack("<I", ds)
    open(os.path.join(out, name + ".wav"), "wb").write(h + pcm)
for n in (0, 1, 2, 3, 159, 160, 161, 255, 256, 257, 400, 479, 480, 640, 800, 1600):
    wav(f"len{n:05d}", n)
wav("silence_1s", 16000, amp=0.0)
wav("clipped_1s", 16000, amp=1.0)
wav("datasz_ffffffff", 16000, data_sz=0xffffffff)   # streaming WAV as written by ffmpeg to a pipe
wav("float32_1s", 16000, bits=32, fmt=3)
wav("stereo_1s", 16000, ch=2)
wav("rate8k", 8000, rate=8000)
# NaN / Inf float samples
import struct as S
p = os.path.join(out, "float_nan.wav"); pcm = S.pack("<f", float("nan")) * 16000
open(p, "wb").write(b"RIFF" + S.pack("<I", 36 + len(pcm)) + b"WAVE" + b"fmt " + S.pack("<IHHIIHH", 16, 3, 1, 16000, 64000, 4, 32) + b"data" + S.pack("<I", len(pcm)) + pcm)
p = os.path.join(out, "float_inf.wav"); pcm = (S.pack("<f", 0.1) * 100 + S.pack("<f", float("inf"))) * 160
open(p, "wb").write(b"RIFF" + S.pack("<I", 36 + len(pcm)) + b"WAVE" + b"fmt " + S.pack("<IHHIIHH", 16, 3, 1, 16000, 64000, 4, 32) + b"data" + S.pack("<I", len(pcm)) + pcm)
print(len(os.listdir(out)), "wav cases")
# extra structural cases (engine change 2026-11-29)
def raw(name, body):
    open(os.path.join(out, name + ".wav"), "wb").write(body)
fmt16 = b"fmt " + S.pack("<IHHIIHH", 16, 1, 1, 16000, 32000, 2, 16)
pcm = S.pack("<h", 1000) * 1600
raw("data_before_fmt", b"RIFF" + S.pack("<I", 4 + 8 + len(pcm) + len(fmt16)) + b"WAVE" + b"data" + S.pack("<I", len(pcm)) + pcm + fmt16)
raw("truncated_data", b"RIFF" + S.pack("<I", 36 + 32000) + b"WAVE" + fmt16 + b"data" + S.pack("<I", 32000) + pcm[:1001])
raw("huge_junk_chunk", b"RIFF" + S.pack("<I", 0xffffffff) + b"WAVE" + b"LIST" + S.pack("<I", 0xfffffff0) + b"xx")
raw("fmt_too_big", b"RIFF" + S.pack("<I", 100) + b"WAVE" + b"fmt " + S.pack("<I", 0x7fffffff) + b"\0" * 16)
raw("fmt_short", b"RIFF" + S.pack("<I", 100) + b"WAVE" + b"fmt " + S.pack("<I", 4) + b"\1\0\1\0" + b"data" + S.pack("<I", 4) + b"\0" * 4)
raw("pcm24", b"RIFF" + S.pack("<I", 100) + b"WAVE" + b"fmt " + S.pack("<IHHIIHH", 16, 1, 1, 16000, 48000, 3, 24) + b"data" + S.pack("<I", 300) + b"\1" * 300)
raw("header_only", b"RIFF" + S.pack("<I", 4) + b"WAVE")
raw("empty", b"")
raw("odd_fmt_chunk", b"RIFF" + S.pack("<I", 100) + b"WAVE" + b"fmt " + S.pack("<IHHIIHHB", 17, 1, 1, 16000, 32000, 2, 16, 0) + b"\0" + b"data" + S.pack("<I", len(pcm)) + pcm)
print(len(os.listdir(out)), "wav cases (with extras)")
