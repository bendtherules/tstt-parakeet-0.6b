// Unit test of the AudioWorklet resampler (web/worklet.js, shared by demo/ and web/) in Node: node demo/tests/test_resampler.mjs
// Checks output length, passband gain, stopband rejection (aliasing), chunking invariance and long-run timing.
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const ctx = { Math, Float32Array, Array };
vm.createContext(ctx);
vm.runInContext(fs.readFileSync(path.join(here, "../../web/worklet.js"), "utf8") + "\nglobalThis.R = Resampler;", ctx);
const Resampler = ctx.R;

let fails = 0;
const check = (ok, msg) => { console.log((ok ? "ok   " : "FAIL ") + msg); if (!ok) fails++; };

function tone(rate, hz, sec, amp = 0.5) {
  const x = new Float32Array(Math.round(rate * sec));
  for (let i = 0; i < x.length; i++) x[i] = amp * Math.sin((2 * Math.PI * hz * i) / rate);
  return x;
}
function run(rate, x, block = 128) {
  const r = new Resampler(rate, 16000);
  const parts = [];
  for (let i = 0; i < x.length; i += block) parts.push(r.process(x.subarray(i, i + block)));
  parts.push(r.flush());
  const n = parts.reduce((a, p) => a + p.length, 0);
  const y = new Float32Array(n);
  let o = 0;
  for (const p of parts) { y.set(p, o); o += p.length; }
  return y;
}
function rms(y, skip = 400) {
  let s = 0, n = 0;
  for (let i = skip; i < y.length - skip; i++) { s += y[i] * y[i]; n++; }
  return Math.sqrt(s / n);
}

for (const rate of [48000, 44100, 96000, 22050, 16000]) {
  const y = run(rate, tone(rate, 1000, 2));
  const want = 2 * 16000;
  check(Math.abs(y.length - want) <= 64, `${rate} Hz: 2 s -> ${y.length} samples (want ~${want})`);
  const g = rms(y) / (0.5 / Math.SQRT2);
  check(Math.abs(g - 1) < 0.01, `${rate} Hz: 1 kHz passband gain ${g.toFixed(4)}`);
  if (rate > 16000) {
    const g6 = rms(run(rate, tone(rate, 6000, 2))) / (0.5 / Math.SQRT2);
    check(g6 > 0.97, `${rate} Hz: 6 kHz passband gain ${g6.toFixed(4)}`);
    for (const hz of [9000, Math.min(12000, rate / 2 - 500)]) { // would alias into 0-8 kHz without the low-pass
      const a = rms(run(rate, tone(rate, hz, 2))) / (0.5 / Math.SQRT2);
      const db = 20 * Math.log10(a + 1e-12);
      check(db < -50, `${rate} Hz: ${hz} Hz tone (above 8 kHz) suppressed to ${db.toFixed(1)} dB`);
    }
  }
}
// chunking invariance: same output whatever the block size
{
  const x = tone(48000, 440, 1);
  for (let i = 0; i < x.length; i++) x[i] += 0.1 * Math.sin(i * 0.37);
  const a = run(48000, x, 128), b = run(48000, x, 977);
  let maxd = a.length === b.length ? 0 : Infinity;
  for (let i = 0; i < Math.min(a.length, b.length); i++) maxd = Math.max(maxd, Math.abs(a[i] - b[i]));
  check(maxd < 1e-6, `block size 128 vs 977: identical output (max diff ${maxd})`);
}
// 1 hour of 48 kHz input in 128-sample blocks keeps its timing (no drift) and memory bounded
{
  const r = new Resampler(48000, 16000);
  const blk = new Float32Array(128);
  let n = 0;
  for (let i = 0; i < 48000 * 600 / 128; i++) n += r.process(blk).length;
  check(Math.abs(n - 16000 * 600) <= r.W, `10 min at 48 kHz -> ${n} samples (want ${16000 * 600} minus the ${Math.ceil(r.W / 3)}-sample filter delay), no drift`);
  check(r.buf.length <= 16384, "history buffer stays bounded");
}

console.log(fails ? `FAIL (${fails})` : "PASS");
process.exit(fails ? 1 : 0);
