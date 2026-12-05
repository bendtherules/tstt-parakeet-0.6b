// AudioWorklet: microphone (native rate, e.g. 48 kHz) -> 16 kHz mono float32 chunks posted to the main thread.
//
// Resampling is band-limited (windowed-sinc, Blackman window, cutoff 0.45 * 16 kHz when downsampling) with a
// precomputed table of 256 fractional phases, so it handles any input rate (44.1k, 48k, 96k, ...) without aliasing.
// The Resampler class has no Web Audio dependency, so it can be unit-tested in Node (demo/tests/test_resampler.mjs).
// Shared by the demo page (demo/static, served by demo/server.py) and the web app (web/).

class Resampler {
  constructor(inRate, outRate = 16000, zeroCrossings = 32, phases = 256) {
    this.inRate = inRate;
    this.outRate = outRate;
    this.step = inRate / outRate;                 // input samples per output sample
    this.passthrough = inRate === outRate;
    const fc = 0.45 * Math.min(1, outRate / inRate); // cutoff, cycles per input sample (Nyquist = 0.5)
    this.W = Math.ceil(zeroCrossings / (2 * fc) / 2); // half-width in input samples
    this.P = phases;
    const L = 2 * this.W;
    this.table = new Float32Array((phases + 1) * L);
    for (let p = 0; p <= phases; p++) {
      const frac = p / phases;
      let sum = 0;
      for (let j = 0; j < L; j++) {
        const d = j - (this.W - 1) - frac;          // distance from the output position, input samples
        const x = 2 * fc * d;
        const sinc = x === 0 ? 1 : Math.sin(Math.PI * x) / (Math.PI * x);
        const u = (d + this.W) / (2 * this.W);      // 0..1 across the window
        const win = u <= 0 || u >= 1 ? 0 : 0.42 - 0.5 * Math.cos(2 * Math.PI * u) + 0.08 * Math.cos(4 * Math.PI * u);
        const h = 2 * fc * sinc * win;
        this.table[p * L + j] = h;
        sum += h;
      }
      for (let j = 0; j < L; j++) this.table[p * L + j] /= sum; // unity DC gain for every phase
    }
    // input history: buf[0] corresponds to absolute input index `base`
    this.buf = new Float32Array(8192);
    this.base = -(this.W - 1);                      // pretend W-1 zeros precede the stream
    this.len = this.W - 1;
    this.t = 0;                                     // absolute input position of the next output sample
  }

  // Push input samples; returns a Float32Array of new output samples.
  process(input) {
    if (this.passthrough) return Float32Array.from(input);
    if (this.len + input.length > this.buf.length) {
      const nb = new Float32Array(Math.max(this.buf.length * 2, this.len + input.length));
      nb.set(this.buf.subarray(0, this.len));
      this.buf = nb;
    }
    this.buf.set(input, this.len);
    this.len += input.length;
    const L = 2 * this.W, P = this.P, out = [];
    // output at position t needs input up to floor(t) + W
    while (Math.floor(this.t) + this.W < this.base + this.len) {
      const i0 = Math.floor(this.t);
      const p = Math.round((this.t - i0) * P);
      const start = i0 - (this.W - 1) - this.base;  // index in buf of tap j = 0
      const row = p * L;
      let acc = 0;
      for (let j = 0; j < L; j++) acc += this.buf[start + j] * this.table[row + j];
      out.push(acc);
      this.t += this.step;
    }
    // drop history no longer needed (keep W-1 samples before floor(t))
    const keepFrom = Math.floor(this.t) - (this.W - 1) - this.base;
    if (keepFrom > 4096) {
      this.buf.copyWithin(0, keepFrom, this.len);
      this.len -= keepFrom;
      this.base += keepFrom;
    }
    return Float32Array.from(out);
  }

  // End of stream: pad with zeros so the last real input samples come out.
  flush() {
    return this.passthrough ? new Float32Array(0) : this.process(new Float32Array(2 * this.W));
  }
}
globalThis.Resampler = Resampler;

if (typeof registerProcessor === "function") {
  class MicTo16k extends AudioWorkletProcessor {
    constructor() {
      super();
      this.rs = new Resampler(sampleRate, 16000);
      this.chunk = 800; // 50 ms at 16 kHz per message
      this.acc = new Float32Array(this.chunk);
      this.n = 0;
      this.port.onmessage = (e) => {
        if (e.data === "flush") {
          this.push(this.rs.flush());
          this.send(true);
          this.port.postMessage({ type: "flushed" });
        }
      };
    }
    send(partial) {
      if (this.n === 0) return;
      const out = partial ? this.acc.slice(0, this.n) : this.acc.slice();
      let s = 0;
      for (let i = 0; i < out.length; i++) s += out[i] * out[i];
      this.port.postMessage({ type: "audio", samples: out, rms: Math.sqrt(s / out.length) }, [out.buffer]);
      this.n = 0;
    }
    push(y) {
      let i = 0;
      while (i < y.length) {
        const k = Math.min(this.chunk - this.n, y.length - i);
        this.acc.set(y.subarray(i, i + k), this.n);
        this.n += k;
        i += k;
        if (this.n === this.chunk) this.send(false);
      }
    }
    process(inputs) {
      const ch = inputs[0];
      if (ch && ch.length) {
        let x = ch[0];
        if (ch.length > 1) { // average to mono
          x = new Float32Array(ch[0].length);
          for (const c of ch) for (let i = 0; i < x.length; i++) x[i] += c[i] / ch.length;
        }
        this.push(this.rs.process(x));
      }
      return true;
    }
  }
  registerProcessor("mic-to-16k", MicTo16k);
}
