// Utterance segmentation, a line-by-line port of demo/segmenter.py (energy VAD with an adaptive noise floor), so the
// in-browser engine cuts utterances exactly where the local server does. Same constants, same rules (20 ms frames):
//   * frame level = RMS in dBFS; noise floor = 10th percentile of the levels in the last ~8 s (clamped);
//     a frame is speech if level > max(floor + MARGIN_DB, MIN_SPEECH_DB).
//   * Before speech is confirmed (min_speech_ms of speech frames), only a short pre-roll is kept.
//   * After speech, silence_ms of continuous non-speech ends the segment (trailing silence trimmed to tail_ms).
//   * A segment never grows past max_seg_s: it is cut at the quietest frame of the last cut_search_s seconds and the
//     rest carries over into the next segment.
// The float arithmetic follows numpy (pairwise summation for the frame mean, numpy's linear percentile), so the
// segment boundaries are identical to the Python version for the same samples (web/tests/test_parity.py checks it).

export const SR = 16000;
export const FRAME = 320; // 20 ms

const pyRound = (x) => { // Python 3 round(): half to even
  const f = Math.floor(x), d = x - f;
  if (d > 0.5) return f + 1;
  if (d < 0.5) return f;
  return f % 2 === 0 ? f : f + 1;
};

// numpy's pairwise sum (numpy/_core/src/umath/loops_utils.h.src, PW_BLOCKSIZE 128, 8 accumulators)
function pairwiseSum(a, lo, n) {
  if (n < 8) {
    let res = 0;
    for (let i = 0; i < n; i++) res += a[lo + i];
    return res;
  }
  if (n <= 128) {
    const r = [a[lo], a[lo + 1], a[lo + 2], a[lo + 3], a[lo + 4], a[lo + 5], a[lo + 6], a[lo + 7]];
    let i;
    for (i = 8; i < n - (n % 8); i += 8) for (let k = 0; k < 8; k++) r[k] += a[lo + i + k];
    let res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; i++) res += a[lo + i];
    return res;
  }
  let n2 = Math.floor(n / 2);
  n2 -= n2 % 8;
  return pairwiseSum(a, lo, n2) + pairwiseSum(a, lo + n2, n - n2);
}

// np.percentile(x, q) with the default "linear" method
function percentile(values, q) {
  const s = Float64Array.from(values).sort();
  const n = s.length, qq = q / 100;
  const virt = n * qq + (1 + qq * (1 - 1 - 1)) - 1;
  const below = Math.max(0, Math.min(n - 1, Math.floor(virt)));
  const above = Math.max(0, Math.min(n - 1, below + 1));
  const g = virt - Math.floor(virt);
  const a = s[below], b = s[above], diff = b - a;
  return g >= 0.5 ? b - diff * (1 - g) : a + diff * g;
}

export class Segmenter {
  constructor({ silence_ms = 700, max_seg_s = 20.0, preroll_ms = 300, tail_ms = 300, min_speech_ms = 120,
    margin_db = 10.0, min_speech_db = -55.0, floor_window_s = 8.0, cut_search_s = 2.0 } = {}) {
    const f = FRAME * 1000 / SR;
    this.silence_frames = Math.max(1, pyRound(silence_ms / f));
    this.max_frames = Math.max(10, pyRound(max_seg_s * 1000 / f));
    this.preroll_frames = Math.max(1, pyRound(preroll_ms / f));
    this.tail_frames = Math.max(0, pyRound(tail_ms / f));
    this.min_speech_frames = Math.max(1, pyRound(min_speech_ms / f));
    this.cut_search_frames = Math.max(1, pyRound(cut_search_s * 1000 / f));
    this.margin_db = margin_db;
    this.min_speech_db = min_speech_db;
    this.histMax = Math.max(10, pyRound(floor_window_s * 1000 / f));
    this.hist = [];
    this.floor = -70.0;
    this.n_frames_seen = 0;
    this.pending = new Float32Array(0);
    this.total_samples = 0;
    this.peak_db = -100.0;
    this._sq = new Float64Array(FRAME);
    this._resetSegment(0);
  }

  _resetSegment(start) {
    this.frames = [];   // Float32Array(FRAME) per frame
    this.levels = [];
    this.speech = [];
    this.seg_start = start;
    this.speech_count = 0;
    this.sil_run = 0;
    this.triggered = false;
    this.version = 0;
  }

  get has_speech() { return this.triggered; }

  current() { return concat(this.frames, this.frames.length); }

  // Add 16 kHz float32 samples. Returns finished segments: {audio, start, end, reason: "silence"|"max_len"}.
  feed(samples) {
    let x = samples;
    this.total_samples += x.length;
    if (this.pending.length) {
      const y = new Float32Array(this.pending.length + x.length);
      y.set(this.pending);
      y.set(x, this.pending.length);
      x = y;
    }
    const n = Math.floor(x.length / FRAME);
    this.pending = x.slice(n * FRAME);
    const out = [];
    for (let i = 0; i < n; i++) {
      const fr = x.slice(i * FRAME, (i + 1) * FRAME);
      for (let j = 0; j < FRAME; j++) this._sq[j] = fr[j] * fr[j];
      const lv = 10.0 * Math.log10(pairwiseSum(this._sq, 0, FRAME) / FRAME + 1e-10);
      const seg = this._frame(fr, lv);
      if (seg) out.push(seg);
    }
    return out;
  }

  // End of stream: the segment in progress if it contains speech (else null), and reset.
  flush() {
    let seg = null;
    if (this.triggered && this.frames.length) seg = this._emit(this.frames.length, "flush");
    else this._resetSegment(this._streamPos());
    this.pending = new Float32Array(0);
    return seg;
  }

  _streamPos() { return this.seg_start + this.frames.length * FRAME; }

  _updateFloor(level) {
    this.hist.push(level);
    if (this.hist.length > this.histMax) this.hist.shift();
    this.n_frames_seen += 1;
    if (this.n_frames_seen % 10 === 1) this.floor = Math.min(Math.max(percentile(this.hist, 10), -80.0), -35.0);
  }

  _frame(audio, level) {
    this._updateFloor(level);
    this.peak_db = Math.max(this.peak_db, level);
    const isSpeech = level > Math.max(this.floor + this.margin_db, this.min_speech_db);
    this.frames.push(audio);
    this.levels.push(level);
    this.speech.push(isSpeech);
    this.version += 1;
    if (isSpeech) { this.speech_count += 1; this.sil_run = 0; } else this.sil_run += 1;

    if (!this.triggered) {
      if (this.speech_count >= this.min_speech_frames) this.triggered = true;
      else if (this.sil_run >= this.preroll_frames) {
        const drop = this.frames.length - this.preroll_frames;
        if (drop > 0) this._dropFront(drop);
        this.speech_count = 0;
      }
      return null;
    }
    if (this.sil_run >= this.silence_frames) {
      const keep = this.frames.length - this.sil_run + Math.min(this.tail_frames, this.sil_run);
      return this._emit(keep, "silence");
    }
    if (this.frames.length >= this.max_frames) {
      const lo = Math.max(1, this.frames.length - this.cut_search_frames);
      let cut = lo;
      for (let i = lo + 1; i < this.levels.length; i++) if (this.levels[i] < this.levels[cut]) cut = i;
      return this._emit(cut, "max_len");
    }
    return null;
  }

  _dropFront(k) {
    this.frames.splice(0, k); this.levels.splice(0, k); this.speech.splice(0, k);
    this.seg_start += k * FRAME;
  }

  _emit(k, reason) {
    const seg = { audio: concat(this.frames, k), start: this.seg_start, end: this.seg_start + k * FRAME, reason };
    const rest = [this.frames.slice(k), this.levels.slice(k), this.speech.slice(k)];
    const start = this.seg_start + k * FRAME;
    this._resetSegment(start);
    if (reason === "max_len") {
      [this.frames, this.levels, this.speech] = rest;
      this.speech_count = this.speech.reduce((a, b) => a + (b ? 1 : 0), 0);
      this.triggered = true;
      this.version = 1;
    } else this.seg_start = start + rest[0].length * FRAME;
    return seg;
  }
}

function concat(frames, k) {
  const out = new Float32Array(k * FRAME);
  for (let i = 0; i < k; i++) out.set(frames[i], i * FRAME);
  return out;
}

// Segment a whole recording at once (same as segmenter.segment_offline).
export function segmentOffline(audio, opts) {
  const s = new Segmenter(opts), segs = [];
  for (let i = 0; i < audio.length; i += SR * 10) segs.push(...s.feed(audio.subarray(i, i + SR * 10)));
  const last = s.flush();
  if (last) segs.push(last);
  return segs;
}
