"""Utterance segmentation for the pseudo-streaming demo: an energy VAD with an adaptive noise floor.

The engine's model is offline (full-context attention, per-utterance mel normalization), so the demo re-decodes the
whole current utterance every few hundred ms and needs to know where an utterance ends, to keep that buffer short.

Rules (20 ms frames):
  * frame level = RMS in dBFS; noise floor = 10th percentile of the levels in the last ~8 s (clamped);
    a frame is speech if level > max(floor + MARGIN_DB, MIN_SPEECH_DB).
  * Before speech is confirmed (MIN_SPEECH_MS of speech frames), only a short pre-roll is kept.
  * After speech, SILENCE_MS of continuous non-speech ends the segment (trailing silence trimmed to TAIL_MS).
  * A segment never grows past MAX_SEG_S: it is cut at the quietest frame of the last CUT_SEARCH_S seconds and the
    rest carries over into the next segment, so a decode never costs more than one MAX_SEG_S utterance.

Pure Python + numpy, no I/O: server.py and the tests drive it.
"""
from collections import deque

import numpy as np

SR = 16000
FRAME = 320  # 20 ms


class Segmenter:
    def __init__(self, silence_ms=700, max_seg_s=20.0, preroll_ms=300, tail_ms=300, min_speech_ms=120,
                 margin_db=10.0, min_speech_db=-55.0, floor_window_s=8.0, cut_search_s=2.0):
        f = FRAME * 1000 / SR  # ms per frame
        self.silence_frames = max(1, round(silence_ms / f))
        self.max_frames = max(10, round(max_seg_s * 1000 / f))
        self.preroll_frames = max(1, round(preroll_ms / f))
        self.tail_frames = max(0, round(tail_ms / f))
        self.min_speech_frames = max(1, round(min_speech_ms / f))
        self.cut_search_frames = max(1, round(cut_search_s * 1000 / f))
        self.margin_db, self.min_speech_db = margin_db, min_speech_db
        self.hist = deque(maxlen=max(10, round(floor_window_s * 1000 / f)))
        self.floor = -70.0
        self.n_frames_seen = 0
        self.pending = np.zeros(0, np.float32)  # < 1 frame of not-yet-analysed samples
        self.total_samples = 0                  # every sample ever fed (stream clock)
        self.peak_db = -100.0                   # loudest frame seen (for "no speech detected" diagnostics)
        self._reset_segment(0)

    def _reset_segment(self, start_sample):
        self.frames = []        # audio of the current segment, one array per frame
        self.levels = []        # dB per frame
        self.speech = []        # bool per frame
        self.seg_start = start_sample  # stream sample index of the segment's first sample
        self.speech_count = 0
        self.sil_run = 0
        self.triggered = False
        self.version = 0        # bumps whenever the segment audio changes (so partials can skip no-ops)

    # ------------------------------------------------------------------ public
    @property
    def has_speech(self):
        return self.triggered

    def current(self):
        """Audio of the segment in progress (for a partial decode)."""
        return np.concatenate(self.frames) if self.frames else np.zeros(0, np.float32)

    def current_duration(self):
        return len(self.frames) * FRAME / SR

    def feed(self, samples):
        """Add 16 kHz float32 samples. Returns a list of finished segments: dicts with 'audio', 'start', 'end'
        (stream sample indices) and 'reason' ('silence' or 'max_len')."""
        x = np.asarray(samples, np.float32)
        self.total_samples += len(x)
        if len(self.pending):
            x = np.concatenate([self.pending, x])
        n = len(x) // FRAME
        self.pending = x[n * FRAME:].copy()
        if n == 0:
            return []
        fr = x[:n * FRAME].reshape(n, FRAME)
        lv = 10.0 * np.log10(np.mean(fr.astype(np.float64) ** 2, axis=1) + 1e-10)
        out = []
        for i in range(n):
            seg = self._frame(fr[i].copy(), float(lv[i]))
            if seg is not None:
                out.append(seg)
        return out

    def flush(self):
        """End of stream: return the segment in progress if it contains speech (else None), and reset."""
        seg = None
        if self.triggered and self.frames:
            seg = self._emit(len(self.frames), "flush")
        else:
            self._reset_segment(self._stream_pos())
        self.pending = np.zeros(0, np.float32)
        return seg

    # ------------------------------------------------------------------ internals
    def _stream_pos(self):
        return self.seg_start + len(self.frames) * FRAME

    def _update_floor(self, level):
        self.hist.append(level)
        self.n_frames_seen += 1
        if self.n_frames_seen % 10 == 1:  # every 200 ms is plenty
            self.floor = float(min(max(np.percentile(np.fromiter(self.hist, float), 10), -80.0), -35.0))

    def _frame(self, audio, level):
        self._update_floor(level)
        self.peak_db = max(self.peak_db, level)
        is_speech = level > max(self.floor + self.margin_db, self.min_speech_db)
        self.frames.append(audio)
        self.levels.append(level)
        self.speech.append(is_speech)
        self.version += 1
        if is_speech:
            self.speech_count += 1
            self.sil_run = 0
        else:
            self.sil_run += 1

        if not self.triggered:
            if self.speech_count >= self.min_speech_frames:
                self.triggered = True
            elif self.sil_run >= self.preroll_frames:
                # no speech yet: forget scattered clicks and keep only the pre-roll
                drop = len(self.frames) - self.preroll_frames
                if drop > 0:
                    self._drop_front(drop)
                self.speech_count = 0
            return None

        if self.sil_run >= self.silence_frames:
            keep = len(self.frames) - self.sil_run + min(self.tail_frames, self.sil_run)
            seg = self._emit(keep, "silence")
            return seg
        if len(self.frames) >= self.max_frames:
            lo = max(1, len(self.frames) - self.cut_search_frames)
            cut = lo + int(np.argmin(self.levels[lo:]))
            return self._emit(cut, "max_len")
        return None

    def _drop_front(self, k):
        del self.frames[:k], self.levels[:k], self.speech[:k]
        self.seg_start += k * FRAME

    def _emit(self, k, reason):
        """Emit frames[:k] as a finished segment. Frames after k (silence or carry-over) start the next segment;
        trailing silence after an endpoint is dropped."""
        audio = np.concatenate(self.frames[:k]) if k else np.zeros(0, np.float32)
        seg = {"audio": audio, "start": self.seg_start, "end": self.seg_start + k * FRAME, "reason": reason}
        rest = (self.frames[k:], self.levels[k:], self.speech[k:])
        start = self.seg_start + k * FRAME
        self._reset_segment(start)
        if reason == "max_len":  # mid-speech cut: carry the remainder over, still in speech
            self.frames, self.levels, self.speech = list(rest[0]), list(rest[1]), list(rest[2])
            self.speech_count = sum(self.speech)
            self.triggered = True
            self.version = 1
        else:  # silence endpoint / flush: the dropped remainder is silence
            self.seg_start = start + len(rest[0]) * FRAME
        return seg


def segment_offline(audio, **kw):
    """Segment a whole recording at once (used for file uploads)."""
    s = Segmenter(**kw)
    segs = []
    step = SR * 10
    for i in range(0, len(audio), step):
        segs.extend(s.feed(audio[i:i + step]))
    last = s.flush()
    if last is not None:
        segs.append(last)
    return segs
