/* melcmp: dump tstt's normalized log-mel of a WAV as raw f32 [T][nmel], for cross-engine parity checks.
 *
 * Cross-checks the C front-end against another engine's mel dump (e.g. transcribe.cpp's TRANSCRIBE_DUMP_DIR
 * enc.mel.in.f32) before any encoder work is trusted. Frames are independent, so a mismatch localizes the
 * bug to the front-end rather than the model.
 *
 * Usage: melcmp WAV FB.f32 WINDOW.f32 NMEL OUT.f32 PAD_REFLECT
 *   FB      [nmel][257] row-major f32 — a filterbank exactly as the model file stores it (fe.fb); for
 *           cohere_v2 this is the GGUF's frontend.mel_filterbank, extracted as-is.
 *   WINDOW  [400] f32 (Hann, symmetric).
 *   PAD_REFLECT  1 = torch.stft reflect edge padding (NeMo/parakeet), 0 = constant zeros (cohere_v2).
 * Writes T = n/160 + 1 frames, normalized per feature, to OUT.f32. Exit 0 on success. */
#include <stdio.h>
#include <stdlib.h>
#include "internal.h"
#include "tstt.h"

static float *read_f32(const char *path, size_t want) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "melcmp: cannot open %s\n", path); return NULL; }
    float *a = (float *)malloc(want * sizeof(float));
    if (!a || fread(a, sizeof(float), want, f) != want) { fprintf(stderr, "melcmp: short read %s\n", path); free(a); fclose(f); return NULL; }
    fclose(f);
    return a;
}

int main(int argc, char **argv) {
    if (argc != 7) { fprintf(stderr, "usage: %s WAV FB.f32 WINDOW.f32 NMEL OUT.f32 PAD_REFLECT\n", argv[0]); return 2; }
    tstt_frontend_init(); /* FFT twiddle tables: normally created by model load; a bare front-end run must make them */
    const int nmel = atoi(argv[4]);
    if (nmel < 2 || nmel > TSTT_MAX_MEL) { fprintf(stderr, "melcmp: bad nmel %d\n", nmel); return 2; }
    float *audio; int n;
    if (tstt_read_wav(argv[1], &audio, &n) != 0) { fprintf(stderr, "melcmp: cannot read %s\n", argv[1]); return 1; }
    float *fb = read_f32(argv[2], (size_t)nmel * 257), *win = read_f32(argv[3], 400);
    if (!fb || !win) return 1;
    const int T = tstt_mel_frames(n);
    float *mel = (float *)malloc((size_t)T * nmel * sizeof(float));
    float scr[TSTT_MEL_SCRATCH_FLOATS];
    if (!mel || T < 1) { fprintf(stderr, "melcmp: audio too short\n"); return 1; }
    tstt_mel_range_s(win, fb, audio, n, nmel, 0, T, mel, scr, atoi(argv[6]));
    tstt_mel_normalize(mel, T, nmel);
    FILE *o = fopen(argv[5], "wb");
    if (!o) { fprintf(stderr, "melcmp: cannot write %s\n", argv[5]); return 1; }
    fwrite(mel, sizeof(float), (size_t)T * nmel, o);
    fclose(o);
    fprintf(stderr, "melcmp: %d frames x %d bins -> %s\n", T, nmel, argv[5]);
    return 0;
}
