#!/bin/sh
# Transcribe any audio file macOS can read (m4a, mp3, wav, aiff, caf, ...) with the tstt engine.
#
# Usage: tools/transcribe.sh [-m model.tstt] file [file ...]
#
# Each input is converted to 16 kHz mono 16-bit WAV with macOS's built-in afconvert.
# On Linux, use ffmpeg instead:  ffmpeg -i in.mp3 -ar 16000 -ac 1 -c:a pcm_s16le out.wav
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
model="$here/models/tiny.q8.tstt"
[ -f "$model" ] || model="$here/models/ctc_small.q8.tstt"
if [ "${1:-}" = "-m" ]; then
    model=$2
    shift 2
fi
[ $# -ge 1 ] || { echo "usage: $0 [-m model.tstt] audio-file ..." >&2; exit 1; }
[ -x "$here/build/tstt" ] || make -C "$here" >/dev/null
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
i=0
for f in "$@"; do
    i=$((i + 1))
    afconvert -f WAVE -d LEI16@16000 -c 1 "$f" "$tmp/$i.wav"
    printf '%s: ' "$f"
    "$here/build/tstt" -m "$model" "$tmp/$i.wav"
done
