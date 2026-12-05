"""Stream a LibriSpeech .tar.gz from stdin, convert each FLAC to 16 kHz mono 16-bit WAV,
and write <out>/<set>.tsv with: utt_id \t wav_path \t num_samples \t reference text.
Usage: curl -sL URL | python -I tools/prep_librispeech.py data/librispeech test-clean [max_utts]"""
import io, os, sys, tarfile
import soundfile as sf

out_root, name = sys.argv[1], sys.argv[2]
max_utts = int(sys.argv[3]) if len(sys.argv) > 3 else 1 << 30
wav_dir = os.path.join(out_root, name)
os.makedirs(wav_dir, exist_ok=True)
texts, lens = {}, {}
with tarfile.open(fileobj=sys.stdin.buffer, mode="r|gz") as tf:
    for m in tf:
        if not m.isfile():
            continue
        data = tf.extractfile(m).read()
        base = os.path.basename(m.name)
        if base.endswith(".trans.txt"):
            for line in data.decode().splitlines():
                uid, txt = line.split(" ", 1)
                texts[uid] = txt.strip()
        elif base.endswith(".flac"):
            uid = base[:-5]
            audio, sr = sf.read(io.BytesIO(data), dtype="int16")
            assert sr == 16000 and audio.ndim == 1, (uid, sr, audio.shape)
            sf.write(os.path.join(wav_dir, uid + ".wav"), audio, 16000, subtype="PCM_16")
            lens[uid] = len(audio)
            if len(lens) >= max_utts:
                break
with open(os.path.join(out_root, name + ".tsv"), "w") as f:
    for uid in sorted(lens):
        f.write(f"{uid}\t{os.path.abspath(os.path.join(wav_dir, uid + '.wav'))}\t{lens[uid]}\t{texts.get(uid, '')}\n")
print(name, len(lens), "utts", sum(lens.values()) / 16000 / 3600, "hours")
