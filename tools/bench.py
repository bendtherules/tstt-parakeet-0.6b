"""LibriSpeech benchmark for the tstt engine: accuracy (WER), speed (RTF) and peak memory.

  python tools/bench.py acc   MODEL.tstt [tstt flags...] [--sets test-clean,test-other] [--jobs 4]
  python tools/bench.py speed MODEL.tstt [tstt flags...] [--runs 3]
  python tools/bench.py rss   MODEL.tstt [tstt flags...]

  MODEL.tstt   any converted model (tools/convert.py); extra arguments go to build/tstt unchanged, e.g.
               `-t 4`, `--ctc`, `--no-pos-cache`.  --bin PATH: another tstt binary (default build/tstt).

Data: data/librispeech/{test-clean,test-other}.tsv from tools/prep_librispeech.py (rows: id, wav, samples, text).

acc   : the full test sets, sharded over --jobs concurrent single-threaded processes (the timing of these runs is not
        used). Corpus-level WER = total edits / total reference words, after Whisper's EnglishTextNormalizer (the
        normalizer of the Open ASR leaderboard) on both reference and hypothesis. Needs jiwer and whisper-normalizer.
speed : a fixed subset, data/speed.tsv (100 random utterances from each test set, seed 0: 1,319.5 s of audio), one
        process per run, --runs separate processes, median RTF reported. RTF = compute time / audio duration;
        compute excludes model load and WAV reading. Run it on an otherwise idle machine.
rss   : peak resident memory (/usr/bin/time -l on macOS, -v on Linux) of one process that loads the model and decodes
        the longest test-clean utterance (35.0 s).
Results are appended to results/{accuracy,speed,rss}.json (keyed by the command line); hypotheses go to results/hyps/.
"""
import json, os, random, re, statistics, subprocess, sys, tempfile, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(ROOT, os.environ.get("TSTT_RESULTS", "results"))
DATA = os.path.join(ROOT, "data/librispeech")
LINUX = sys.platform.startswith("linux")


def read_tsv(path):
    return [line.rstrip("\n").split("\t") for line in open(path)]


def load_json(name):
    p = os.path.join(RES, name)
    return json.load(open(p)) if os.path.exists(p) else {}


def save_json(name, d):
    os.makedirs(RES, exist_ok=True)
    json.dump(d, open(os.path.join(RES, name), "w"), indent=1, sort_keys=True)


def parse_timing(stderr):
    m = re.search(r"load ([\d.]+) ms, audio ([\d.]+) s, compute ([\d.]+) s, RTF ([\d.]+)", stderr)
    if not m:
        raise RuntimeError("no timing line in:\n" + stderr[-2000:])
    return dict(load_ms=float(m[1]), audio_s=float(m[2]), compute_s=float(m[3]), rtf=float(m[4]))


def peak_rss_mib(stderr):
    m = re.search(r"(\d+)\s+maximum resident set size", stderr)            # macOS /usr/bin/time -l: bytes
    if m:
        return int(m[1]) / 2**20
    m = re.search(r"Maximum resident set size \(kbytes\): (\d+)", stderr)  # GNU time -v: KiB
    return int(m[1]) / 1024 if m else None


def wer(refs, hyps):
    import jiwer
    from whisper_normalizer.english import EnglishTextNormalizer
    norm = EnglishTextNormalizer()
    R, H = [], []
    for r, h in zip(refs, hyps):
        r, h = norm(r), norm(h)
        if r.strip():
            R.append(r); H.append(h if h.strip() else "<empty>")
    o = jiwer.process_words(R, H)
    n = sum(len(r.split()) for r in R)
    return dict(wer=100 * o.wer, sub=o.substitutions, dele=o.deletions, ins=o.insertions, ref_words=n, utts=len(R))


def acc(cmd, key, sets, jobs):
    out = load_json("accuracy.json")
    os.makedirs(os.path.join(RES, "hyps"), exist_ok=True)
    for s in sets:
        rows = read_tsv(os.path.join(DATA, s + ".tsv"))
        t0 = time.time()
        hyp = {}
        with tempfile.TemporaryDirectory() as td:
            procs = []
            for j in range(jobs):
                sh = os.path.join(td, f"shard{j}.tsv")
                with open(sh, "w") as f:
                    for r in rows[j::jobs]:
                        f.write("\t".join(r[:2]) + "\n")
                procs.append(subprocess.Popen(cmd + ["-l", sh], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))
            for p in procs:
                so, se = p.communicate()
                if p.returncode:
                    raise RuntimeError(f"tstt failed: {se[-2000:]}")
                for line in so.splitlines():
                    k, _, v = line.partition("\t")
                    hyp[k] = v
        missing = [r[0] for r in rows if r[0] not in hyp]
        assert not missing, f"{s}: {len(missing)} missing transcripts"
        tag = re.sub(r"[^\w.+-]+", "_", key)
        with open(os.path.join(RES, "hyps", f"{tag}_{s}.tsv"), "w") as f:
            for r in rows:
                f.write(f"{r[0]}\t{hyp[r[0]]}\n")
        w = wer([r[3] for r in rows], [hyp[r[0]] for r in rows])
        out.setdefault(key, {})[s] = w
        save_json("accuracy.json", out)
        print(f"{s:11s} WER {w['wer']:.2f}%  (S {w['sub']} D {w['dele']} I {w['ins']} / {w['ref_words']} words,"
              f" {w['utts']} utts)  [{time.time() - t0:.0f} s wall]", flush=True)


def speed_subset():
    p = os.path.join(ROOT, "data/speed.tsv")
    if not os.path.exists(p):
        rnd = random.Random(0)
        sel = []
        for s in ("test-clean", "test-other"):
            sel += rnd.sample(read_tsv(os.path.join(DATA, s + ".tsv")), 100)
        with open(p, "w") as f:
            for r in sel:
                f.write("\t".join(r) + "\n")
    return p


def speed(cmd, key, runs):
    lst = speed_subset()
    out = load_json("speed.json")
    rs = []
    print(f"load average before: {os.getloadavg()[0]:.2f}", flush=True)
    for r in range(runs):
        p = subprocess.run(cmd + ["-l", lst], capture_output=True, text=True)
        if p.returncode:
            raise RuntimeError(p.stderr[-2000:])
        t = parse_timing(p.stderr)
        rs.append(t)
        print(f"run {r + 1}: RTF {t['rtf']:.5f}  load {t['load_ms']:.1f} ms", flush=True)
    med = {k: statistics.median(x[k] for x in rs) for k in ("rtf", "load_ms", "compute_s")}
    out[key] = dict(median=med, runs=rs, audio_s=rs[0]["audio_s"])
    save_json("speed.json", out)
    print(f"RTF median {med['rtf']:.5f} over {rs[0]['audio_s']:.1f} s of audio"
          f" (1 hour in {3600 * med['rtf']:.1f} s)", flush=True)


def rss(cmd, key):
    rows = read_tsv(os.path.join(DATA, "test-clean.tsv"))
    longest = max(rows, key=lambda r: int(r[2]))
    with tempfile.TemporaryDirectory() as td:
        lst = os.path.join(td, "longest.tsv")
        with open(lst, "w") as f:
            f.write("\t".join(longest) + "\n")
        p = subprocess.run(["/usr/bin/time", "-v" if LINUX else "-l"] + cmd + ["-l", lst], capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(p.stderr[-2000:])
    mib = peak_rss_mib(p.stderr)
    out = load_json("rss.json")
    out[key] = dict(peak_rss_mib=mib, utt=longest[0], dur_s=int(longest[2]) / 16000)
    save_json("rss.json", out)
    print(f"peak RSS {mib:.1f} MiB on {longest[0]} ({int(longest[2]) / 16000:.1f} s)", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    def opt(name, default):
        if name in a:
            i = a.index(name); v = a[i + 1]; del a[i:i + 2]; return v
        return default
    sets = opt("--sets", "test-clean,test-other").split(",")
    jobs, runs = int(opt("--jobs", "4")), int(opt("--runs", "3"))
    binary = opt("--bin", os.path.join(ROOT, "build/tstt"))
    if len(a) < 2 or a[0] not in ("acc", "speed", "rss"):
        sys.exit(__doc__)
    mode, model, flags = a[0], a[1], a[2:]
    cmd = [binary, "-m", model, *flags]
    key = " ".join([os.path.relpath(binary, ROOT), os.path.basename(model), *flags])
    {"acc": lambda: acc(cmd, key, sets, jobs), "speed": lambda: speed(cmd, key, runs), "rss": lambda: rss(cmd, key)}[mode]()
