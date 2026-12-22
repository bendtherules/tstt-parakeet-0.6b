"""Word error rate of the C engine output against the TorchScript oracle, per line and overall.

Input: two text files (oracle first, engine second), one transcript per line, same clip order.
Output: per-clip WER and the corpus WER (total edits / total oracle words).
"""
import sys

def edits(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(b)]

ref = open(sys.argv[1], encoding="utf-8").read().splitlines()
hyp = open(sys.argv[2], encoding="utf-8").read().splitlines()
tot_e = tot_w = 0
for i, (r, h) in enumerate(zip(ref, hyp)):
    rw, hw = r.split(), h.split()
    e = edits(rw, hw)
    tot_e += e; tot_w += len(rw)
    print(f"clip {i+1:2d}: words={len(rw):3d} edits={e:3d} wer={e/max(1,len(rw)):.3f}")
print(f"corpus WER = {tot_e / max(1, tot_w):.4f}  ({tot_e} edits / {tot_w} oracle words)")
