"""Store the int8 weight row sums in a .tstt file, so the x86 AVX-VNNI engine does not compute them at load.

  python tools/add_rowsums.py in.tstt out.tstt

For every int8 per-channel matrix "X" (dtype 1, group == K) it adds a raw-bytes tensor (dtype 3) "X.ws" holding the N
little-endian int32 sums sum_k W[n][k] (mat_t.wsum). The format version and every existing tensor are unchanged (the
data only moves by the size of the added directory entries), so the file stays readable by older engines, which ignore
the extra tensors; engines with gemm_q8u (x86 AVX-VNNI) use the stored sums in place (tstt --no-file-rowsums: compute
them anyway, A/B). Other tables (arm64, AVX2, WASM) never read them. Cost: 4 bytes per weight row (0.7 MB on the 110M
model). The engine checks only that each stored sum is in the range a sum of K int8 values can have ([-128 K, 127 K];
otherwise the load fails), not that it matches the weights (that would read every weight, which is what this avoids):
a file whose sums are in range but wrong decodes wrongly but safely, like a file with wrong weights.
"""
import array, struct, sys

HDR = 76     # 'TSTT' u32 version, u32 n_tensors, u32 hparams[16]
ENT = 128    # directory entry
FMT = "<64sII4III QQQQ".replace(" ", "")


def main(src, dst):
    b = open(src, "rb").read()
    assert b[:4] == b"TSTT", "not a .tstt file"
    version, n = struct.unpack_from("<II", b, 4)
    ents = [list(struct.unpack_from(FMT, b, HDR + i * ENT)) for i in range(n)]
    names = {e[0].rstrip(b"\0").decode() for e in ents}
    add = []
    for e in ents:
        name, dt, ndim, s0, s1, _, _, G = e[0].rstrip(b"\0").decode(), e[1], e[2], e[3], e[4], e[5], e[6], e[7]
        if dt != 1 or ndim != 2 or G != s1 or name + ".ws" in names:
            continue
        assert len(name) + 3 < 64, name
        w = array.array("b", b[e[9]:e[9] + s0 * s1])      # standard library only (no numpy): runs anywhere
        sums = array.array("i", (sum(w[r * s1:(r + 1) * s1]) for r in range(s0)))
        if sys.byteorder != "little": sums.byteswap()
        add.append((name + ".ws", sums.tobytes()))
    if not add:
        print("nothing to add"); return
    shift = len(add) * ENT                       # a multiple of 64: every data offset keeps its alignment
    data0 = HDR + n * ENT
    body = bytearray(b[data0:])
    for e in ents:
        e[9] += shift
        if e[11]: e[11] += shift
    out = bytearray(b[:HDR])
    struct.pack_into("<I", out, 8, n + len(add))
    tail = len(b) + shift
    new = []
    for name, raw in add:
        tail = (tail + 63) // 64 * 64
        new.append([name.encode(), 3, 1, len(raw), 0, 0, 0, 0, 0, tail, len(raw), 0, 0])
        tail += len(raw)
    for e in ents + new:
        out += struct.pack(FMT, *e)
    out += body
    for (_, raw), e in zip(add, new):
        out += b"\0" * (e[9] - len(out))
        out += raw
    open(dst, "wb").write(out)
    print(f"{dst}: +{len(add)} row-sum tensors, {len(out) - len(b)} bytes (version {version} unchanged)")


if __name__ == "__main__":
    main(*sys.argv[1:3])
