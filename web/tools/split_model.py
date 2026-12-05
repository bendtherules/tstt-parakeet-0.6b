"""Split a .tstt model into chunks + a JSON manifest, for static hosting with a per-file size limit.

  python3 web/tools/split_model.py models/accurate.q8.tstt OUTDIR [--chunk-mib 24]

writes OUTDIR/accurate.q8.tstt.json and OUTDIR/accurate.q8.tstt.part0, .part1, ... The web app (web/engine.js,
MODELS) fetches the manifest, then the chunks, checks each chunk's SHA-256, and writes them straight into the WASM
heap, so the file never has to exist in one piece on the server. 24 MiB chunks stay under every common static host's
limit: GitHub rejects files over 100 MB (and warns over 50 MB), Cloudflare Pages allows 25 MiB per file.

Manifest: {"file", "bytes", "sha256" (whole file), "chunks": [{"url" (relative to the manifest), "bytes", "sha256"}]}
web/serve.py serves the same manifest and chunks on the fly from models/NAME.tstt (no copy needed for development).
"""
import argparse
import hashlib
import json
import os

CHUNK = 24 << 20


def manifest(path, chunk=CHUNK):
    name, size = os.path.basename(path), os.path.getsize(path)
    whole, chunks = hashlib.sha256(), []
    with open(path, "rb") as f:
        i = 0
        while True:
            b = f.read(chunk)
            if not b:
                break
            whole.update(b)
            chunks.append({"url": f"{name}.part{i}", "bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()})
            i += 1
    return {"file": name, "bytes": size, "sha256": whole.hexdigest(), "chunk_bytes": chunk, "chunks": chunks}


def read_chunk(path, index, chunk=CHUNK):
    with open(path, "rb") as f:
        f.seek(index * chunk)
        return f.read(chunk)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("outdir")
    ap.add_argument("--chunk-mib", type=float, default=CHUNK / (1 << 20))
    a = ap.parse_args()
    chunk = int(a.chunk_mib * (1 << 20))
    m = manifest(a.model, chunk)
    os.makedirs(a.outdir, exist_ok=True)
    for i, c in enumerate(m["chunks"]):
        with open(os.path.join(a.outdir, c["url"]), "wb") as f:
            f.write(read_chunk(a.model, i, chunk))
    with open(os.path.join(a.outdir, m["file"] + ".json"), "w") as f:
        json.dump(m, f, indent=1)
    print(f"{m['file']}: {m['bytes']} bytes -> {len(m['chunks'])} chunks of <= {chunk} bytes in {a.outdir}")


if __name__ == "__main__":
    main()
