// Runs a WASI build of tstt (wasm/build.sh) in Node:
//   node wasm/tstt.mjs [--auto|--relaxed|--simd128] [tstt arguments]        the engine CLI (cli/main.c)
//   node wasm/tstt.mjs --wasm build/wasm/test_kernels-relaxed.wasm           any other WASI program of the build
// --auto (default) uses the relaxed-SIMD build on arm64 when this engine validates relaxed SIMD, else SIMD128.
// The host file system is visible to the module (preopen "/" -> "/", or the current drive on Windows); relative paths
// are resolved against the current directory, including the paths inside a -l list file.
import { readFileSync, writeFileSync, mkdtempSync, rmSync } from "node:fs";
import { resolve, join } from "node:path";
import { tmpdir } from "node:os";
import { WASI } from "node:wasi";
import { fileURLToPath } from "node:url";

const dir = fileURLToPath(new URL(".", import.meta.url));
export function hasRelaxedSimd() {
  // (func (result v128) (i32x4.relaxed_dot_i8x16_i7x16_add_s (v128.const 0) (v128.const 0) (v128.const 0)))
  const body = [0x00, 0xfd, 0x0c, ...Array(16).fill(0), 0xfd, 0x0c, ...Array(16).fill(0), 0xfd, 0x0c, ...Array(16).fill(0),
    0xfd, 0x93, 0x02, 0x0b];
  const code = [0x01, body.length, ...body]; // 1 function, body size, body (starts with local decl count 0)
  const mod = new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 0x60, 0, 1, 0x7b, 3, 2, 1, 0, 10, code.length, ...code]);
  return WebAssembly.validate(mod);
}

// The module sees the host file system through one preopen: "/" -> "/" (POSIX) or the current drive (Windows).
const win = process.platform === "win32", root = win ? resolve(".").slice(0, 3) : "/";
const wpath = (p) => (win ? "/" + resolve(p).slice(3).replace(/\\/g, "/") : resolve(p));

let args = process.argv.slice(2), variant = "auto", file = null;
if (args[0] === "--wasm") { file = resolve(args[1]); args = args.slice(2); }
else if (["--auto", "--relaxed", "--simd128"].includes(args[0])) { variant = args[0].slice(2); args = args.slice(1); }
if (!file) {
  // relaxed SIMD (sign trick) is 2x faster on arm64 V8 but ~5% slower on x86 V8 (measured): use it on arm64 only
  if (variant === "auto") variant = hasRelaxedSimd() && process.arch === "arm64" ? "relaxed" : "simd128";
  file = join(dir, `tstt-${variant}.wasm`);
}
// absolute paths for file arguments and list entries (the module's working directory is "/")
let tmp = null;
for (let i = 0; i < args.length; i++) {
  if (args[i] === "-l" && i + 1 < args.length) {
    const rows = readFileSync(args[i + 1], "utf8").split("\n").map((l) => {
      const p = l.split("\t");
      if (p.length >= 2 && p[1]) p[1] = wpath(p[1]);
      return p.join("\t");
    });
    tmp = mkdtempSync(join(tmpdir(), "tstt-wasm-"));
    writeFileSync(join(tmp, "list.tsv"), rows.join("\n"));
    args[++i] = wpath(join(tmp, "list.tsv"));
  } else if (["-m", "--dump"].includes(args[i]) && i + 1 < args.length) { args[i + 1] = wpath(args[i + 1]); i++; }
  else if (/\.(wav|tstt)$/.test(args[i])) args[i] = wpath(args[i]);
}
const wasi = new WASI({ version: "preview1", args: [file, ...args], env: {}, preopens: { "/": root }, returnOnExit: true });
const mod = await WebAssembly.compile(readFileSync(file));
const inst = await WebAssembly.instantiate(mod, wasi.getImportObject());
const code = wasi.start(inst);
if (tmp) rmSync(tmp, { recursive: true });
process.exitCode = code;
