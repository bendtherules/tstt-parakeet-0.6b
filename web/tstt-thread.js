// A thread of the tstt -mt WASM build (wasi-threads), for web/tstt-wasm.js. Runs in a module Web Worker started by
// the page (engine.js), connected to the engine worker by a MessagePort, or in a Node worker_threads Worker
// (web/tests/wasm_lib_run.mjs). The page starts thread workers rather than the engine worker because WebKit blocks
// module imports in nested workers on a cross-origin isolated page (COEP), and the service worker that adds the
// headers does not see those requests.
//   page -> {type:"port", port}               from now on, talk to the engine worker over this port
//   engine -> {type:"init", module, memory}   instantiate the module on the shared memory   -> {type:"ready"}
//   engine -> {type:"start", tid, arg}        run wasi_thread_start(tid, arg) until the thread exits -> {type:"exit"}
//   engine -> {type:"close"}                  end this worker
// A thread never spawns threads (tstt's pool is created by the engine's thread only).
//
// No imports: in WebKit a module import from this worker is blocked on a page that is cross-origin isolated through
// the service worker (the import does not get the service worker's COEP header), so the few WASI calls a thread can
// make are implemented here (the engine thread uses the full shim in tstt-wasm.js).

let post, inst = null, memory = null;

function threadImports(mod) {
  const ENOSYS = 52, td = new TextDecoder();
  let line = "";
  const wasi = {
    fd_write: (fd, iovs, n, nwritten) => { // stderr/stdout -> the engine's log (error messages only)
      const d = new DataView(memory.buffer);
      let len = 0;
      for (let i = 0; i < n; i++) {
        const p = d.getUint32(iovs + 8 * i, true), l = d.getUint32(iovs + 8 * i + 4, true);
        line += td.decode(new Uint8Array(memory.buffer, p, l).slice());
        len += l;
      }
      let k;
      while ((k = line.indexOf("\n")) >= 0) { post({ type: "log", text: line.slice(0, k) }); line = line.slice(k + 1); }
      d.setUint32(nwritten, len, true);
      return 0;
    },
    clock_time_get: (id, prec, out) => {
      new DataView(memory.buffer).setBigUint64(out, BigInt(Math.round(performance.now() * 1e6)), true);
      return 0;
    },
    sched_yield: () => 0,
    proc_exit: (code) => { throw new Error(`tstt wasm thread: proc_exit(${code})`); },
  };
  const imports = { env: { memory }, wasi: { "thread-spawn": () => -6 } };
  for (const imp of WebAssembly.Module.imports(mod)) {
    if (imp.kind !== "function" || (imp.module === "wasi" && imp.name === "thread-spawn")) continue;
    (imports[imp.module] ||= {})[imp.name] = wasi[imp.name] || (() => ENOSYS);
  }
  return imports;
}


function onMessage(m) {
  try {
    if (m.type === "port") {
      post = (x) => m.port.postMessage(x);
      m.port.onmessage = (e) => onMessage(e.data);
    } else if (m.type === "init") {
      memory = m.memory;
      inst = new WebAssembly.Instance(m.module, threadImports(m.module));
      post({ type: "ready" });
    } else if (m.type === "start") {
      inst.exports.wasi_thread_start(m.tid, m.arg);
      post({ type: "exit", tid: m.tid });
    } else if (m.type === "close") self.close();
  } catch (e) {
    post({ type: "error", message: String((e && e.stack) || e) });
  }
}

if (typeof WorkerGlobalScope !== "undefined") {
  post = (m) => self.postMessage(m);
  self.onmessage = (e) => onMessage(e.data);
} else {
  const { parentPort } = await import("node:worker_threads");
  post = (m) => parentPort.postMessage(m);
  parentPort.on("message", (m) => onMessage(m));
}
