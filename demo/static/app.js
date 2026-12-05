// tstt live demo client: mic -> AudioWorklet (resample to 16 kHz) -> WebSocket -> server -> partial/final text.
"use strict";
const $ = (id) => document.getElementById(id);
const ui = {
  rec: $("rec"), recLabel: $("rec-label"), model: $("model"), clear: $("clear"), file: $("file"), level: $("level"),
  msg: $("msg"), final: $("final"), partial: $("partial"), placeholder: $("placeholder"), transcript: $("transcript"),
  sModel: $("s-model"), sDecode: $("s-decode"), sLag: $("s-lag"), sRtf: $("s-rtf"), sSegs: $("s-segs"), sAudio: $("s-audio"),
};

// state (also exposed as window.tsttDemo for the automated browser test)
const st = { ws: null, connected: false, recording: false, busy: false, ctx: null, stream: null, node: null,
  sent: 0, sentLog: [], lastFinalSeg: -1, segs: 0, events: [], stoppedResolve: null, flushedResolve: null };
window.tsttDemo = st;

function setMsg(text, isErr = false) {
  ui.msg.textContent = text;
  ui.msg.className = isErr ? "msg err" : "msg";
}
function log(ev) {
  st.events.push(Object.assign({ t: performance.now() }, ev));
  if (st.events.length > 5000) st.events.splice(0, 1000);
}
const shortName = (n) => (n || "").replace(/\.tstt$/, "");
function updateButtons() {
  ui.rec.disabled = !st.connected || st.busy;
  ui.rec.classList.toggle("on", st.recording);
  ui.recLabel.textContent = st.recording ? "Stop" : "Record";
  ui.model.disabled = !st.connected || st.recording || st.busy;
  ui.file.disabled = !st.connected || st.recording || st.busy;
}
function showText() {
  ui.placeholder.style.display = ui.final.textContent || ui.partial.textContent ? "none" : "";
  ui.transcript.scrollTop = ui.transcript.scrollHeight;
}
function appendFinal(text) {
  if (!text.trim()) return;
  ui.final.textContent += (ui.final.textContent ? " " : "") + text.trim();
  st.segs += 1;
  ui.sSegs.textContent = st.segs;
}
// wall-clock time at which stream sample index n was sent (for audio->text lag)
function sentTime(n) {
  const L = st.sentLog;
  let lo = 0, hi = L.length - 1;
  if (hi < 0) return null;
  while (lo < hi) { const mid = (lo + hi) >> 1; if (L[mid][0] >= n) hi = mid; else lo = mid + 1; }
  return L[lo][1];
}

// ------------------------------------------------------------------ WebSocket
function connect() {
  const ws = new WebSocket(`ws://${location.host}/ws`);
  ws.binaryType = "arraybuffer";
  st.ws = ws;
  ws.onopen = () => { st.connected = true; setMsg("Connected. Press Record and talk."); updateButtons(); };
  ws.onclose = () => {
    st.connected = false;
    if (st.recording) teardownAudio();
    st.recording = false; st.busy = false;
    updateButtons();
    setMsg("Lost connection to the demo server. Is demo/run.sh still running? Restart it, then reload this page.", true);
  };
  ws.onmessage = (e) => onServer(JSON.parse(e.data));
}

function onServer(m) {
  log({ type: m.type, seg: m.seg, text: m.text, decode_ms: m.decode_ms, seg_sec: m.seg_sec, audio_end: m.audio_end });
  switch (m.type) {
    case "hello": {
      ui.model.innerHTML = "";
      for (const name of m.models) {
        const o = document.createElement("option");
        o.value = o.textContent = name;
        ui.model.appendChild(o);
      }
      let saved = null;
      try { saved = localStorage.getItem("tstt-model"); } catch (_) {}
      ui.model.value = m.models.includes(saved) ? saved : m.default;
      if (!m.models.length) setMsg("No models/*.tstt files found on the server.", true);
      $("c-interval").textContent = m.config.interval_ms;
      $("c-silence").textContent = m.config.silence_ms;
      $("c-maxseg").textContent = m.config.max_seg_s;
      ui.sModel.textContent = shortName(ui.model.value);
      break;
    }
    case "ready":
      ui.sModel.textContent = shortName(m.model);
      ui.sModel.title = m.info;
      setMsg(`Listening… (${m.model}, loaded in ${m.load_ms} ms)`);
      break;
    case "partial":
      if (m.seg <= st.lastFinalSeg) break; // stale
      ui.partial.textContent = (ui.final.textContent ? " " : "") + m.text;
      showStats(m);
      showText();
      break;
    case "final":
      st.lastFinalSeg = Math.max(st.lastFinalSeg, m.seg);
      appendFinal(m.text);
      ui.partial.textContent = "";
      if (m.source !== "file") showStats(m, true);
      showText();
      break;
    case "stopped":
      st.lastStop = m;
      if (st.stoppedResolve) st.stoppedResolve();
      break;
    case "file_done":
      st.busy = false;
      updateButtons();
      ui.sRtf.textContent = m.rtf.toFixed(4);
      setMsg(`File "${m.name}": ${m.audio_sec} s of audio in ${m.segments} segments, decoded in ${m.decode_ms} ms ` +
             `(RTF ${m.rtf}).`);
      break;
    case "error":
      st.busy = false;
      updateButtons();
      setMsg("Server error: " + m.message, true);
      break;
  }
}

function showStats(m, isFinal = false) {
  if (!isFinal) ui.sDecode.textContent = `${m.decode_ms.toFixed(0)} ms`;
  if (m.seg_sec > 0) ui.sRtf.textContent = (m.decode_ms / 1000 / m.seg_sec).toFixed(4);
  const t = sentTime(m.audio_end);
  if (t !== null && !isFinal) {
    const lag = performance.now() - t;
    ui.sLag.textContent = `${lag.toFixed(0)} ms`;
    log({ type: "lag", ms: lag });
  }
}

// ------------------------------------------------------------------ microphone
function micError(e) {
  const name = e && e.name;
  if (name === "NotAllowedError" || name === "SecurityError")
    return "Microphone access was blocked. Allow it with the icon in the address bar (left of the URL), then press " +
      "Record again. On macOS also check System Settings → Privacy & Security → Microphone for this browser.";
  if (name === "NotFoundError" || name === "OverconstrainedError")
    return "No microphone found. Plug one in (or pick an input in System Settings → Sound) and try again.";
  if (name === "NotReadableError" || name === "AbortError")
    return "The microphone is busy or unavailable (another app may be using it). Close that app and try again.";
  return "Could not start the microphone: " + (e && e.message ? e.message : e);
}

async function startRecording() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    setMsg(`The microphone is only available on a secure page. Open http://127.0.0.1:${location.port}/ ` +
           "(not a network address) in Chrome, Firefox or Safari.", true);
    return;
  }
  st.busy = true; updateButtons();
  let ctx;
  try {
    ctx = new AudioContext(); // native rate; the worklet resamples to 16 kHz
    setMsg("Asking for microphone permission…");
    st.stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true } });
  } catch (e) {
    if (ctx) ctx.close();
    st.busy = false; updateButtons();
    setMsg(micError(e), true);
    return;
  }
  try {
    await ctx.resume();
    await ctx.audioWorklet.addModule("worklet.js");
    const src = ctx.createMediaStreamSource(st.stream);
    const node = new AudioWorkletNode(ctx, "mic-to-16k", { numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [1] });
    st.ctx = ctx; st.node = node; st.sent = 0; st.sentLog = [];
    node.port.onmessage = (e) => {
      const d = e.data;
      if (d.type === "flushed") { if (st.flushedResolve) st.flushedResolve(); return; }
      if (st.ws.readyState !== WebSocket.OPEN) return;
      st.ws.send(d.samples.buffer);
      st.sent += d.samples.length;
      st.sentLog.push([st.sent, performance.now()]);
      if (st.sentLog.length > 20000) st.sentLog.splice(0, 10000);
      ui.sAudio.textContent = (st.sent / 16000).toFixed(1) + " s";
      const db = 20 * Math.log10(d.rms + 1e-9);
      ui.level.style.width = Math.max(0, Math.min(100, (db + 70) * 1.6)) + "%";
    };
    for (const tr of st.stream.getAudioTracks()) tr.onended = () => { if (st.recording) {
      setMsg("The microphone was disconnected.", true); stopRecording(); } };
    st.ws.send(JSON.stringify({ type: "start", model: ui.model.value }));
    src.connect(node);
    node.connect(ctx.destination); // outputs silence; keeps the node pulled by the graph
    st.recording = true;
    log({ type: "rec_start", sampleRate: ctx.sampleRate });
    setMsg(`Recording (mic at ${ctx.sampleRate} Hz → 16 kHz)…`);
  } catch (e) {
    teardownAudio();
    setMsg("Audio setup failed: " + e.message, true);
  }
  st.busy = false; updateButtons();
}

function teardownAudio() {
  if (st.stream) st.stream.getTracks().forEach((t) => t.stop());
  if (st.ctx) st.ctx.close();
  st.stream = st.ctx = st.node = null;
  ui.level.style.width = "0";
}

async function stopRecording() {
  if (!st.recording) return;
  st.recording = false; st.busy = true; updateButtons();
  setMsg("Finishing…");
  if (st.node) { // push the worklet's last partial chunk before telling the server we are done
    await Promise.race([new Promise((r) => { st.flushedResolve = r; st.node.port.postMessage("flush"); }),
      new Promise((r) => setTimeout(r, 500))]);
  }
  teardownAudio();
  if (st.ws.readyState === WebSocket.OPEN) {
    const done = new Promise((r) => { st.stoppedResolve = r; });
    st.ws.send(JSON.stringify({ type: "stop" }));
    await Promise.race([done, new Promise((r) => setTimeout(r, 10000))]);
  }
  log({ type: "rec_stop" });
  st.busy = false; updateButtons();
  const ls = st.lastStop;
  if (ls && ls.audio_sec > 1 && ls.peak_db !== undefined && ls.peak_db < -50)
    setMsg(`No speech detected: the loudest input was ${ls.peak_db} dBFS (very quiet). Check that the right ` +
           "microphone is selected (System Settings → Sound → Input) and that it is not muted.", true);
  else setMsg(`Stopped. ${st.segs} segment(s).`);
}

// ------------------------------------------------------------------ file upload
async function transcribeFile(file) {
  st.busy = true; updateButtons();
  setMsg(`Decoding "${file.name}"…`);
  try {
    const bytes = await file.arrayBuffer();
    const tmp = new AudioContext();
    let buf;
    try { buf = await tmp.decodeAudioData(bytes); } finally { tmp.close(); }
    if (buf.duration > 3600) throw new Error("file is longer than 1 hour");
    // OfflineAudioContext at 16 kHz with 1 channel = browser-quality resampling + downmix to mono
    const off = new OfflineAudioContext(1, Math.max(1, Math.ceil(buf.duration * 16000)), 16000);
    const src = off.createBufferSource();
    src.buffer = buf; src.connect(off.destination); src.start();
    const pcm = (await off.startRendering()).getChannelData(0);
    setMsg(`Transcribing "${file.name}" (${buf.duration.toFixed(1)} s)…`);
    st.ws.send(JSON.stringify({ type: "file", name: file.name, model: ui.model.value }));
    st.ws.send(pcm.buffer.slice(pcm.byteOffset, pcm.byteOffset + pcm.byteLength));
  } catch (e) {
    st.busy = false; updateButtons();
    setMsg(`Could not read "${file.name}": ${e.message || e}. Try a wav, mp3, m4a or ogg file.`, true);
  }
}

// ------------------------------------------------------------------ wiring
ui.rec.onclick = () => (st.recording ? stopRecording() : startRecording());
ui.clear.onclick = () => {
  ui.final.textContent = ui.partial.textContent = "";
  st.segs = 0; ui.sSegs.textContent = "0";
  for (const el of [ui.sDecode, ui.sLag, ui.sRtf]) el.textContent = "–";
  if (st.connected) st.ws.send(JSON.stringify({ type: "reset" }));
  showText();
};
ui.model.onchange = () => {
  ui.sModel.textContent = shortName(ui.model.value);
  try { localStorage.setItem("tstt-model", ui.model.value); } catch (_) {}
};
ui.file.onchange = () => { const f = ui.file.files[0]; ui.file.value = ""; if (f) transcribeFile(f); };
document.addEventListener("keydown", (e) => {
  if (e.code === "Space" && e.target === document.body && !ui.rec.disabled) { e.preventDefault(); ui.rec.click(); }
});
connect();
updateButtons();
