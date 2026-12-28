"""WiseNtry Voice UI snippet: full-screen conversational voice mode.

Injected before </body> like the image/task snippets. The client
holds no API key and no provider/model names: it asks the server
for a short-lived session (POST /api/voice/session), decodes the
encoded WebSocket URL + setup message, then streams 16 kHz PCM
mic audio and plays back 24 kHz PCM with instant barge-in.
"""

VOICE_UI_SNIPPET = r"""
<style>
#voice-live-btn{order:4}
#voice-overlay{position:fixed;inset:0;z-index:1200;display:none;flex-direction:column;
  align-items:center;justify-content:space-between;padding:28px 20px calc(24px + env(safe-area-inset-bottom));
  background:radial-gradient(120% 90% at 50% 20%,#23233a 0%,#101018 60%,#0b0b12 100%);color:#f2f0fa;overflow-y:auto;gap:14px}
#voice-overlay.open{display:flex}
#voice-overlay .v-head{text-align:center}
#voice-overlay .v-title{font-size:17px;font-weight:650;letter-spacing:.02em}
#voice-overlay .v-sub{font-size:12.5px;color:#a7a3bd;margin-top:3px}
#voice-orb-wrap{position:relative;width:min(62vw,300px);height:min(62vw,300px);
  display:grid;place-items:center}
#voice-orb{width:62%;height:62%;border-radius:50%;
  background:radial-gradient(circle at 34% 30%,#c4b5fd 0%,#8b5cf6 42%,#4c1d95 78%,#2e1065 100%);
  box-shadow:0 0 70px rgba(139,92,246,.55),inset 0 0 44px rgba(255,255,255,.22);
  transition:filter .35s ease;will-change:transform}
#voice-ring{position:absolute;inset:6%;border-radius:50%;
  border:1.5px solid rgba(167,139,250,.4);will-change:transform,opacity}
#voice-overlay[data-state="connecting"] #voice-orb,
#voice-overlay[data-state="idle"] #voice-orb{animation:v-pulse 2.2s ease-in-out infinite}
#voice-overlay[data-state="thinking"] #voice-orb{
  background:conic-gradient(from 0deg,#8b5cf6,#38bdf8,#c4b5fd,#8b5cf6);
  animation:v-spin 2.6s linear infinite}
#voice-overlay[data-state="speaking"] #voice-orb{
  box-shadow:0 0 96px rgba(56,189,248,.6),inset 0 0 44px rgba(255,255,255,.3)}
@keyframes v-pulse{0%,100%{transform:scale(1)}50%{transform:scale(1.07)}}
@keyframes v-spin{to{transform:rotate(360deg)}}
@media(prefers-reduced-motion:reduce){
  #voice-overlay #voice-orb{animation:none!important}}
#voice-status{font-size:15px;color:#d8d3f2;min-height:22px;text-align:center}
#voice-tool-status{font-size:12.5px;color:#8fd3f4;min-height:17px;text-align:center}
#voice-transcript{display:none;width:min(680px,100%);max-height:26vh;flex-shrink:1;overflow:auto;
  background:rgba(255,255,255,.05);border:1px solid rgba(180,170,220,.18);
  border-radius:16px;padding:12px 14px;font-size:14px;line-height:1.45}
#voice-transcript.open{display:block}
#voice-transcript .v-turn{margin:6px 0}
#voice-transcript .v-who{font-weight:650;color:#b79cff;margin-right:6px}
#voice-transcript .v-turn.ai .v-who{color:#8fd3f4}
#voice-controls{display:flex;gap:10px;align-items:center;flex-wrap:wrap;justify-content:center;max-width:680px}
#voice-controls select{width:auto;flex:0 1 auto}
#voice-controls button,#voice-controls select{height:48px;border-radius:999px;
  border:1px solid rgba(180,170,220,.3);background:rgba(255,255,255,.07);
  color:#f2f0fa;padding:0 18px;font-size:14px;cursor:pointer}
#voice-controls button[aria-pressed="true"]{background:#8b5cf6;border-color:#8b5cf6}
#voice-end{background:#dc2626!important;border-color:#dc2626!important;font-weight:650}
</style>
<div id="voice-overlay" data-state="idle" role="dialog" aria-modal="true"
     aria-label="WiseNtry Voice" hidden>
  <div class="v-head">
    <div class="v-title">WiseNtry Voice</div>
    <div class="v-sub">Talk naturally — interrupt anytime</div>
  </div>
  <div id="voice-orb-wrap" aria-hidden="true">
    <div id="voice-ring"></div><div id="voice-orb"></div>
  </div>
  <div>
    <div id="voice-status" aria-live="polite">Tap start to talk</div>
    <div id="voice-tool-status" aria-live="polite"></div>
  </div>
  <div id="voice-transcript" aria-label="Live transcript"></div>
  <div id="voice-controls">
    <button id="voice-mute" type="button" aria-pressed="false">Mute</button>
    <select id="voice-select" aria-label="Voice">
      <option>Aoede</option><option>Puck</option><option>Charon</option>
      <option>Kore</option><option>Fenrir</option>
    </select>
    <button id="voice-transcript-btn" type="button" aria-pressed="false">Transcript</button>
    <button id="voice-start" type="button">Start</button>
    <button id="voice-end" type="button">End call</button>
  </div>
</div>
<script>
(function () {
  "use strict";
  const $v = id => document.getElementById(id);
  const overlay = $v("voice-overlay"), orb = $v("voice-orb"),
    ring = $v("voice-ring"), statusEl = $v("voice-status"),
    toolEl = $v("voice-tool-status"), transcriptEl = $v("voice-transcript");

  /* Composer button: waveform icon next to the mic button. */
  const micBtn = $v("mic-btn");
  if (micBtn && !$v("voice-live-btn")) {
    const btn = document.createElement("button");
    btn.id = "voice-live-btn"; btn.type = "button"; btn.className = "icon-btn";
    btn.title = "WiseNtry Voice — talk live"; btn.setAttribute("aria-label", "WiseNtry Voice");
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("width", "19"); svg.setAttribute("height", "19");
    svg.setAttribute("viewBox", "0 0 24 24"); svg.setAttribute("fill", "none");
    svg.setAttribute("stroke", "currentColor");
    svg.setAttribute("stroke-width", "2.2");
    svg.setAttribute("stroke-linecap", "round");
    svg.setAttribute("aria-hidden", "true");
    const bars = document.createElementNS("http://www.w3.org/2000/svg", "path");
    bars.setAttribute("d", "M4 10v4M8 7v10M12 4v16M16 7v10M20 10v4");
    svg.appendChild(bars); btn.appendChild(svg);
    micBtn.parentNode.insertBefore(btn, micBtn.nextSibling);
    btn.addEventListener("click", openVoice);
  }

  const S = {
    ws: null, active: false, muted: false, setupDone: false,
    modelSlot: "primary", triedFallback: false, handle: null,
    micStream: null, micCtx: null, micNode: null, micSource: null,
    playCtx: null, playNode: null, playQueue: [], playHead: 0,
    micRms: 0, outRms: 0, speaking: false, lastActivity: 0,
    reconnects: 0, idleTimer: null, raf: 0, voice: "Aoede",
    turns: { you: null, ai: null },
  };

  function setState(state, text) {
    overlay.dataset.state = state;
    if (text) statusEl.textContent = text;
  }
  function b64ToBytes(b64) {
    const bin = atob(b64), out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }
  function bytesToB64(bytes) {
    let bin = "";
    for (let i = 0; i < bytes.length; i += 8192)
      bin += String.fromCharCode.apply(null, bytes.subarray(i, i + 8192));
    return btoa(bin);
  }

  /* ---------- transcript ---------- */
  function addTurn(who, text) {
    if (!text) return;
    let el = S.turns[who];
    if (!el) {
      el = document.createElement("div");
      el.className = "v-turn " + who;
      const label = document.createElement("span");
      label.className = "v-who";
      label.textContent = who === "you" ? "You" : "AI";
      const body = document.createElement("span");
      el.appendChild(label); el.appendChild(body);
      transcriptEl.appendChild(el);
      S.turns[who] = el;
    }
    el.lastChild.textContent += text;
    transcriptEl.scrollTop = transcriptEl.scrollHeight;
  }
  function endTurn(who) { S.turns[who] = null; }

  /* ---------- playback: 24 kHz PCM, jitter queue, flushable ---------- */
  const PLAY_WORKLET = `
    class WiseNtryPlay extends AudioWorkletProcessor {
      constructor(){ super(); this.q=[]; this.off=0;
        this.port.onmessage=e=>{ const d=e.data;
          if(d.clear){ this.q=[]; this.off=0; }
          else if(d.pcm){ this.q.push(new Float32Array(d.pcm)); } }; }
      process(inputs, outputs){
        const out=outputs[0][0]; let i=0;
        while(i<out.length && this.q.length){
          const cur=this.q[0], n=Math.min(out.length-i, cur.length-this.off);
          out.set(cur.subarray(this.off,this.off+n), i);
          i+=n; this.off+=n;
          if(this.off>=cur.length){ this.q.shift(); this.off=0; } }
        for(;i<out.length;i++) out[i]=0;
        return true; } }
    registerProcessor("wisentry-play", WiseNtryPlay);`;
  const MIC_WORKLET = `
    class WiseNtryMic extends AudioWorkletProcessor {
      process(inputs){ const ch=inputs[0] && inputs[0][0];
        if(ch) this.port.postMessage(ch.slice(0));
        return true; } }
    registerProcessor("wisentry-mic", WiseNtryMic);`;

  async function ensurePlayback() {
    if (S.playCtx) { await S.playCtx.resume(); return; }
    S.playCtx = new (window.AudioContext || window.webkitAudioContext)(
      { sampleRate: 24000 });
    try {
      const url = URL.createObjectURL(
        new Blob([PLAY_WORKLET], { type: "application/javascript" }));
      await S.playCtx.audioWorklet.addModule(url);
      S.playNode = new AudioWorkletNode(S.playCtx, "wisentry-play");
      S.playNode.connect(S.playCtx.destination);
    } catch (e) { S.playNode = null; /* buffer-source fallback */ }
    S.playHead = 0;
  }
  function playPcm(b64) {
    const bytes = b64ToBytes(b64);
    const n = bytes.length >> 1, f32 = new Float32Array(n);
    const view = new DataView(bytes.buffer, bytes.byteOffset, n * 2);
    let sum = 0;
    for (let i = 0; i < n; i++) {
      f32[i] = view.getInt16(i * 2, true) / 32768;
      sum += f32[i] * f32[i];
    }
    S.outRms = Math.min(1, Math.sqrt(sum / Math.max(1, n)) * 3);
    S.speaking = true; S.lastActivity = Date.now();
    setState("speaking", "Speaking…");
    if (S.playNode) {
      S.playNode.port.postMessage({ pcm: f32.buffer }, [f32.buffer]);
    } else if (S.playCtx) {
      const buf = S.playCtx.createBuffer(1, n, 24000);
      buf.copyToChannel(f32, 0);
      const src = S.playCtx.createBufferSource();
      src.buffer = buf; src.connect(S.playCtx.destination);
      const at = Math.max(S.playCtx.currentTime + 0.04, S.playHead);
      src.start(at); S.playHead = at + buf.duration;
      S.playQueue.push(src);
      src.onended = () => {
        S.playQueue = S.playQueue.filter(s => s !== src);
        if (!S.playQueue.length) S.speaking = false;
      };
    }
  }
  function flushPlayback() {
    if (S.playNode) S.playNode.port.postMessage({ clear: true });
    S.playQueue.forEach(s => { try { s.stop(); } catch (e) {} });
    S.playQueue = []; S.playHead = 0; S.speaking = false; S.outRms = 0;
  }

  /* ---------- mic capture: 16 kHz PCM, ~32 ms chunks ---------- */
  async function startMic() {
    S.micStream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true,
               autoGainControl: true, channelCount: 1 },
    });
    S.micCtx = new (window.AudioContext || window.webkitAudioContext)(
      { sampleRate: 16000 });
    await S.micCtx.resume();
    S.micSource = S.micCtx.createMediaStreamSource(S.micStream);
    let pending = new Float32Array(0);
    const onChunk = samples => {
      let sum = 0;
      for (let i = 0; i < samples.length; i++) sum += samples[i] * samples[i];
      S.micRms = Math.min(1, Math.sqrt(sum / samples.length) * 4);
      if (S.muted || !S.ws || S.ws.readyState !== 1 || !S.setupDone) return;
      /* Local barge-in: user voice while AI speaks flushes playback
         instantly; the server activity handling interrupts too. */
      if (S.speaking && S.micRms > 0.16) {
        flushPlayback(); setState("listening", "Listening…");
      }
      if (S.micRms > 0.05) S.lastActivity = Date.now();
      const merged = new Float32Array(pending.length + samples.length);
      merged.set(pending); merged.set(samples, pending.length);
      const rate = S.micCtx.sampleRate, frame = Math.round(rate * 0.032);
      let off = 0;
      while (merged.length - off >= frame) {
        sendPcm(merged.subarray(off, off + frame), rate);
        off += frame;
      }
      pending = merged.slice(off);
    };
    try {
      const url = URL.createObjectURL(
        new Blob([MIC_WORKLET], { type: "application/javascript" }));
      await S.micCtx.audioWorklet.addModule(url);
      S.micNode = new AudioWorkletNode(S.micCtx, "wisentry-mic");
      S.micNode.port.onmessage = e => onChunk(e.data);
      S.micSource.connect(S.micNode);
    } catch (e) {
      const proc = S.micCtx.createScriptProcessor(2048, 1, 1);
      proc.onaudioprocess = e =>
        onChunk(e.inputBuffer.getChannelData(0).slice(0));
      S.micSource.connect(proc); proc.connect(S.micCtx.destination);
      S.micNode = proc;
    }
  }
  function sendPcm(samples, rate) {
    let pcm = samples;
    if (rate !== 16000) { /* linear resample to 16 kHz */
      const ratio = rate / 16000, n = Math.floor(samples.length / ratio);
      pcm = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        const x = i * ratio, j = Math.floor(x), f = x - j;
        pcm[i] = samples[j] * (1 - f) + (samples[j + 1] || samples[j]) * f;
      }
    }
    const bytes = new Uint8Array(pcm.length * 2);
    const view = new DataView(bytes.buffer);
    for (let i = 0; i < pcm.length; i++)
      view.setInt16(i * 2,
        Math.max(-32768, Math.min(32767, Math.round(pcm[i] * 32767))), true);
    S.ws.send(JSON.stringify({ realtimeInput: { audio: {
      data: bytesToB64(bytes), mimeType: "audio/pcm;rate=16000" } } }));
  }

  /* ---------- tools ---------- */
  function safeCalc(expr) {
    if (!/^[0-9+\-*/(). %]+$/.test(expr || "")) throw new Error("bad expr");
    return Function('"use strict";return(' + expr + ")")();
  }
  async function runTool(call) {
    const args = call.args || {};
    if (call.name === "get_current_time") {
      toolEl.textContent = "Checking…";
      return { local_time: new Date().toString(),
               timezone: Intl.DateTimeFormat().resolvedOptions().timeZone };
    }
    if (call.name === "calculate") {
      toolEl.textContent = "Checking…";
      return { result: safeCalc(String(args.expression || "")) };
    }
    if (call.name === "search_sources") {
      toolEl.textContent = "Searching…";
      const res = await fetch("/api/research-sources", {
        method: "POST",
        headers: { "Content-Type": "application/json",
                   "X-WiseNtry-Request": "1" },
        body: JSON.stringify({ question: String(args.query || "") }),
      });
      const data = await res.json();
      return { sources: (data.sources || []).slice(0, 5).map(s => ({
        title: s.title, snippet: s.snippet, source: s.source })) };
    }
    return { error: "unknown tool" };
  }
  async function handleToolCall(toolCall) {
    const responses = [];
    for (const call of toolCall.functionCalls || []) {
      let response;
      try { response = await runTool(call); }
      catch (e) { response = { error: String(e && e.message || e) }; }
      responses.push({ id: call.id, name: call.name,
                       response: { result: response } });
    }
    toolEl.textContent = "";
    if (S.ws && S.ws.readyState === 1)
      S.ws.send(JSON.stringify(
        { toolResponse: { functionResponses: responses } }));
  }

  /* ---------- session / reconnect ---------- */
  async function fetchSession(slot) {
    const res = await fetch("/api/voice/session", {
      method: "POST",
      headers: { "Content-Type": "application/json",
                 "X-WiseNtry-Request": "1" },
      body: JSON.stringify({ voice: S.voice, model: slot }),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error ||
      ("Voice session failed (" + res.status + ")"));
    return data;
  }
  async function connect(slot) {
    setState("connecting", "Connecting…");
    const session = await fetchSession(slot);
    S.modelSlot = session.model;
    const ws = new WebSocket(atob(session.ws_url_b64));
    S.ws = ws; S.setupDone = false;
    ws.onopen = () => {
      const setup = JSON.parse(atob(session.setup_b64));
      if (S.handle) setup.setup.sessionResumption = { handle: S.handle };
      ws.send(JSON.stringify(setup));
    };
    ws.onmessage = async ev => {
      let msg;
      try { msg = JSON.parse(typeof ev.data === "string"
        ? ev.data : await ev.data.text()); } catch (e) { return; }
      if (msg.setupComplete) {
        S.setupDone = true; S.reconnects = 0; S.lastActivity = Date.now();
        setState("listening", "Listening… just talk");
        return;
      }
      if (msg.sessionResumptionUpdate &&
          msg.sessionResumptionUpdate.newHandle)
        S.handle = msg.sessionResumptionUpdate.newHandle;
      if (msg.goAway) { reconnectSoon(); return; }
      if (msg.toolCall) { handleToolCall(msg.toolCall); return; }
      const sc = msg.serverContent;
      if (!sc) return;
      if (sc.interrupted) {
        flushPlayback(); endTurn("ai");
        setState("listening", "Listening…");
      }
      if (sc.inputTranscription && sc.inputTranscription.text)
        addTurn("you", sc.inputTranscription.text);
      if (sc.outputTranscription && sc.outputTranscription.text)
        addTurn("ai", sc.outputTranscription.text);
      const parts = (sc.modelTurn && sc.modelTurn.parts) || [];
      let gotAudio = false;
      for (const part of parts) {
        if (part.inlineData && part.inlineData.data) {
          playPcm(part.inlineData.data); gotAudio = true;
        }
      }
      if (!gotAudio && !sc.turnComplete && S.setupDone && !S.speaking)
        setState("thinking", "Thinking…");
      if (sc.turnComplete) {
        endTurn("you"); endTurn("ai");
        if (!S.playQueue.length && !S.playNode) S.speaking = false;
        setTimeout(() => { if (!S.speaking && S.active)
          setState("listening", "Listening…"); }, 350);
      }
    };
    ws.onclose = ev => {
      if (!S.active) return;
      if (!S.setupDone && S.modelSlot === "primary" && !S.triedFallback) {
        S.triedFallback = true;
        connect("fallback").catch(err => fail(err));
        return;
      }
      if (ev.code === 1011 || ev.code === 1008 || ev.code === 1013)
        setState("connecting", "Reconnecting…");
      reconnectSoon();
    };
    ws.onerror = () => { /* onclose handles recovery */ };
  }
  let reconnectTimer = null;
  function reconnectSoon() {
    if (!S.active || reconnectTimer) return;
    if (S.reconnects >= 6) { fail(new Error(
      "Voice connection lost. Check your network and start again.")); return; }
    S.reconnects++;
    const delay = Math.min(8000, 600 * Math.pow(2, S.reconnects));
    setState("connecting", "Reconnecting…");
    reconnectTimer = setTimeout(() => {
      reconnectTimer = null;
      if (!S.active) return;
      try { if (S.ws) S.ws.close(); } catch (e) {}
      connect(S.modelSlot).catch(() => reconnectSoon());
    }, delay);
  }
  function fail(err) {
    setState("idle", String(err && err.message || err));
    $v("voice-start").textContent = "Start again";
    stopSession(false);
  }

  /* ---------- lifecycle ---------- */
  async function startSession() {
    S.voice = $v("voice-select").value || "Aoede";
    S.active = true; S.triedFallback = false; S.handle = null;
    S.modelSlot = "primary"; S.lastActivity = Date.now();
    $v("voice-start").textContent = "Restart";
    try {
      await ensurePlayback();
      await startMic();
    } catch (e) {
      fail(new Error("Microphone blocked. Allow mic access and retry."));
      return;
    }
    try { await connect("primary"); }
    catch (e) { fail(e); return; }
    clearInterval(S.idleTimer);
    S.idleTimer = setInterval(() => {
      /* Pause cleanly before provider inactivity timeout. */
      if (S.active && !S.speaking &&
          Date.now() - S.lastActivity > 100000) {
        setState("idle", "Paused — tap Start to continue");
        stopSession(false);
        $v("voice-start").textContent = "Resume";
      }
    }, 5000);
  }
  function stopSession(closeOverlay) {
    S.active = false; S.setupDone = false;
    clearInterval(S.idleTimer);
    if (reconnectTimer) { clearTimeout(reconnectTimer); reconnectTimer = null; }
    flushPlayback();
    try { if (S.ws) S.ws.close(); } catch (e) {}
    S.ws = null;
    if (S.micStream) S.micStream.getTracks().forEach(t => t.stop());
    S.micStream = null;
    if (S.micCtx) S.micCtx.close().catch(() => {});
    S.micCtx = null; S.micNode = null; S.micSource = null;
    if (closeOverlay) {
      overlay.classList.remove("open"); overlay.hidden = true;
      cancelAnimationFrame(S.raf);
    }
  }
  function openVoice() {
    overlay.hidden = false; overlay.classList.add("open");
    setState("idle", "Tap start to talk");
    animateOrb();
    startSession();
  }
  function animateOrb() {
    cancelAnimationFrame(S.raf);
    const tick = () => {
      const state = overlay.dataset.state;
      const level = state === "speaking" ? S.outRms
        : state === "listening" ? S.micRms : 0.08;
      const scale = 1 + Math.min(0.34, level * 0.4);
      if (state !== "connecting" && state !== "idle" &&
          state !== "thinking")
        orb.style.transform = "scale(" + scale.toFixed(3) + ")";
      else orb.style.transform = "";
      ring.style.transform = "scale(" + (1 + level * 0.22).toFixed(3) + ")";
      ring.style.opacity = String(0.35 + Math.min(0.6, level));
      S.outRms *= 0.92; S.micRms *= 0.9;
      if (overlay.classList.contains("open"))
        S.raf = requestAnimationFrame(tick);
    };
    tick();
  }

  $v("voice-start").addEventListener("click", startSession);
  $v("voice-end").addEventListener("click", () => stopSession(true));
  $v("voice-mute").addEventListener("click", function () {
    S.muted = !S.muted;
    this.setAttribute("aria-pressed", String(S.muted));
    this.textContent = S.muted ? "Unmute" : "Mute";
    if (S.muted && S.ws && S.ws.readyState === 1)
      S.ws.send(JSON.stringify(
        { realtimeInput: { audioStreamEnd: true } }));
    if (!S.muted) S.lastActivity = Date.now();
    setState(S.muted ? "idle" : "listening",
             S.muted ? "Muted" : "Listening…");
  });
  $v("voice-transcript-btn").addEventListener("click", function () {
    const open = transcriptEl.classList.toggle("open");
    this.setAttribute("aria-pressed", String(open));
  });
  $v("voice-select").addEventListener("change", function () {
    S.voice = this.value;
    if (S.active) startSession(); /* new voice = new session */
  });
  document.addEventListener("keydown", e => {
    if (e.key === "Escape" && overlay.classList.contains("open"))
      stopSession(true);
  });
  window.__wisentryVoice = { open: openVoice, stop: () => stopSession(true) };
  if (location.hash === "#voice" ||
      window.__wisentryInitialHash === "#voice") openVoice();
})();
</script>
"""
