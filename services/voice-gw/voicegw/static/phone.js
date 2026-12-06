// 브라우저 전화기: 마이크 → (16kHz PCM 20ms) → 게이트웨이, 게이트웨이 → (문장별 음성) → 스피커
(() => {
  const $ = (id) => document.getElementById(id);
  const BLOCK_KO = { input: "입력 단계에서 차단", output: "출력 단계에서 차단" };
  const STATE = {
    idle: ["대기", "idle"], connecting: ["연결 중", "thinking"], listening: ["듣는 중", "listening"],
    user: ["말하는 중", "speaking-user"], thinking: ["콜봇이 생각하는 중", "thinking"], speaking: ["콜봇이 말하는 중", "speaking"],
  };

  let ws = null, capCtx = null, playCtx = null, stream = null, node = null;
  let live = false, timerId = null, startedAt = 0, globalNext = 0, botState = "listening";
  const resps = new Map();      // resp -> { sources: [{node,start,dur,done}], audioEnd, stopped, turn }
  const botEls = new Map();     // turn -> 말풍선
  const ttfas = [];
  let barges = 0;

  // 주소로 미리 정하기: ?mode=full&phone=0&barge=0&voice=M1
  const qs = new URLSearchParams(location.search);
  if (qs.get("mode")) $("mode").value = qs.get("mode");
  if (qs.get("voice")) $("voice").value = qs.get("voice");
  if (qs.get("phone") === "0") $("phoneLine").checked = false;
  if (qs.get("barge") === "0") $("bargeIn").checked = false;
  // 운영 대시보드(Streamlit) 안에 끼워 넣을 때: 겹치는 제목·브랜드를 숨긴다
  if (qs.get("embed") === "1") document.body.classList.add("embed");

  const send = (obj) => { if (ws && ws.readyState === 1) ws.send(JSON.stringify(obj)); };
  const fmtS = (ms) => (ms == null ? "–" : (ms / 1000).toFixed(1) + "초");
  const fmtMs = (ms) => (ms == null ? "–" : ms < 1000 ? Math.round(ms) + "ms" : (ms / 1000).toFixed(1) + "초");

  function setState(key) {
    const [label, cls] = STATE[key] || STATE.idle;
    const el = $("state");
    el.textContent = label;
    el.className = "pill " + cls;
  }

  function addMsg(kind, text, chips = []) {
    const log = $("log");
    const empty = log.querySelector(".empty");
    if (empty) empty.remove();
    const el = document.createElement("div");
    el.className = "msg " + kind;
    const body = document.createElement("div");
    body.className = "body";
    body.textContent = text;
    el.appendChild(body);
    if (chips.length) {
      const meta = document.createElement("div");
      meta.className = "meta";
      chips.forEach(([t, c]) => addChip(meta, t, c));
      el.appendChild(meta);
    }
    log.appendChild(el);
    log.scrollTop = log.scrollHeight;
    return el;
  }

  function addChip(container, text, cls) {
    let meta = container.classList.contains("meta") ? container : container.querySelector(".meta");
    if (!meta) {
      meta = document.createElement("div");
      meta.className = "meta";
      container.appendChild(meta);
    }
    const c = document.createElement("span");
    c.className = "chip" + (cls ? " " + cls : "");
    c.textContent = text;
    meta.appendChild(c);
  }

  // ── 재생 ──────────────────────────────────────────────────────────────
  function onAudio(buf) {
    if (!playCtx) return;
    const dv = new DataView(buf);
    const resp = dv.getUint32(0, true), rate = dv.getUint32(8, true);
    const pcm = new Int16Array(buf, 12, (buf.byteLength - 12) >> 1);
    const f = new Float32Array(pcm.length);
    for (let i = 0; i < pcm.length; i++) f[i] = pcm[i] / 32768;
    let r = resps.get(resp);
    if (!r) { r = { sources: [], audioEnd: false, stopped: false }; resps.set(resp, r); }
    if (r.stopped || !pcm.length) return;
    const ab = playCtx.createBuffer(1, f.length, rate);
    ab.copyToChannel(f, 0);
    const s = playCtx.createBufferSource();
    s.buffer = ab;
    s.connect(playCtx.destination);
    const at = Math.max(playCtx.currentTime + 0.02, globalNext);
    const item = { node: s, start: at, dur: ab.duration, done: false };
    s.onended = () => { item.done = true; checkEnded(resp); };
    s.start(at);
    r.sources.push(item);
    globalNext = at + ab.duration;
  }

  function playedMs(r) {
    const now = playCtx.currentTime;
    let ms = 0;
    for (const it of r.sources) ms += Math.max(0, Math.min(now - it.start, it.dur)) * 1000;
    return Math.round(ms);
  }

  function checkEnded(resp) {
    const r = resps.get(resp);
    if (!r || r.stopped || !r.audioEnd) return;
    if (r.sources.every((x) => x.done)) {
      send({ type: "playback_ended", resp, played_ms: playedMs(r) });
      resps.delete(resp);
    }
  }

  function stopPlayback(resp) {
    const r = resps.get(resp);
    const played = r ? playedMs(r) : 0;
    if (r) {
      r.stopped = true;
      r.sources.forEach((it) => { try { it.node.stop(); } catch (e) { /* 이미 끝남 */ } });
      resps.delete(resp);
    }
    globalNext = playCtx ? playCtx.currentTime : 0;
    send({ type: "playback_stopped", resp, played_ms: played });
  }

  // ── 게이트웨이 메시지 ─────────────────────────────────────────────────
  function onJson(m) {
    switch (m.type) {
      case "ready": {
        startedAt = Date.now();
        timerId = setInterval(() => {
          const s = Math.floor((Date.now() - startedAt) / 1000);
          $("timer").textContent = String(Math.floor(s / 60)).padStart(2, "0") + ":" + String(s % 60).padStart(2, "0");
        }, 500);
        $("callId").textContent = "통화 " + (m.call_id || "").slice(0, 8);
        $("info").textContent = `말소리 감지 ${m.vad === "silero" ? "Silero VAD" : "소리 크기 기반"} · 발화 끝 판단 ${m.turn_model ? "Smart Turn" : "침묵 길이"}`
          + ` · 받아쓰기 ${m.stt ? "켜짐" : "없음"} · 음성 합성 ${m.tts ? "켜짐" : "없음(글로만 답함)"}`;
        setState("listening");
        break;
      }
      case "state":
        botState = m.state;
        setState(m.state);
        break;
      case "vad":
        if (m.speaking) setState("user");
        else if (m.discarded) setState(botState === "speaking" ? "speaking" : "listening");
        break;
      case "caller_text": {
        const chips = [["받아쓰기 " + fmtMs(m.stt_ms)]];
        if (m.confidence != null) chips.push(["신뢰도 " + Number(m.confidence).toFixed(2)]);
        if (m.eos_reason === "smart_turn") chips.push(["발화 끝: Smart Turn"]);
        addMsg("user", m.text || "(알아듣지 못함)", chips);
        break;
      }
      case "bot_text": {
        const chips = [];
        if (m.greeting) chips.push(["인사말"]);
        if (m.blocked_by) chips.push([BLOCK_KO[m.blocked_by] || m.blocked_by, "warn"]);
        if (m.transferred) chips.push(["상담원 연결", "warn"]);
        const el = addMsg("bot", m.text, chips);
        el.dataset.full = m.text;
        botEls.set(m.turn, el);
        break;
      }
      case "metrics": {
        const el = botEls.get(m.turn);
        if (m.ttfa_ms != null) {
          ttfas.push(m.ttfa_ms);
          $("kLast").textContent = fmtS(m.ttfa_ms);
          $("kAvg").textContent = fmtS(ttfas.reduce((a, b) => a + b, 0) / ttfas.length);
          if (el) addChip(el, "응답 " + fmtS(m.ttfa_ms), m.ttfa_ms <= 1500 ? "good" : "");
        }
        $("kTurns").textContent = String(m.turn);
        if (el) el.title = `발화 끝 판단 ${m.eos_wait_ms}ms · 받아쓰기 ${m.stt_ms}ms · 콜봇 ${m.bot_ms}ms · 첫 문장 합성 ${m.tts_first_ms ?? "–"}ms`;
        break;
      }
      case "audio_end": {
        const r = resps.get(m.resp);
        if (r) { r.audioEnd = true; checkEnded(m.resp); }
        else send({ type: "playback_ended", resp: m.resp, played_ms: 0 });
        break;
      }
      case "stop_playback":
        stopPlayback(m.resp);
        break;
      case "interrupted": {
        barges += 1;
        $("kBarge").textContent = String(barges);
        const el = botEls.get(m.turn);
        if (el) {
          const full = el.dataset.full || "";
          const heard = m.spoken_text || "";
          const body = el.querySelector(".body");
          body.textContent = "";
          const a = document.createElement("span");
          a.textContent = heard;
          const b = document.createElement("span");
          b.className = "cut";
          b.textContent = full.startsWith(heard) ? full.slice(heard.length) : "";
          body.append(a, b);
          addChip(el, "끼어들기 · " + fmtS(m.heard_ms) + " 들음", "warn");
        }
        break;
      }
      case "error":
        addMsg("sys", "오류: " + m.message);
        break;
      case "ended":
        stop(false);
        addMsg("sys", "통화가 끝났습니다.");
        break;
      default:
        break;
    }
  }

  // ── 걸기·끊기 ─────────────────────────────────────────────────────────
  async function start() {
    setState("connecting");
    try {
      playCtx = new AudioContext();
      try { capCtx = new AudioContext({ sampleRate: 16000 }); } catch (e) { capCtx = new AudioContext(); }
      stream = await navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      });
      await capCtx.audioWorklet.addModule("/static/capture-worklet.js");
      const src = capCtx.createMediaStreamSource(stream);
      node = new AudioWorkletNode(capCtx, "pcm-capture", { processorOptions: { targetRate: 16000 } });
      const mute = capCtx.createGain();
      mute.gain.value = 0;
      src.connect(node);
      node.connect(mute);
      mute.connect(capCtx.destination);
      node.port.onmessage = (e) => {
        if (ws && ws.readyState === 1 && live) ws.send(e.data.pcm);
        $("level").style.width = Math.min(100, Math.round(e.data.rms * 400)) + "%";
      };
    } catch (e) {
      $("info").textContent = "마이크를 쓸 수 없습니다: " + e.message;
      cleanup();
      setState("idle");
      return;
    }
    live = true;
    $("call").classList.add("live");
    $("call").setAttribute("aria-label", "끊기");
    ["mode", "voice", "phoneLine", "bargeIn"].forEach((id) => { $(id).disabled = true; });
    ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
    ws.binaryType = "arraybuffer";
    ws.onopen = () => send({
      type: "start", defense_mode: $("mode").value, phone_line: $("phoneLine").checked,
      barge_in: $("bargeIn").checked, voice: $("voice").value,
    });
    ws.onmessage = (e) => (typeof e.data === "string" ? onJson(JSON.parse(e.data)) : onAudio(e.data));
    ws.onclose = () => { if (live) { stop(false); addMsg("sys", "연결이 끊겼습니다."); } };
  }

  function cleanup() {
    if (stream) stream.getTracks().forEach((t) => t.stop());
    if (capCtx) capCtx.close();
    if (playCtx) playCtx.close();
    stream = capCtx = playCtx = node = null;
    resps.clear();
    globalNext = 0;
  }

  function stop(hangup = true) {
    if (!live) return;
    live = false;
    if (hangup) send({ type: "hangup" });
    if (ws) { try { ws.close(); } catch (e) { /* 무시 */ } }
    ws = null;
    cleanup();
    clearInterval(timerId);
    $("call").classList.remove("live");
    $("call").setAttribute("aria-label", "전화 걸기");
    ["mode", "voice", "phoneLine", "bargeIn"].forEach((id) => { $(id).disabled = false; });
    $("level").style.width = "0%";
    setState("idle");
  }

  $("call").addEventListener("click", () => (live ? stop(true) : start()));
})();
