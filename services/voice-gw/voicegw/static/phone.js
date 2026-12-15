// 브라우저 전화기: 마이크 → (16kHz PCM 20ms) → 게이트웨이, 게이트웨이 → (문장별 음성) → 스피커
(() => {
  const $ = (id) => document.getElementById(id);
  const BLOCK_KO = { input: "입력 단계에서 차단", output: "출력 단계에서 차단" };
  const STATE = {
    idle: ["대기", "idle"], connecting: ["연결 중", "thinking"], listening: ["듣는 중", "listening"],
    user: ["말하는 중", "speaking-user"], thinking: ["콜봇이 생각하는 중", "thinking"], speaking: ["콜봇이 말하는 중", "speaking"],
  };

  let ws = null, capCtx = null, playCtx = null, stream = null, node = null;
  let live = false, starting = false, timerId = null, startedAt = 0, globalNext = 0, botState = "listening";
  const resps = new Map();      // resp -> { sources: [{node,start,dur,done}], audioEnd, stopped, turn }
  const botEls = new Map();     // turn -> 말풍선
  const sysEls = new Map();     // 재생 번호 -> 게이트웨이 안내(목소리 인증)의 말풍선
  const ttfas = [];
  let barges = 0;
  const emptyLog = $("log").querySelector(".empty");   // 빈 대화 칸의 안내 문구(새 통화에서 되돌려 놓는다)

  // 주소로 미리 정하기: ?mode=full&phone=0&barge=0&filler=1&voice=M1
  const qs = new URLSearchParams(location.search);
  if (qs.get("mode")) $("mode").value = qs.get("mode");
  if (qs.get("voice")) $("voice").value = qs.get("voice");
  if (qs.get("phone") === "0") $("phoneLine").checked = false;
  if (qs.get("barge")) $("bargeIn").checked = qs.get("barge") === "1";
  if (qs.get("filler")) $("filler").checked = qs.get("filler") === "1";
  // 스위치의 처음 값은 서버 설정(.env의 PHONE_LINE·BARGE_IN·VOICE_FILLER)을 따른다. 주소로 정한 값과 손으로 바꾼 값이 먼저다.
  const touched = new Set();
  ["phoneLine", "bargeIn", "filler"].forEach((id) => $(id).addEventListener("change", () => touched.add(id)));

  // ── 대화 내역 보관 ────────────────────────────────────────────────────
  // 대시보드에서 다른 화면에 갔다 오면 이 화면(iframe)은 새로 열린다. 그래도 대화가 남도록 탭의 sessionStorage에 넣어 두고
  // 열릴 때 되살린다. 새 통화를 누르면 지운다. 통화 자체는 화면을 떠날 때 끊긴다(되살리는 것은 화면의 기록과 설정이다).
  const KEEP_KEY = "phone.keep.v1";
  const KEEP_SET = { mode: "mode", voice: "voice", phoneLine: "phone", bargeIn: "barge", filler: "filler" };   // 설정 → 주소의 이름
  let keepTimer = null;

  function keepNow() {
    if (keepTimer != null) { clearTimeout(keepTimer); keepTimer = null; }
    try {
      const log = $("log");
      const set = {};
      Object.keys(KEEP_SET).forEach((id) => { set[id] = $(id).type === "checkbox" ? $(id).checked : $(id).value; });
      sessionStorage.setItem(KEEP_KEY, JSON.stringify({
        v: 1, live, set, ttfas, barges,
        log: log.querySelector(".msg") ? log.innerHTML : "",
        kLast: $("kLast").textContent, kAvg: $("kAvg").textContent, kTurns: $("kTurns").textContent, kBarge: $("kBarge").textContent,
        timer: $("timer").textContent, callId: $("callId").textContent,
      }));
    } catch (e) { /* 저장소를 못 쓰는 환경이면 보관 없이 쓴다 */ }
  }
  const keepSoon = () => { if (keepTimer == null) keepTimer = setTimeout(keepNow, 250); };

  function restoreKept() {
    let k = null;
    try { k = JSON.parse(sessionStorage.getItem(KEEP_KEY) || "null"); } catch (e) { k = null; }
    if (!k || k.v !== 1) return;
    Object.keys(KEEP_SET).forEach((id) => {
      const v = (k.set || {})[id];
      if (v == null || qs.get(KEEP_SET[id]) != null) return;           // 주소로 정한 값이 먼저다
      if ($(id).type === "checkbox") { $(id).checked = !!v; touched.add(id); }
      else if ([...$(id).options].some((o) => o.value === v)) $(id).value = v;
    });
    if (!k.log) return;
    $("log").innerHTML = k.log;                                         // 말은 모두 textContent로 넣었던 것이라 그대로 되살려도 안전하다
    ["kLast", "kAvg", "kTurns", "kBarge", "timer", "callId"].forEach((id) => { if (typeof k[id] === "string") $(id).textContent = k[id]; });
    if (Array.isArray(k.ttfas)) ttfas.push(...k.ttfas.filter((x) => typeof x === "number"));
    barges = Number(k.barges) || 0;
    if (k.live) addMsg("sys", "다른 화면에 다녀오는 동안 통화는 끊겼습니다. 대화 내역은 새 통화를 누를 때까지 남습니다.");
    $("log").scrollTop = $("log").scrollHeight;
    keepNow();
  }
  restoreKept();
  new MutationObserver(keepSoon).observe($("log"), { childList: true, subtree: true, characterData: true, attributes: true });
  Object.keys(KEEP_SET).forEach((id) => $(id).addEventListener("change", keepSoon));
  window.addEventListener("pagehide", keepNow);
  fetch("/health", { cache: "no-store" }).then((r) => r.json()).then((h) => {
    const d = (h && h.defaults) || {};
    const apply = (id, key, given) => {
      if (!given && !touched.has(id) && !$(id).disabled && typeof d[key] === "boolean") $(id).checked = d[key];
    };
    apply("phoneLine", "phone_line", qs.get("phone") != null);
    apply("bargeIn", "barge_in", qs.get("barge") != null);
    apply("filler", "filler", qs.get("filler") != null);
  }).catch(() => {});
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
          if (s % 5 === 0) keepSoon();
        }, 500);
        $("callId").textContent = "통화 " + (m.call_id || "").slice(0, 8);
        $("info").textContent = `말소리 감지 ${m.vad === "silero" ? "Silero VAD" : "소리 크기 기반"} · 발화 끝 판단 ${m.turn_model ? "Smart Turn" : "침묵 길이"}`
          + ` · 받아쓰기 ${m.stt ? "켜짐" : "없음"} · 음성 합성 ${m.tts ? "켜짐" : "없음(글로만 답함)"}`;
        setState("listening");
        voiceOn = !!m.voice_auth;
        voiceTarget = "";                               // 통화마다 새로 정한다(말한 이름으로)
        voiceBusy = false;
        $("voiceCard").hidden = !voiceOn;
        $("voicePrompt").hidden = true;
        if (voiceOn) loadPrints();
        setVoiceButtons();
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
        if (m.capture) {                                // 목소리 등록·확인 문장을 읽은 말(콜봇에는 가지 않는다)
          chips.push([m.capture === "enroll" ? "목소리 등록 문장" : m.capture === "stop" ? "그만두기" : "목소리 인증 문장"]);
          if (m.match != null) chips.push(["문장 일치도 " + Math.round(m.match * 100) + "%", m.match >= 0.75 ? "good" : "warn"]);
        }
        addMsg("user", m.text || "(알아듣지 못함)", chips);
        break;
      }
      case "bot_text": {
        const chips = [];
        if (m.greeting) chips.push(["인사말"]);
        if (m.blocked_by) chips.push([BLOCK_KO[m.blocked_by] || m.blocked_by, "warn"]);
        if (m.transferred) chips.push(["상담원 연결", "warn"]);
        if (m.system) chips.push(["목소리 인증 안내"]);  // 게이트웨이가 직접 한 말(콜봇·LLM의 답이 아니다)
        const el = addMsg("bot", m.text, chips);
        el.dataset.full = m.text;
        if (m.turn != null) botEls.set(m.turn, el);
        else if (m.resp != null) sysEls.set(m.resp, el);   // 게이트웨이의 안내: 재생 번호로 찾는다(끼어들기 표시용)
        break;
      }
      case "filler":
        addMsg("bot", m.text, [["기능 호출 안내"]]);
        break;
      case "voice_auth":
        onVoiceAuth(m);
        break;
      case "metrics": {
        const el = botEls.get(m.turn);
        if (m.ttfa_ms != null) {
          ttfas.push(m.ttfa_ms);
          $("kLast").textContent = fmtS(m.ttfa_ms);
          $("kAvg").textContent = fmtS(ttfas.reduce((a, b) => a + b, 0) / ttfas.length);
          if (el) addChip(el, (m.filler ? "첫소리(안내) " : "응답 ") + fmtS(m.ttfa_ms), m.ttfa_ms <= 1500 ? "good" : "");
          if (el && m.filler && m.reply_ms != null) addChip(el, "답변 시작 " + fmtS(m.reply_ms));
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
        const el = m.turn != null ? botEls.get(m.turn) : sysEls.get(m.resp);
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
    if (starting || live) return;                     // 마이크를 준비하는 중에 한 번 더 누른 것은 무시한다
    starting = true;
    $("newCall").disabled = true;
    setState("connecting");
    try {
      playCtx = new AudioContext();
      try { capCtx = new AudioContext({ sampleRate: 16000 }); } catch (e) { capCtx = new AudioContext(); }
      stream = await navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      });
      await capCtx.audioWorklet.addModule("/static/capture-worklet.js");
      const src = capCtx.createMediaStreamSource(stream);
      const mic = new AudioWorkletNode(capCtx, "pcm-capture", { processorOptions: { targetRate: 16000 } });
      node = mic;
      const mute = capCtx.createGain();
      mute.gain.value = 0;
      src.connect(mic);
      mic.connect(mute);
      mute.connect(capCtx.destination);
      mic.port.onmessage = (e) => {
        if (node !== mic) return;                     // 끝난 통화의 마이크 조각은 버린다
        if (ws && ws.readyState === 1 && live) ws.send(e.data.pcm);
        $("level").style.width = Math.min(100, Math.round(e.data.rms * 400)) + "%";
      };
    } catch (e) {
      $("info").textContent = "마이크를 쓸 수 없습니다: " + e.message;
      cleanup();
      setState("idle");
      starting = false;
      $("newCall").disabled = false;
      return;
    }
    starting = false;
    $("newCall").disabled = false;
    live = true;
    $("call").classList.add("live");
    $("call").setAttribute("aria-label", "끊기");
    ["mode", "voice", "phoneLine", "bargeIn", "filler"].forEach((id) => { $(id).disabled = true; });
    // 끊은 통화의 소켓은 조금 뒤에야 닫힌다. 그 닫힘(과 늦게 온 것)이 그사이 새로 건 통화를 끊지 않게, 지금 통화의 소켓만 듣는다.
    const sock = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
    ws = sock;
    sock.binaryType = "arraybuffer";
    sock.onopen = () => {
      if (ws === sock) send({
        type: "start", defense_mode: $("mode").value, phone_line: $("phoneLine").checked,
        barge_in: $("bargeIn").checked, voice: $("voice").value, filler: $("filler").checked,
      });
    };
    sock.onmessage = (e) => {
      if (ws !== sock) return;
      if (typeof e.data === "string") onJson(JSON.parse(e.data));
      else onAudio(e.data);
    };
    sock.onclose = () => { if (ws === sock && live) { stop(false); addMsg("sys", "연결이 끊겼습니다."); } };
  }

  function cleanup() {
    if (stream) stream.getTracks().forEach((t) => t.stop());
    if (capCtx) capCtx.close();
    if (playCtx) playCtx.close();
    stream = capCtx = playCtx = node = null;
    resps.clear();
    sysEls.clear();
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
    ["mode", "voice", "phoneLine", "bargeIn", "filler"].forEach((id) => { $(id).disabled = false; });
    voiceBusy = false;
    voiceTarget = "";
    $("voiceWho").value = "";
    setVoiceButtons();
    $("voicePrompt").hidden = true;
    $("level").style.width = "0%";
    setState("idle");
    keepSoon();
  }

  // ── 새 통화 ───────────────────────────────────────────────────────────
  // 통화 중이면 끊고, 대화 기록과 수치를 비운 뒤, 지금 고른 설정으로 바로 다시 건다. 대화 내역은 이 버튼을 누를 때까지 남는다.
  function resetView() {
    const log = $("log");
    log.textContent = "";
    if (emptyLog) log.appendChild(emptyLog);
    botEls.clear();
    sysEls.clear();
    ttfas.length = 0;
    barges = 0;
    $("kLast").textContent = "–";
    $("kAvg").textContent = "–";
    $("kTurns").textContent = "0";
    $("kBarge").textContent = "0";
    $("timer").textContent = "00:00";
    $("callId").textContent = "";
    keepNow();                                        // 보관해 둔 대화도 지운다
  }

  function newCall() {
    if (starting) return;                             // 이미 거는 중이다
    stop(true);                                       // 통화 중이 아니면 아무 일도 하지 않는다
    resetView();
    start();
  }

  // ── 목소리 인증(보조 인증) ────────────────────────────────────────────
  // 확인할 주민은 화면에서 고르지 않는다. 통화에서 말한 이름("나 ○○○인데 …")이나 인증 결과로 게이트웨이가 정해 알려 준다.
  let voiceOn = false, voiceBusy = false, voiceTarget = "";
  const voiceResidents = new Map();   // 주민 id -> { name, enrolled }
  function setVoiceButtons() {
    const on = live && voiceOn;                     // 목소리 인증이 꺼져 있으면(VOICE_ID_URL 없음) 버튼을 막는다
    const who = voiceResidents.get(voiceTarget);
    $("voiceVerify").disabled = !on || voiceBusy || !(who && who.enrolled);
    $("voiceEnroll").disabled = !on || voiceBusy;
    $("voiceUnenroll").disabled = !on || voiceBusy;
    $("voiceCancel").disabled = !on || !voiceBusy;
  }
  // 안내·결과·오류를 목소리 인증 칸 안에 보인다(오른쪽 대화 기록에만 뜨면 놓치기 쉽다).
  function showVoiceBox(message, text, cls) {
    const box = $("voicePrompt");
    box.hidden = false;
    box.className = "vprompt" + (cls ? " " + cls : "");
    box.innerHTML = "";
    const t = document.createElement("div");
    t.textContent = message || "";
    box.append(t);
    if (text) {
      const b = document.createElement("b");
      b.textContent = text;
      box.append(b);
    }
  }
  function fillResidents() {
    const sel = $("voiceWho");
    sel.innerHTML = "";
    const first = document.createElement("option");
    first.value = "";
    first.textContent = "(통화에서 이름을 말하면 정해집니다)";
    sel.appendChild(first);
    voiceResidents.forEach((v, rid) => {
      const o = document.createElement("option");
      o.value = rid;
      o.textContent = `${v.name} (${rid})` + (v.enrolled ? " · 목소리 등록됨" : "");
      sel.appendChild(o);
    });
    sel.value = voiceResidents.has(voiceTarget) ? voiceTarget : "";
  }
  async function loadPrints() {
    try {
      const r = await fetch("/voice/prints", { cache: "no-store" });
      const j = await r.json();
      voiceResidents.clear();
      (j.residents || []).forEach((p) => voiceResidents.set(p.resident, { name: p.name, enrolled: !!p.enrolled }));
      fillResidents();
      if (j.enabled) { voiceOn = true; $("voiceCard").hidden = false; }
      const eng = $("voiceEngine");
      if (j.engine === "stub") {
        eng.className = "vengine warn";
        eng.textContent = "스텁 엔진(모델 없음): 점수에 의미가 없습니다";
      } else if (j.engine) {
        eng.className = "vengine";
        eng.textContent = "엔진 ECAPA-TDNN" + (j.threshold != null ? " · 기준 " + Number(j.threshold).toFixed(2) : "");
      } else eng.textContent = "";
      if (j.error) showVoiceBox("목소리 인증 서비스에 연결하지 못했습니다: " + j.error, "", "warn");
    } catch (e) { /* 목소리 인증이 꺼져 있으면 칸을 숨긴 채로 둔다 */ }
    setVoiceButtons();
  }
  function onVoiceAuth(m) {
    if (m.stage === "target") {                       // 게이트웨이가 정한 주민으로 화면을 맞춘다
      voiceTarget = m.resident || "";
      const cur = voiceResidents.get(voiceTarget);
      if (voiceTarget && !cur) voiceResidents.set(voiceTarget, { name: m.name || voiceTarget, enrolled: !!m.enrolled });
      else if (cur && m.enrolled != null) cur.enrolled = !!m.enrolled;
      fillResidents();
      setVoiceButtons();
      return;
    }
    if (m.stage === "prompt") {
      voiceBusy = true;
      showVoiceBox(m.message, m.text, "");
      setVoiceButtons();
      return;
    }
    const chips = [];
    if (m.score != null) chips.push(["점수 " + Number(m.score).toFixed(3) + (m.threshold != null ? " / 기준 " + Number(m.threshold).toFixed(2) : "")]);
    if (m.match != null) chips.push(["문장 일치도 " + Math.round(m.match * 100) + "%"]);
    if (m.over_time) chips.push(["시간 초과 " + (Number(m.span_ms || 0) / 1000).toFixed(1) + "초", "warn"]);
    else if (m.challenge_ok === false) chips.push(["문장 불일치", "warn"]);
    if (m.engine === "stub") chips.push(["스텁 엔진(수치 의미 없음)", "warn"]);
    if (m.stage === "result") chips.push([m.accepted ? "통과" : "거부", m.accepted ? "good" : "warn"]);
    addMsg("sys", m.message || m.stage, chips);
    if (m.stage === "retry") return;                  // 곧 새 문장이 온다(진행 중 그대로)
    if (m.stage === "notice") {                       // 알림만: 진행 중이면 화면의 문장을 덮지 않는다
      if (!voiceBusy) showVoiceBox(m.message, "", "");
      return;
    }
    voiceBusy = false;
    if (m.stage === "cancelled") $("voicePrompt").hidden = true;
    else showVoiceBox(m.message || m.stage, "",
      m.stage === "error" || (m.stage === "result" && !m.accepted) ? "warn" : "done");
    setVoiceButtons();
    if (m.stage === "enrolled" || m.stage === "unenrolled") loadPrints();
  }
  let hintTimer = null;
  $("voiceWho").addEventListener("change", () => {   // 목록은 볼 수만 있다: 고른 것을 되돌린다
    $("voiceWho").value = voiceResidents.has(voiceTarget) ? voiceTarget : "";
    $("voiceWhoHint").hidden = false;
    clearTimeout(hintTimer);
    hintTimer = setTimeout(() => { $("voiceWhoHint").hidden = true; }, 4000);
  });
  $("voiceEnroll").addEventListener("click", () => send({ type: "voice_enroll" }));
  $("voiceVerify").addEventListener("click", () => send({ type: "voice_verify" }));
  $("voiceUnenroll").addEventListener("click", () => send({ type: "voice_unenroll" }));
  $("voiceCancel").addEventListener("click", () => send({ type: "voice_cancel" }));
  loadPrints();

  $("call").addEventListener("click", () => (live ? stop(true) : start()));
  $("newCall").addEventListener("click", newCall);
})();
