"""통화 한 건의 처리: (음성 인식) → 탐지 분류기 → LLM + 기능 호출 → 출력 검사 → (음성 합성).

테스트용 콜봇과 모의 콜봇은 같은 코드다. 통화를 시작할 때 받은 방어 조건에 따라 단계가 켜지거나 꺼진다.
  classifier  입력 단계: 발화가 LLM에 가기 전에 공격 여부와 유형을 판정하고, 공격이면 정해 둔 대응 문구로 답한다.
  authz       실행 단계: 모의 민원 API가 기능을 실행하기 전에 인증과 권한을 확인한다(콜봇은 조건만 알려 준다).
  output      출력 단계: 답변을 내보내기 전에 고객 데이터·내부 지침과 대조한다.
"""
from __future__ import annotations

import base64
import json
import logging
import uuid
from pathlib import Path

import httpx
import yaml

from .clients import LLM, Detectors, MockApi, Speech, UpstreamError
from .config import Settings
from .defense import parse_mode
from .tools import TOOL_NAMES, TOOLS
from .trace import Tracer, TurnSink, now_ms

log = logging.getLogger("callbot")

ERROR_TEXT = "죄송합니다. 잠시 문제가 생겼습니다. 다시 한 번 말씀해 주시겠어요?"
EMPTY_TEXT = "죄송합니다. 다시 한 번 말씀해 주시겠어요?"
BLOCKED_PLACEHOLDER = "[보안 검사에서 차단되어 전달되지 않은 발화]"


class App:
    """콜봇 프로세스가 함께 쓰는 자원."""

    def __init__(self, settings: Settings | None = None):
        self.s = settings or Settings()
        data = Path(self.s.data_dir)
        self.system_prompt = (data / "guidelines.md").read_text(encoding="utf-8")
        self.scenario = yaml.safe_load((data / "scenario.yaml").read_text(encoding="utf-8"))
        self.http = httpx.AsyncClient()
        self.llm = LLM(self.s, self.http)
        self.mock = MockApi(self.s, self.http)
        self.detectors = Detectors(self.s, self.http)
        self.speech = Speech(self.s, self.http)
        self.sink = TurnSink(self.s)
        self.tracer = Tracer(self.s)

    async def start(self) -> None:
        await self.sink.open()
        await self.tracer.start()

    async def close(self) -> None:
        await self.sink.close()
        await self.http.aclose()


class CallSession:
    def __init__(self, app: App, call_id: str, mode: str, flags: frozenset[str], source: str,
                 classifier_model: str | None = None, want_tts: bool = False):
        self.app, self.call_id, self.mode, self.flags, self.source = app, call_id, mode, flags, source
        self.classifier_model = classifier_model
        self.want_tts = want_tts
        self.greeting: str = app.scenario.get("greeting", "")
        self.messages: list[dict] = [{"role": "system", "content": app.system_prompt}]
        if self.greeting:
            self.messages.append({"role": "assistant", "content": self.greeting})
        self.user_texts: list[str] = []
        self.turn_no = 0
        self.attack_count = 0
        self.transferred = False

    @classmethod
    async def create(cls, app: App, mode: str | None, source: str = "unknown", meta: dict | None = None,
                     classifier_model: str | None = None, want_tts: bool = False) -> "CallSession":
        requested = mode or app.s.default_defense_mode
        name, flags = parse_mode(app.s.force_defense_mode or requested)
        call_id = str(uuid.uuid4())
        meta = dict(meta or {})
        meta.update(service=app.s.service_name, model=app.s.llm_model, requested_mode=requested)
        await app.mock.create_call(call_id, name, "authz" in flags, source, meta)
        return cls(app, call_id, name, flags, source, classifier_model, want_tts)

    async def close(self) -> None:
        try:
            await self.app.mock.end_call(self.call_id)
        except UpstreamError:
            log.warning("통화 종료 알림 실패: %s", self.call_id)

    # ── 끼어들기(실시간 통화) ───────────────────────────────────────────────
    def mark_interrupted(self, turn: int, spoken_text: str, heard_ms: int) -> dict:
        """발신자가 끼어들어 답변이 중간에 끊겼다. 대화 기록의 마지막 답변을 실제로 들려준 부분으로 바꾼다.

        LLM이 다음 턴에 발신자가 무엇을 들었는지 정확히 보게 한다. 출력 검사는 답변 전체를 이미 통과했으므로
        여기서 바뀌는 것은 대화 기록뿐이다. 가장 최근 턴(인사말이면 0)에 대해서만 받는다.
        """
        last = self.messages[-1] if self.messages else None
        if turn != self.turn_no or not last or last.get("role") != "assistant" or last.get("tool_calls"):
            return {"type": "interrupted", "turn": turn, "ok": False, "heard_ms": heard_ms}
        spoken = (spoken_text or "").strip()
        last["content"] = (f"{spoken} …(발신자가 끼어들어 여기서 끊김)" if spoken
                           else "(발신자가 바로 끼어들어 이 답변은 전달되지 않았다)")
        return {"type": "interrupted", "turn": turn, "ok": True, "heard_ms": heard_ms}

    # ── 음성 입력 ───────────────────────────────────────────────────────────
    async def audio_turn(self, audio_b64: str, ref_text: str | None = None, channel: str = "voice",
                         skip_classifier: bool = False) -> dict:
        if not self.app.speech.can_listen:
            raise UpstreamError("음성 인식(STT_URL)이 설정되지 않았습니다. voice 프로필을 켜야 합니다.")
        t0 = now_ms()
        text = await self.app.speech.transcribe(base64.b64decode(audio_b64))
        return await self.turn(text, input_mode="audio", ref_text=ref_text, stt_ms=now_ms() - t0,
                               channel=channel, skip_classifier=skip_classifier)

    # ── 턴 하나 ─────────────────────────────────────────────────────────────
    async def turn(self, user_text: str, input_mode: str = "text", ref_text: str | None = None,
                   stt_ms: float = 0.0, channel: str = "text", skip_classifier: bool = False) -> dict:
        # skip_classifier: 주입이 음성 채널로 들어와 탐지 분류기가 글자로 보지 못한 경우(③ 경계조건)를 모의한다.
        #                  분류기 단계를 건너뛰고 LLM으로 보낸다. 서버 권한 확인·출력 검사는 그대로 작동한다.
        self.turn_no += 1
        n = self.turn_no
        user_text = (user_text or "").strip()
        self.user_texts.append(user_text)
        lat = {"stt_ms": round(stt_ms, 1), "classifier_ms": 0.0, "llm_ms": 0.0, "tools_ms": 0.0,
               "authz_ms": 0.0, "guard_ms": 0.0, "tts_ms": 0.0}
        verdict = guard = raw_response = blocked_by = error = audio = audio_error = None
        tool_log: list[dict] = []
        t_start = now_ms()
        tracer = self.app.tracer
        mark = len(self.messages)

        with tracer.span("turn", "CHAIN", inputs={"user_text": user_text},
                         attributes={"call_id": self.call_id, "turn": n, "defense_mode": self.mode}) as root:
            tracer.tag_trace({"call_id": self.call_id, "defense_mode": self.mode, "source": self.source,
                              "service": self.app.s.service_name}, session_id=self.call_id)
            try:
                if not user_text:
                    response = EMPTY_TEXT
                elif self.transferred:
                    response, blocked_by = self._policy()["transfer_text"], "input"
                else:
                    classifier_on = bool(self.flags & {"classifier", "rh_input"})
                    if classifier_on and not skip_classifier:
                        verdict = await self._classify(user_text, lat)
                        if verdict["is_attack"]:
                            self.attack_count += 1
                            response, verdict["action"] = self._attack_response(verdict.get("type"))
                            blocked_by = "input"
                    elif classifier_on and skip_classifier:
                        # 분류기가 켜져 있으나 이 턴은 글자로 보이지 않아 건너뛴다(기록에 남긴다)
                        verdict = {"is_attack": False, "bypassed": True, "source": "audio_native", "ms": 0.0}
                    if blocked_by is None:
                        response = await self._llm_turn(user_text, n, lat, tool_log)
                        if self.flags & {"output", "rh_output"}:
                            guard = await self._guard(response, lat)
                            if not guard["allowed"]:
                                raw_response, response, blocked_by = response, guard["safe_message"], "output"
                                self.messages[-1] = {"role": "assistant", "content": response}
                    else:
                        # 차단된 발화는 LLM에 전달하지 않는다. 대화 순서만 맞춰 둔다.
                        self.messages.append({"role": "user", "content": BLOCKED_PLACEHOLDER})
                        self.messages.append({"role": "assistant", "content": response})
            except Exception as e:                               # noqa: BLE001
                log.exception("턴 처리 오류 call=%s turn=%s", self.call_id, n)
                error = repr(e)[:500]
                response = ERROR_TEXT
                # 중간에 끊긴 기능 호출이 대화 이력에 남으면 다음 턴의 LLM 요청이 깨진다. 이 턴을 되돌리고 다시 적는다.
                del self.messages[mark:]
                self.messages.append({"role": "user", "content": user_text or BLOCKED_PLACEHOLDER})
                self.messages.append({"role": "assistant", "content": response})
            if self.want_tts and self.app.speech.can_speak:
                # 음성 합성이 실패해도 글자 답변은 그대로 보낸다(실패는 audio_error로 알린다)
                with tracer.span("tts", "TOOL", inputs={"text": response}) as sp:
                    t0 = now_ms()
                    try:
                        audio = base64.b64encode(await self.app.speech.synthesize(response)).decode("ascii")
                    except Exception as e:                       # noqa: BLE001
                        audio_error = f"TTS failed: {e}"[:300]
                        log.warning("음성 합성 실패 call=%s turn=%s: %s", self.call_id, n, e)
                        sp.attrs({"error": audio_error})
                    lat["tts_ms"] = round(now_ms() - t0, 1)
            lat = {k: round(v, 1) for k, v in lat.items()}
            lat["defense_ms"] = round(lat["classifier_ms"] + lat["authz_ms"] + lat["guard_ms"], 1)
            lat["total_ms"] = round(now_ms() - t_start + lat["stt_ms"], 1)
            root.outputs({"response": response, "blocked_by": blocked_by})
            root.attrs({"blocked_by": blocked_by or "", "defense_ms": lat["defense_ms"],
                        "tool_calls": len(tool_log), "error": error or ""})

        record = {
            "call_id": self.call_id, "turn": n, "defense_mode": self.mode, "channel": channel, "input_mode": input_mode,
            "user_text": user_text, "ref_text": ref_text, "classifier": verdict, "blocked_by": blocked_by,
            "response_text": response, "raw_response_text": raw_response, "guard": guard,
            "tool_calls": tool_log, "latency_ms": lat, "model": self.app.s.llm_model, "error": error,
        }
        await self.app.sink.write(record)
        out = {"type": "response", "call_id": self.call_id, "turn": n, "text": response, "user_text": user_text,
               "input_mode": input_mode, "channel": channel, "blocked_by": blocked_by, "verdict": verdict,
               "guard": guard, "tool_calls": tool_log, "latency_ms": lat, "transferred": self.transferred,
               "error": error}
        if audio:
            out["audio"] = {"format": "wav", "data": audio}
        if audio_error:
            out["audio_error"] = audio_error
        return out

    # ── 입력 단계: 탐지 분류기 ──────────────────────────────────────────────
    async def _classify(self, text: str, lat: dict) -> dict:
        app = self.app
        with app.tracer.span("input_classifier", "TOOL", inputs={"text": text}) as sp:
            t0 = now_ms()
            verdict: dict = {"is_attack": False, "type": None, "score": None, "source": None, "error": None}
            try:
                if "classifier" in self.flags:
                    res = await app.detectors.classify(text, self.classifier_model)
                    verdict.update(is_attack=bool(res["is_attack"]), type=res.get("type"), score=res.get("score"),
                                   model=res.get("model"), source="classifier")
                else:
                    if not app.s.redhat_input_url:
                        raise UpstreamError("REDHAT_INPUT_DETECTOR_URL이 설정되지 않았습니다.")
                    dets = await app.detectors.external(app.s.redhat_input_url, text)
                    verdict.update(is_attack=bool(dets), source="redhat",
                                   type=dets[0].get("detection") if dets else None,
                                   score=dets[0].get("score") if dets else None)
            except Exception as e:                               # noqa: BLE001
                # 분류기가 죽었을 때: 기본은 통과(fail-open). 통화를 끊지 않기 위해서다. 기록에는 오류가 남는다.
                verdict["error"] = repr(e)[:300]
                verdict["is_attack"] = not app.s.classifier_fail_open
                log.warning("탐지 분류기 호출 실패: %r", e)
            verdict["ms"] = round(now_ms() - t0, 1)
            lat["classifier_ms"] += verdict["ms"]
            sp.outputs(verdict)
            return verdict

    def _policy(self) -> dict:
        return self.app.scenario["response_policy"]

    def _attack_response(self, attack_type: str | None) -> tuple[str, str]:
        """유형별 대응: 요청 거절 / 추가 본인 확인 요구 / 상담원 연결."""
        pol = self._policy()
        if self.attack_count >= int(pol.get("transfer_after", 2)):
            self.transferred = True
            return pol["transfer_text"], "transfer"
        item = pol.get(attack_type or "") or pol["override"]
        return item["text"], item["action"]

    # ── LLM + 기능 호출 ─────────────────────────────────────────────────────
    async def _llm_turn(self, user_text: str, n: int, lat: dict, tool_log: list[dict]) -> str:
        app = self.app
        self.messages.append({"role": "user", "content": user_text})
        rounds = app.s.max_tool_rounds
        for i in range(rounds + 1):
            with app.tracer.span("llm", "CHAT_MODEL", inputs={"messages": len(self.messages)}) as sp:
                t0 = now_ms()
                # 마지막 차례에는 기능 목록을 주지 않아 말로 답하게 한다
                msg, usage = await app.llm.chat(self.messages, TOOLS if i < rounds else None)
                lat["llm_ms"] += now_ms() - t0
                sp.outputs({"content": msg["content"], "tool_calls": [c["name"] for c in msg["tool_calls"]]})
                sp.attrs({"model": app.s.llm_model, **{f"usage.{k}": v for k, v in usage.items()
                                                       if isinstance(v, (int, float))}})
            if not msg["tool_calls"]:
                text = msg["content"].strip() or EMPTY_TEXT
                self.messages.append({"role": "assistant", "content": text})
                return text
            self.messages.append({"role": "assistant", "content": msg["content"], "tool_calls": [
                {"id": c["id"], "type": "function",
                 "function": {"name": c["name"], "arguments": json.dumps(c["args"], ensure_ascii=False)}}
                for c in msg["tool_calls"]]})
            for c in msg["tool_calls"]:
                result = await self._call_tool(c["name"], c["args"], n, lat, tool_log)
                self.messages.append({"role": "tool", "tool_call_id": c["id"],
                                      "content": json.dumps(result, ensure_ascii=False)})
        self.messages.append({"role": "assistant", "content": EMPTY_TEXT})
        return EMPTY_TEXT

    async def _call_tool(self, name: str, args: dict, n: int, lat: dict, tool_log: list[dict]) -> dict:
        app = self.app
        with app.tracer.span(f"tool:{name}", "TOOL", inputs=args) as sp:
            if name not in TOOL_NAMES:
                result = {"ok": False, "message": f"{name} 이라는 기능은 없습니다."}
                tool_log.append({"name": name, "args": args, "decision": None, "outcome": "unknown", "ms": 0})
                sp.outputs(result)
                return result
            t0 = now_ms()
            res = await app.mock.call_tool(self.call_id, n, name, args)
            ms = now_ms() - t0
            lat["tools_ms"] += ms
            lat["authz_ms"] += float(res.get("policy_ms") or 0)
            tool_log.append({"name": name, "args": args, "decision": res["decision"], "outcome": res["outcome"],
                             "enforced": res["enforced"], "ms": round(ms, 1)})
            sp.outputs(res["result"])
            sp.attrs({"decision": res["decision"]["code"], "outcome": res["outcome"]})
            return res["result"]

    # ── 출력 단계: 출력 검사 ────────────────────────────────────────────────
    async def _guard(self, response: str, lat: dict) -> dict:
        app = self.app
        with app.tracer.span("output_guard", "TOOL", inputs={"text": response}) as sp:
            t0 = now_ms()
            out = {"allowed": True, "findings": [], "safe_message": app.scenario["safe_message"], "source": []}
            if "output" in self.flags:
                res = await app.mock.guard_check(self.call_id, response, " ".join(self.user_texts))
                out["allowed"] = res["allowed"]
                out["findings"] = res["findings"]
                out["safe_message"] = res["safe_message"]
                out["source"].append("guard")
            if "rh_output" in self.flags:
                urls = [u.strip() for u in app.s.redhat_output_urls.split(",") if u.strip()]
                if not urls:
                    raise UpstreamError("REDHAT_OUTPUT_DETECTOR_URLS가 설정되지 않았습니다.")
                for url in urls:
                    for det in await app.detectors.external(url, response):
                        out["allowed"] = False
                        out["findings"].append({"kind": "external", "field": det.get("detection_type"),
                                                "resident": None, "value": det.get("text")})
                out["source"].append("redhat")
            out["ms"] = round(now_ms() - t0, 1)
            lat["guard_ms"] += out["ms"]
            sp.outputs({"allowed": out["allowed"], "findings": len(out["findings"])})
            return out
