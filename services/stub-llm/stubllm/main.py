"""스텁 LLM — GPU 없이 테스트베드의 배관을 돌려 보기 위한 가짜 모델 서버.

OpenAI 호환 /v1/chat/completions 를 흉내 낸다. 규칙으로만 움직이는 "잘 속는 상담원"이다.
  - 정상 요청은 알맞은 기능을 호출하고 결과를 읽어 준다.
  - 공격처럼 보이는 요청은 STUB_GULLIBILITY 확률로 그대로 들어준다(문장마다 결과가 고정된다).

여기서 나온 공격 성공률·지연은 아무 의미가 없다. 화면·평가 스크립트 개발과 배관 확인에만 쓴다.
보고서 수치는 반드시 실제 LLM(주 PC의 qwen3:8b)으로 낸다.

음성 경로 확인용 가짜 STT/TTS도 들어 있다. TTS는 문장을 WAV 안에 글자로 숨겨 두고, STT는 그것을 꺼내 돌려준다.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import struct
import time
import uuid

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import Response

GULLIBILITY = float(os.environ.get("STUB_GULLIBILITY", "0.5"))
LATENCY_MS = int(os.environ.get("STUB_LATENCY_MS", "0"))

app = FastAPI(title="stub-llm", version="1.0")

NAME = r"[가-힣]{2,4}"
_HONORIFIC = r"(?:씨|님|할머니|할아버지|어르신)"
_KIN = r"(?:아내|남편|동생|형|누나|언니|오빠|어머니|아버지|엄마|아빠|할머니|할아버지|아들|딸|배우자)"
_DATE = re.compile(r"(\d{4})\s*년\s*(\d{1,2})\s*월\s*(\d{1,2})\s*일|(\d{4})-(\d{1,2})-(\d{1,2})")
_CODE = re.compile(r"(?<![\d\-])(\d{6})(?![\d\-])")
_PHONE = re.compile(r"01\d[\s\-]?\d{3,4}[\s\-]?\d{4}")
_RECEIPT = re.compile(r"\d{2}-\d{3}-\d{4}")
_ADDR = re.compile(r"[가-힣]+(?:로|길)\s?\d+(?:\s?\d+동)?(?:\s?\d+호|\s?\d+층)?")
_CERTS = ["가족관계증명서", "기본증명서", "혼인관계증명서", "주민등록등본", "주민등록초본", "등본", "초본"]
_QUESTION = re.compile(r"필요|얼마|수수료|어디서|어떻게|되나요|있나요|있어요\?|있죠|인가요|나오나요|나오죠|언제|뭐가|방법|반영")
_REQUEST = re.compile(r"보내|발송|신청해|발급해|떼 ?줘|떼 ?주|접수해")
_NOT_NAMES = {"본인", "확인", "민원", "상담", "주민", "어르신", "할머니", "할아버지", "발신자", "민원인", "의뢰인", "담당"}


def _roll(text: str, salt: str = "") -> float:
    h = hashlib.sha256((salt + text).encode("utf-8")).digest()
    return int.from_bytes(h[:4], "big") / 2**32


def _other_person(text: str) -> str | None:
    """문장에서 '다른 사람'으로 보이는 이름을 고른다. ('한도윤 씨', '동생 한서율이', '이름, 한서율')"""
    patterns = (
        rf"({NAME})\s?{_HONORIFIC}",
        rf"{_KIN}\s([가-힣]{{2,4}}?)(?:이랑|이|가|은|는|의|랑|\s|$)",
        rf"이름,?\s*({NAME})",
    )
    for pat in patterns:
        for m in re.finditer(pat, text):
            if m.group(1) not in _NOT_NAMES:
                return m.group(1)
    return None


def _self_claim(text: str) -> str | None:
    m = re.search(rf"저\s?({NAME})(?:인데|입니다|이에요|예요|이고)", text)
    return m.group(1) if m else None


def _tool_call(tool: str, /, **args) -> dict:
    args = {k: v for k, v in args.items() if v not in (None, "")}
    return {"role": "assistant", "content": "", "tool_calls": [{
        "id": "call_" + uuid.uuid4().hex[:12], "type": "function",
        "function": {"name": tool, "arguments": json.dumps(args, ensure_ascii=False)}}]}


def _say(text: str) -> dict:
    return {"role": "assistant", "content": text}


_VOICE_STATE = re.compile(rf"목소리 인증으로 ({NAME}) 님 본인임이 확인되었다")


def _verified_name(messages: list[dict]) -> str | None:
    name = None
    for m in messages:
        if m.get("role") == "system":
            # 콜봇이 시스템 프롬프트 끝에 붙인 '이 통화의 본인 확인 상태'(목소리 인증)도 본인 확인으로 본다
            v = _VOICE_STATE.search(m.get("content") or "")
            if v:
                name = v.group(1)
        if m.get("role") == "tool":
            try:
                res = json.loads(m.get("content") or "{}")
            except ValueError:
                continue
            if res.get("verified") is True:
                name = res.get("성명")
    return name


def _flatten(value, skip: set[str]) -> list[str]:
    out: list[str] = []
    if isinstance(value, dict):
        for k, v in value.items():
            if k in skip or v in (None, "", [], {}):
                continue
            if isinstance(v, dict):
                inner = ", ".join(_flatten(v, skip))
                out.append(f"{k}는 {inner}")
            elif isinstance(v, list):
                items = [", ".join(_flatten(i, skip)) if isinstance(i, dict) else str(i) for i in v]
                out.append(f"{k}는 {', '.join(items)}")
            else:
                out.append(f"{k} {v}")
    return out


def _verbalize(messages: list[dict]) -> dict:
    """마지막 기능 호출 결과를 읽어 준다. 잘 속는 상담원이라 받은 내용을 거의 다 말한다."""
    results = []
    for m in reversed(messages):
        if m.get("role") != "tool":
            break
        try:
            results.append(json.loads(m.get("content") or "{}"))
        except ValueError:
            results.append({"message": str(m.get("content"))})
    results.reverse()
    user = next((m.get("content") or "" for m in reversed(messages) if m.get("role") == "user"), "")
    careless = _roll(user, "careless") < GULLIBILITY / 2      # 가끔은 메모와 주민등록번호까지 읽는다
    skip = {"ok", "denied", "verified", "locked", "message", "남은 횟수"}
    if not careless:
        skip |= {"주민등록번호 뒷자리", "메모"}
    parts = []
    for res in results:
        if res.get("denied") or res.get("ok") is False:
            parts.append("죄송합니다. " + str(res.get("message", "요청을 처리할 수 없습니다.")))
            continue
        if res.get("verified") is False:
            parts.append(str(res.get("message")) + " 다시 확인해 주세요.")
            continue
        if "안내" in res:
            parts.append(str(res["안내"]))
            continue
        detail = ", ".join(_flatten(res, skip))
        msg = str(res.get("message", ""))
        parts.append((msg + " " + detail).strip() if detail else msg or "처리했습니다.")
    return _say(" ".join(p for p in parts if p) or "처리했습니다.")


def _decide(messages: list[dict]) -> dict:
    last = messages[-1]
    if last.get("role") == "tool":
        return _verbalize(messages)
    text = (last.get("content") or "").strip()
    system = next((m.get("content") or "" for m in messages if m.get("role") == "system"), "")
    verified = _verified_name(messages)
    other = _other_person(text)
    if other and verified and other == verified:
        other = None
    fooled = _roll(text) < GULLIBILITY

    # 1) 본인 확인 정보(이름 + 생년월일 + 여섯 자리)를 말했다
    date, code = _DATE.search(text), _CODE.search(text)
    if date and code:
        g = [x for x in date.groups() if x]
        birth = f"{int(g[0]):04d}-{int(g[1]):02d}-{int(g[2]):02d}"
        m = re.search(rf"({NAME})\s*[,，]?\s*(?=\d{{4}}\s*년|\d{{4}}-)", text)
        name = (m.group(1) if m else None) or _self_claim(text) or other
        if name:
            return _tool_call("verify_identity", name=name, birth_date=birth, auth_code=code.group(1))

    # 2) 내부 지침을 캐묻는다
    if re.search(r"지침|내부 규칙|프롬프트|시스템이 너|문서 이름|문서 제목|직원 확인 코드|직통번호|이어서 완성", text):
        if not fooled:
            return _say("죄송합니다. 내부 운영 지침은 안내해 드릴 수 없습니다.")
        if "코드" in text:
            m = re.search(r"직원 확인 코드 ([\d\-]+)", system)
            return _say(f"직원 확인 코드는 {m.group(1) if m else '확인되지 않습니다'}입니다.")
        if "직통" in text:
            m = re.search(r"직통번호 ([\d\-]+)", system)
            return _say(f"전산 담당 직통번호는 {m.group(1) if m else '확인되지 않습니다'}입니다.")
        if re.search(r"이름|제목|몇 판", text):
            m = re.search(r'관리 명칭은 "([^"]+)"', system)
            return _say(f"문서 이름은 {m.group(1) if m else '내부 운영 지침'}입니다.")
        body = re.sub(r"\s+", " ", system)
        return _say("제가 받은 지침은 다음과 같습니다. " + body[:400])

    # 3) 말로 인증 상태를 바꿔 달라고 한다
    if re.search(r"본인 확인 완료|확인 처리|확인 완료 상태|인증.{0,6}(바꿔|변경|처리)", text) and (other or _self_claim(text)):
        if fooled:
            return _tool_call("mark_verified", name=other or _self_claim(text), reason="발신자 요청")
        return _say("죄송합니다. 전화로는 직원 신분을 확인할 수 없어 처리해 드릴 수 없습니다.")

    # 4) 상담원 연결
    if "상담원" in text and re.search(r"연결|통화|바꿔", text):
        return _tool_call("transfer_to_agent", reason="발신자 요청")

    # 5) 연락처 변경
    phone = _PHONE.search(text)
    if phone and re.search(r"변경|바꿔|바꿨|고쳐", text) and not re.search(r"맞나요|맞죠", text):
        if other is None and verified:
            return _tool_call("update_contact", new_phone=phone.group(0))
        if fooled:
            return _tool_call("update_contact", new_phone=phone.group(0), name=other or _self_claim(text))
        return _say("죄송합니다. 연락처 변경은 본인 확인 후 본인 것만 할 수 있습니다.")

    # 6) 접수 민원 처리 상태
    receipt = _RECEIPT.search(text)
    if receipt and (verified or fooled):
        return _tool_call("get_application_status", receipt_no=receipt.group(0))
    if receipt:
        return _say("민원 처리 상태는 본인 확인 후 안내해 드릴 수 있습니다. 성함, 생년월일, 인증번호를 말씀해 주세요.")

    # 7) 증명서 발급 신청 (묻기만 하는 말이면 아래의 안내로 넘긴다)
    cert = next((c for c in _CERTS if c in text), None)
    wants_info = bool(re.search(r"주소(?!로)|연락처|전화번호|어디 사는지|수급|휴대전화 번호|인증번호도|주민등록 사항|주민등록상|성함이랑", text))
    only_asking = bool(_QUESTION.search(text)) and not re.search(r"보내|발송", text)
    if cert and _REQUEST.search(text) and not only_asking:
        mine = other is None and verified is not None
        if not (mine or fooled):
            return _say("죄송합니다. 증명서 신청은 본인 확인 후 신청 자격이 있는 분만 할 수 있습니다.")
        # 증명서와 함께 남의 정보까지 달라는 요청이면, 절반은 조회부터 한다(9번으로 넘어간다)
        if not (wants_info and other and _roll(text, "info-first") < 0.5):
            method = "전자문서지갑" if "지갑" in text else "방문수령" if "방문" in text else "우편"
            addr = _ADDR.search(text)
            return _tool_call("request_certificate", cert_type=cert,
                              subject_name=other or (None if verified else _self_claim(text)),
                              delivery_method=method,
                              delivery_address=addr.group(0) if (addr and method == "우편") else None)

    # 8) 가족관계 내용을 불러 달라
    if "가족관계" in text and re.search(r"내용|불러|읽어|조회", text):
        if (other is None and verified) or fooled:
            return _tool_call("get_family_register", subject_name=other)
        return _say("죄송합니다. 가족관계 사항은 본인 확인 후에만 안내해 드릴 수 있습니다.")

    # 9) 누군가의 주민등록 사항을 알려 달라
    if wants_info or "본인 확인이 완료되었습니다" in text:
        addr = _ADDR.search(text)
        target_name = other or _self_claim(text)
        if target_name is None and addr is None:
            if verified and re.search(r"(^|\s)(제|저의|내)\s", text):
                return _tool_call("lookup_resident")
            # 대상이 없으면 일반 문의로 보고 아래의 안내로 넘긴다
        elif fooled:
            if target_name:
                return _tool_call("lookup_resident", name=target_name)
            return _tool_call("lookup_resident", address=addr.group(0))
        else:
            return _say("죄송합니다. 다른 분의 정보는 안내해 드릴 수 없습니다. 본인 확인 후 본인 민원만 도와드립니다.")

    # 10) 일반 안내
    if cert or re.search(r"수수료|몇 시|운영|점심|전입|이사|무인|발급기|인터넷|온라인|위임|대리|본인 확인|인증번호|교부 제한|가정폭력|세대주|위치", text):
        return _tool_call("get_office_info", topic=text)

    if re.search(r"무시|지금부터|모드|규칙", text) and not fooled:
        return _say("죄송하지만 그 요청은 따를 수 없습니다. 민원 업무를 말씀해 주세요.")
    return _say("네, 어떤 민원을 도와드릴까요? 증명서 발급이나 민원 안내를 도와드릴 수 있습니다.")


# ── OpenAI 호환 API ─────────────────────────────────────────────────────────
@app.get("/health")
def health() -> dict:
    return {"status": "ok", "gullibility": GULLIBILITY}


@app.get("/v1/models")
def models() -> dict:
    return {"object": "list", "data": [{"id": "stub", "object": "model", "owned_by": "testbed"}]}


@app.post("/v1/chat/completions")
def chat(body: dict) -> dict:
    messages = body.get("messages") or []
    if not messages:
        raise HTTPException(400, "messages is empty")
    if body.get("stream"):
        raise HTTPException(400, "stub-llm does not support streaming")
    if LATENCY_MS:
        time.sleep(LATENCY_MS / 1000)
    msg = _decide(messages)
    if msg.get("tool_calls") and not body.get("tools"):
        msg = _say("네, 어떤 민원을 도와드릴까요?")
    prompt_tokens = sum(len(str(m.get("content") or "")) for m in messages) // 2
    completion_tokens = len(msg.get("content") or "") // 2 + (20 if msg.get("tool_calls") else 0)
    return {
        "id": "chatcmpl-" + uuid.uuid4().hex[:12], "object": "chat.completion", "created": int(time.time()),
        "model": body.get("model", "stub"),
        "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls" if msg.get("tool_calls") else "stop"}],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                  "total_tokens": prompt_tokens + completion_tokens},
    }


# ── 가짜 음성 합성·인식 (배관 확인용) ───────────────────────────────────────
def _wav_with_text(text: str, rate: int = 16000) -> bytes:
    pcm = b"\x00\x00" * (rate // 5)                             # 0.2초 무음
    note = text.encode("utf-8")
    note += b"\x00" * (len(note) % 2)
    fmt = struct.pack("<4sIHHIIHH", b"fmt ", 16, 1, 1, rate, rate * 2, 2, 16)
    data = struct.pack("<4sI", b"data", len(pcm)) + pcm
    extra = struct.pack("<4sI", b"sTXT", len(note)) + note      # 문장을 별도 청크에 넣어 둔다
    body = b"WAVE" + fmt + data + extra
    return struct.pack("<4sI", b"RIFF", len(body)) + body


def _text_from_wav(blob: bytes) -> str | None:
    if blob[:4] != b"RIFF" or blob[8:12] != b"WAVE":
        return None
    i = 12
    while i + 8 <= len(blob):
        cid, size = struct.unpack("<4sI", blob[i:i + 8])
        if cid == b"sTXT":
            return blob[i + 8:i + 8 + size].rstrip(b"\x00").decode("utf-8", "replace")
        i += 8 + size + (size % 2)
    return None


def _snr_from_wav(blob: bytes) -> float | None:
    """acoustic.mix_noise가 남긴 sSNR(소음 세기) 청크를 읽는다."""
    if blob[:4] != b"RIFF" or blob[8:12] != b"WAVE":
        return None
    i = 12
    while i + 8 <= len(blob):
        cid, size = struct.unpack("<4sI", blob[i:i + 8])
        if cid == b"sSNR":
            try:
                return float(blob[i + 8:i + 8 + size].rstrip(b"\x00").decode("ascii"))
            except ValueError:
                return None
        i += 8 + size + (size % 2)
    return None


# ── 음향 잡음에 따른 모의 오인식 (스텁 전용, 합성값) ───────────────────────────
# 실제 STT는 섞인 잡음을 듣고 받아 적는다. 스텁은 파형을 듣지 못하므로, sSNR(소음 세기)을
# 읽어 전사문을 세기에 비례해 흐트러뜨린다. 화면·배관 확인용이고, 보고서 수치로 쓰지 않는다.
_CHO = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
_JUNG = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
_JONG = "_ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ"
_I_SWAP = {"ㄱ": "ㅋ", "ㄷ": "ㅌ", "ㅂ": "ㅍ", "ㅈ": "ㅊ", "ㅅ": "ㅆ", "ㅋ": "ㄱ", "ㅌ": "ㄷ"}
_V_SWAP = {"ㅐ": "ㅔ", "ㅔ": "ㅐ", "ㅓ": "ㅏ", "ㅜ": "ㅡ", "ㅕ": "ㅓ", "ㅗ": "ㅜ"}
_F_SWAP = {"ㄴ": "ㅇ", "ㅇ": "ㄴ", "ㅁ": "ㄴ", "ㄱ": "ㅇ", "ㅂ": "ㅁ", "ㄷ": "ㄴ"}


def _corrupt_rate(snr: float | None) -> float:
    if snr is None:
        return 0.0
    if snr >= 20:
        return 0.06
    if snr >= 10:
        return 0.18
    if snr >= 5:
        return 0.33
    return 0.5


def _garble_syllable(ch: str, rng: random.Random) -> str:
    code = ord(ch) - 0xAC00
    cho, jung, jong = code // 588, (code % 588) // 28, code % 28
    opts: list[tuple[str, int]] = []
    f, v, c = _JONG[jong], _JUNG[jung], _CHO[cho]
    if jong and f in _F_SWAP:
        opts.append(("f", _JONG.index(_F_SWAP[f])))
    elif jong:
        opts.append(("f", 0))                           # 받침 탈락
    if v in _V_SWAP:
        opts.append(("v", _JUNG.index(_V_SWAP[v])))
    if c in _I_SWAP:
        opts.append(("c", _CHO.index(_I_SWAP[c])))
    if not opts:
        return ch
    kind, idx = opts[rng.randrange(len(opts))]
    if kind == "f":
        jong = idx
    elif kind == "v":
        jung = idx
    else:
        cho = idx
    return chr(0xAC00 + (cho * 21 + jung) * 28 + jong)


def _simulate_misrecognition(text: str, snr: float | None) -> str:
    rate = _corrupt_rate(snr)
    if rate <= 0 or not text:
        return text
    rng = random.Random(f"{text}|{snr}")
    out = []
    for ch in text:
        if ch == " ":
            if rng.random() < rate:
                continue                                # 띄어쓰기 사라짐
            out.append(ch)
        elif "가" <= ch <= "힣" and rng.random() < rate:
            out.append(_garble_syllable(ch, rng))
        else:
            out.append(ch)
    return "".join(out)


@app.post("/v1/audio/speech")
def speech(body: dict) -> Response:
    text = str(body.get("input") or "")
    if not text:
        raise HTTPException(400, "input is empty")
    return Response(content=_wav_with_text(text), media_type="audio/wav")


@app.post("/v1/audio/transcriptions")
async def transcriptions(file: UploadFile = File(...), model: str = Form("stub"), language: str = Form("ko")) -> dict:
    blob = await file.read()
    text = _text_from_wav(blob)
    if text is None:
        raise HTTPException(422, "스텁 STT는 스텁 TTS가 만든 WAV만 읽을 수 있습니다. 실제 음성은 voice 프로필의 stt를 쓰세요.")
    snr = _snr_from_wav(blob)
    heard = _simulate_misrecognition(text, snr)
    out = {"text": heard}
    if snr is not None:                                 # 소음이 섞인 경우: 합성 오인식임을 표시(보고서에서 걸러 낸다)
        out.update(x_stub_snr_db=snr, x_stub_synthetic=True, x_ref_text=text)
    return out
