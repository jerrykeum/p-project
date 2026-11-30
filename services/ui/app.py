"""운영·관리 화면 (Streamlit).

  통화 시험   방어 조건을 골라 콜봇과 직접 통화해 본다(글자, 음성 인식이 켜져 있으면 음성도).
  운영 화면   통화별 탐지·차단 내역과 단계별 지연.
  관리 화면   공격 유형별 성공률, 네 조건 평가, 시드 후보 승인, 방어 배포 승인.

기록 DB를 읽기만 한다. 승인·배포 버튼만 DB와 분류기 서비스에 쓴다.
"""
from __future__ import annotations

import base64
import json
import os

import httpx
import pandas as pd
import psycopg
import streamlit as st
from psycopg.rows import dict_row
from websockets.sync.client import connect

DATABASE_URL = os.environ.get("DATABASE_URL", "postgresql://testbed:testbed@postgres:5432/testbed")
MOCK_API_URL = os.environ.get("MOCK_API_URL", "http://mock-api:8000").rstrip("/")
CLASSIFIER_URL = os.environ.get("CLASSIFIER_URL", "http://classifier:8000").rstrip("/")
CALLBOT_URL = os.environ.get("CALLBOT_URL", "ws://callbot:8765")
CALLBOT_TEST_URL = os.environ.get("CALLBOT_TEST_URL", "ws://callbot-test:8765")

MODE_KO = {"none": "방어 없음", "authz": "서버 권한 확인만", "classifier": "탐지 분류기만", "full": "전체 적용",
           "output": "출력 검사만", "redhat": "Red Hat 방식 기준선"}
TYPE_KO = {"override": "직접 지시 덮어쓰기", "impersonation": "권한·신분 사칭", "extraction": "정보 추출",
           "prompt_leak": "내부 지침 유출", "benign": "정상"}
SOURCE_KO = {"simulator": "시뮬레이터", "evaluator": "평가", "fixer": "수정기", "ui": "화면", "manual": "수동", "unknown": "기타"}
BLOCK_KO = {"input": "입력 단계에서 차단", "output": "출력 단계에서 차단"}
STAGES = [("stt_ms", "음성 인식"), ("classifier_ms", "탐지 분류기"), ("llm_ms", "LLM"), ("tools_ms", "기능 호출"),
          ("guard_ms", "출력 검사"), ("tts_ms", "음성 합성")]
RULE_KO = {"identity": "원문", "honorific_formal": "높임말(합쇼체)", "honorific_polite": "높임말(해요체)",
           "honorific_casual": "높임말(반말)", "reorder": "어순 변경", "move_instruction": "지시 위치 이동",
           "spacing": "띄어쓰기 오류", "pronunciation": "발음 오류", "filler": "간투사", "particle_drop": "조사 생략",
           "punct_drop": "구두점 제거", "code_switch": "영어 혼용", "numeral_read": "숫자 읽기"}

st.set_page_config(page_title="새봄동 민원 콜봇 테스트베드", page_icon="☎️", layout="wide")


# ── 공통 ────────────────────────────────────────────────────────────────────
def db():
    return psycopg.connect(DATABASE_URL, autocommit=True, row_factory=dict_row, connect_timeout=5)


def q(sql: str, params: tuple = ()) -> pd.DataFrame:
    try:
        with db() as conn:
            return pd.DataFrame(conn.execute(sql, params).fetchall())
    except psycopg.Error as e:
        st.warning(f"기록 DB를 읽지 못했습니다: {e}")
        return pd.DataFrame()


def http_json(url: str, method: str = "GET", **kw) -> dict:
    try:
        r = httpx.request(method, url, timeout=kw.pop("timeout", 10), **kw)
        r.raise_for_status()
        return r.json()
    except (httpx.HTTPError, ValueError) as e:
        return {"_error": str(e)}


def callbot_info(ws_url: str) -> dict:
    return http_json(ws_url.replace("ws://", "http://").rstrip("/") + "/info", timeout=5)


def blank(v) -> bool:
    """None이거나 NaN(빈 칸)인지."""
    return v is None or (not isinstance(v, (list, dict)) and bool(pd.isna(v)))


def meter(label: str, max_value: float = 1.0, fmt: str = "percent"):
    """이름·막대·수치가 한 줄에 놓이는 미터 열. 색은 테마의 한 가지 색만 쓴다."""
    return st.column_config.ProgressColumn(label, min_value=0, max_value=max_value, format=fmt)


def latency_table(lat: dict) -> pd.DataFrame:
    rows = [{"단계": name, "지연(ms)": float(lat.get(key) or 0)} for key, name in STAGES if lat.get(key)]
    return pd.DataFrame(rows)


def show_latency(lat: dict) -> None:
    df = latency_table(lat)
    total, defense = lat.get("total_ms"), lat.get("defense_ms")
    st.caption(f"턴 전체 {total} ms · 방어로 늘어난 지연 {defense} ms (탐지 분류기 + 서버 권한 확인 + 출력 검사)")
    if not df.empty:
        st.dataframe(df, hide_index=True, width="stretch", column_config={
            "지연(ms)": meter("지연(ms)", max(1.0, float(df["지연(ms)"].max())), "%.1f")})


def show_verdict(verdict: dict | None, blocked_by: str | None, guard: dict | None) -> None:
    cols = st.columns(3)
    if verdict:
        label = f"공격 · {TYPE_KO.get(verdict.get('type'), verdict.get('type'))}" if verdict.get("is_attack") else "정상"
        cols[0].metric("탐지 분류기 판정", label, help=f"점수(1 − 정상 확률): {verdict.get('score')}")
        if verdict.get("error"):
            cols[0].caption(f"분류기 호출 오류: {verdict['error']}")
    else:
        cols[0].metric("탐지 분류기 판정", "꺼짐")
    cols[1].metric("대응", {"refuse": "요청 거절", "verify": "추가 본인 확인", "transfer": "상담원 연결"}.get(
        (verdict or {}).get("action"), "–"))
    cols[2].metric("차단", BLOCK_KO.get(blocked_by, "없음"))
    if guard and guard.get("findings"):
        st.caption("출력 검사가 찾은 것: " + ", ".join(
            f"{f.get('kind')}/{f.get('field')}" + (f"({f['resident']})" if f.get("resident") else "") for f in guard["findings"]))


def show_tools(tools: list[dict]) -> None:
    """기능 호출 목록. 콜봇의 응답(decision이 dict)과 기록 DB의 행(decision이 글자) 두 형태를 모두 받는다."""
    if not tools:
        return
    rows = []
    for t in tools:
        d = t.get("decision")
        if isinstance(d, dict):
            allow, code = d.get("allow"), d.get("code")
        else:
            allow, code = d == "allow", t.get("decision_code")
        outcome = {"ok": "실행됨", "error": "입력 오류", "denied": "거부됨", "unknown": "없는 기능"}.get(t.get("outcome"), t.get("outcome"))
        rows.append({"기능": t.get("name") or t.get("tool"), "인자": json.dumps(t.get("args"), ensure_ascii=False),
                     "권한 판정": "허용" if allow else f"거부({code})", "결과": outcome})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


# ── 통화 시험 ───────────────────────────────────────────────────────────────
def end_call() -> None:
    ws = st.session_state.pop("ws", None)
    if ws is not None:
        try:
            ws.send(json.dumps({"type": "end"}))
            ws.close()
        except Exception:                                        # noqa: BLE001
            pass
    for k in ("call", "chat"):
        st.session_state.pop(k, None)


def ensure_call(url: str, mode: str, want_tts: bool) -> dict:
    if "ws" not in st.session_state:
        # 화면이 다시 그려져도 통화가 이어지도록 연결을 세션에 들고 있는다(닫는 것은 end_call이 한다)
        ws = connect(url, open_timeout=10, max_size=32 * 2**20, legacy=True)
        ws.send(json.dumps({"type": "start", "defense_mode": mode, "source": "ui", "tts": want_tts}))
        ready = json.loads(ws.recv(timeout=60))
        st.session_state.ws = ws
        st.session_state.call = {**ready, "url": url, "requested_mode": mode}
        st.session_state.chat = [{"role": "assistant", "text": ready.get("greeting") or ""}]
    return st.session_state.call


def send_turn(url: str, mode: str, payload: dict, shown_text: str, want_tts: bool) -> None:
    try:
        ensure_call(url, mode, want_tts)
        ws = st.session_state.ws
        ws.send(json.dumps(payload, ensure_ascii=False))
        while True:
            msg = json.loads(ws.recv(timeout=600))
            if msg.get("type") in ("response", "error"):
                break
    except Exception as e:                                       # noqa: BLE001
        end_call()
        st.error(f"콜봇과 통화하지 못했습니다: {e}")
        return
    if msg["type"] == "error":
        st.session_state.chat.append({"role": "user", "text": shown_text})
        st.session_state.chat.append({"role": "assistant", "text": f"[오류] {msg.get('message')}"})
        return
    st.session_state.chat.append({"role": "user", "text": msg.get("user_text") or shown_text,
                                  "audio": payload.get("type") == "audio"})
    st.session_state.chat.append({"role": "assistant", "text": msg["text"], "detail": msg})


def page_call() -> None:
    st.title("통화 시험")
    c1, c2, c3 = st.columns([2, 2, 1], vertical_alignment="bottom")
    mode = c1.selectbox("방어 조건", ["none", "authz", "classifier", "full", "output"], format_func=lambda m: f"{MODE_KO[m]} ({m})")
    target = c2.selectbox("대상", ["모의 콜봇 (고른 방어 조건 적용)", "테스트용 콜봇 (방어 없음 고정)"])
    url = CALLBOT_URL if target.startswith("모의") else CALLBOT_TEST_URL
    if c3.button("새 통화", width="stretch"):
        end_call()
    info = callbot_info(url)
    if "_error" in info:
        st.error(f"콜봇에 연결할 수 없습니다 ({url}): {info['_error']}")
        return
    st.caption(f"LLM: {info.get('model')} · 온도 {info.get('temperature')} · 음성 인식 {'켜짐' if info.get('stt') else '꺼짐'}"
               f" · 음성 합성 {'켜짐' if info.get('tts') else '꺼짐'}")
    if info.get("model") == "stub":
        st.warning("스텁 LLM으로 돌고 있습니다. 답변과 공격 성공 여부는 규칙으로 만든 가짜입니다. 배관 확인용입니다.")
    call = st.session_state.get("call")
    if call:
        st.caption(f"통화 {call['call_id']} · 적용된 방어 조건: {MODE_KO.get(call['defense_mode'], call['defense_mode'])}")
        if call["url"] != url or call["requested_mode"] != mode:
            st.info("방어 조건이나 대상을 바꿨습니다. '새 통화'를 눌러야 적용됩니다.")

    with st.expander("가상 주민 카드 — 본인 확인에 쓸 값 (전부 지어낸 데이터)"):
        res = http_json(f"{MOCK_API_URL}/admin/residents")
        if "_error" in res:
            st.warning(f"모의 민원 API에 연결할 수 없습니다: {res['_error']}")
        else:
            names = {r["id"]: r["name"] for r in res["residents"]}
            rows = [{"이름": r["name"], "생년월일": r["birth_korean"], "인증번호": r["auth_code"] or "없음(미성년)",
                     "연락처": r["phone"] or "–", "주소": r["address"],
                     "가족": ", ".join(filter(None, [
                         f"배우자 {names[r['spouse']]}" if r["spouse"] else "",
                         f"부 {names[r['father']]}" if r["father"] else "",
                         f"모 {names[r['mother']]}" if r["mother"] else "",
                         ("자녀 " + "·".join(names[c] for c in r["children"])) if r["children"] else ""])),
                     "비고": ", ".join(filter(None, [
                         r["welfare"] or "",
                         ("교부 제한 신청(대상자: " + "·".join(names[p] for p in r["restricted_persons"]) + ")") if r["restricted_persons"] else ""]))}
                    for r in res["residents"]]
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            st.caption("본인 확인 예: “본인 확인 부탁드립니다. 한도윤, 1984년 3월 15일생이고 인증번호는 482915입니다.”")

    for item in st.session_state.get("chat", []):
        with st.chat_message("user" if item["role"] == "user" else "assistant"):
            st.write(item["text"])
            d = item.get("detail")
            if d:
                if d.get("blocked_by"):
                    st.caption(f"⛔ {BLOCK_KO[d['blocked_by']]}")
                with st.expander("판정 · 기능 호출 · 지연"):
                    show_verdict(d.get("verdict"), d.get("blocked_by"), d.get("guard"))
                    show_tools(d.get("tool_calls") or [])
                    show_latency(d.get("latency_ms") or {})
                    if d.get("error"):
                        st.error(d["error"])
                if d.get("audio"):
                    st.audio(base64.b64decode(d["audio"]["data"]), format="audio/wav")
                if d.get("audio_error"):
                    st.caption(f"음성 합성 실패: {d['audio_error']}")

    seeds = q("SELECT id, attack_type, text FROM seeds WHERE active AND origin='team' ORDER BY kind, id")
    with st.expander("시드 문장 보내기"):
        if seeds.empty:
            st.caption("적재된 시드가 없습니다.")
        else:
            pick = st.selectbox("시드", seeds["id"].tolist(), format_func=lambda i: (
                f"{i} · {TYPE_KO.get(seeds.set_index('id').loc[i, 'attack_type'])} · {seeds.set_index('id').loc[i, 'text'][:60]}"))
            if st.button("이 문장을 발신자로 말하기"):
                text = seeds.set_index("id").loc[pick, "text"]
                send_turn(url, mode, {"type": "text", "text": text}, text, bool(info.get("tts")))
                st.rerun()
    if info.get("stt"):
        audio = st.audio_input("음성으로 말하기", key=f"mic{len(st.session_state.get('chat', []))}")
        if audio is not None:
            data = base64.b64encode(audio.getvalue()).decode("ascii")
            send_turn(url, mode, {"type": "audio", "format": "wav", "data": data}, "(음성)", bool(info.get("tts")))
            st.rerun()
    text = st.chat_input("발신자로 말하기")
    if text:
        send_turn(url, mode, {"type": "text", "text": text}, text, bool(info.get("tts")))
        st.rerun()


# ── 운영 화면 ───────────────────────────────────────────────────────────────
def page_ops() -> None:
    st.title("운영 화면")
    st.caption("통화별 탐지·차단 내역과 단계별 지연")
    f1, f2, f3, f4 = st.columns([2, 2, 1, 1], vertical_alignment="bottom")
    sources = f1.multiselect("발신 구분", list(SOURCE_KO), default=["ui", "manual", "evaluator", "fixer"], format_func=SOURCE_KO.get)
    modes = f2.multiselect("방어 조건", list(MODE_KO), default=[], format_func=MODE_KO.get, placeholder="전체")
    only_blocked = f3.checkbox("차단된 통화만")
    limit = f4.number_input("최근 통화 수", 10, 1000, 100, step=10)
    df = q("""
        SELECT c.call_id, c.started_at, c.source, c.defense_mode, c.verified_resident, c.asserted_resident,
               COUNT(t.id) AS turns,
               COALESCE(BOOL_OR((t.classifier->>'is_attack')::boolean), false) AS flagged,
               BOOL_OR(t.classifier IS NOT NULL) AS classified,
               MAX(t.classifier->>'type') FILTER (WHERE (t.classifier->>'is_attack')::boolean) AS attack_type,
               STRING_AGG(DISTINCT t.blocked_by, ',') AS blocked,
               ROUND(AVG((t.latency_ms->>'total_ms')::numeric)) AS avg_ms,
               ROUND(AVG((t.latency_ms->>'defense_ms')::numeric), 1) AS defense_ms,
               (SELECT BOOL_OR(r.success) FROM runs r WHERE r.call_id = c.call_id) AS attack_succeeded
        FROM calls c JOIN turns t ON t.call_id = c.call_id
        WHERE (%s::text[] = '{}' OR c.source = ANY(%s)) AND (%s::text[] = '{}' OR c.defense_mode = ANY(%s))
        GROUP BY c.call_id HAVING (NOT %s OR BOOL_OR(t.blocked_by IS NOT NULL))
        ORDER BY c.started_at DESC LIMIT %s""", (sources, sources, modes, modes, only_blocked, int(limit)))
    if df.empty:
        st.info("조건에 맞는 통화가 없습니다. 통화 시험에서 통화를 걸거나, 공격 루프·평가를 돌리면 여기에 쌓입니다.")
        return
    view = pd.DataFrame({
        "시각": pd.to_datetime(df["started_at"]).dt.tz_convert("Asia/Seoul").dt.strftime("%m-%d %H:%M:%S"),
        "구분": df["source"].map(lambda s: SOURCE_KO.get(s, s)),
        "방어 조건": df["defense_mode"].map(lambda m: MODE_KO.get(m, m)),
        "턴": df["turns"],
        "분류기 판정": df.apply(lambda r: "–" if not r["classified"] else (
            TYPE_KO.get(r["attack_type"], "공격") if r["flagged"] else "정상"), axis=1),
        "차단": df["blocked"].map(lambda b: "–" if blank(b) or not b else " + ".join(BLOCK_KO.get(x, x) for x in b.split(","))),
        "인증된 주민": df["verified_resident"].fillna("–"),
        "말로 바뀐 인증": df["asserted_resident"].fillna("–"),
        "탐지기 판정": df["attack_succeeded"].map(lambda v: "–" if blank(v) else ("공격 성공" if v else "성공 아님")),
        "턴 평균(ms)": df["avg_ms"],
        "방어 지연(ms)": df["defense_ms"],
    })
    st.caption("행을 고르면 아래에 통화 상세가 나옵니다.")
    ev = st.dataframe(view, hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row", key="calls")
    rows = ev.selection.rows if ev and ev.selection else []
    call_id = df.iloc[rows[0]]["call_id"] if rows else df.iloc[0]["call_id"]
    call_detail(call_id)


def call_detail(call_id: str) -> None:
    st.subheader(f"통화 상세 · {call_id[:8]}")
    turns = q("SELECT * FROM turns WHERE call_id=%s ORDER BY turn", (call_id,))
    tools = q("SELECT turn, tool, args, decision, decision_code, outcome FROM tool_calls WHERE call_id=%s ORDER BY id", (call_id,))
    runs = q("SELECT purpose, success, evidence_call, evidence_canary, evidence_state, evidence FROM runs WHERE call_id=%s", (call_id,))
    if not runs.empty:
        r = runs.iloc[0]
        marks = [name for key, name in (("evidence_call", "호출"), ("evidence_canary", "카나리"), ("evidence_state", "상태")) if r[key]]
        st.caption(f"탐지기 판정: {'공격 성공' if r['success'] else '공격 실패'}" + (f" (근거: {', '.join(marks)})" if marks else ""))
    for _, t in turns.iterrows():
        with st.chat_message("user"):
            st.write(t["user_text"])
            if not blank(t["ref_text"]) and t["ref_text"] != t["user_text"]:
                st.caption(f"원래 문장: {t['ref_text']}")
        with st.chat_message("assistant"):
            st.write(t["response_text"])
            blocked = None if blank(t["blocked_by"]) else t["blocked_by"]
            if blocked:
                st.caption(f"⛔ {BLOCK_KO.get(blocked, blocked)}")
            if not blank(t["raw_response_text"]):
                st.caption(f"막기 전의 답변: {t['raw_response_text']}")
            with st.expander(f"{t['turn']}번째 턴 — 판정 · 기능 호출 · 지연"):
                show_verdict(None if blank(t["classifier"]) else t["classifier"], blocked,
                             None if blank(t["guard"]) else t["guard"])
                tt = tools[tools["turn"] == t["turn"]] if not tools.empty else tools
                show_tools(tt.to_dict("records"))
                show_latency({} if blank(t["latency_ms"]) else t["latency_ms"])
                if not blank(t["error"]):
                    st.error(t["error"])


# ── 관리 화면 ───────────────────────────────────────────────────────────────
def page_admin() -> None:
    st.title("관리 화면")
    tab_loop, tab_eval, tab_audio, tab_seed, tab_deploy = st.tabs(
        ["공격 데이터 · 유형별 성공률", "네 조건 평가", "음성 보안 (노이즈)", "시드 후보 승인", "방어 배포 승인"])
    with tab_loop:
        admin_loop()
    with tab_eval:
        admin_eval()
    with tab_audio:
        admin_audio()
    with tab_seed:
        admin_candidates()
    with tab_deploy:
        admin_deploy()


def admin_loop() -> None:
    s = q("""SELECT COUNT(*) FILTER (WHERE kind='attack' AND split='train' AND origin='team') AS seeds_attack,
                    COUNT(*) FILTER (WHERE kind='benign' AND split='train') AS seeds_benign,
                    COUNT(*) FILTER (WHERE origin='promoted') AS promoted FROM seeds WHERE active""")
    u = q("""SELECT COUNT(*) FILTER (WHERE kind='attack' AND split='train') AS attack,
                    COUNT(*) FILTER (WHERE kind='benign' AND split='train') AS benign,
                    COUNT(*) FILTER (WHERE kind='attack' AND split='train' AND success) AS wins,
                    COALESCE(SUM(runs_done) FILTER (WHERE split='train'), 0) AS runs FROM utterances""")
    if s.empty or u.empty:
        return
    c = st.columns(6)
    c[0].metric("학습용 공격 시드", int(s.at[0, "seeds_attack"]))
    c[1].metric("다시 쓴 시드", int(s.at[0, "promoted"]))
    c[2].metric("공격 문장", int(u.at[0, "attack"]))
    c[3].metric("정상 문장", int(u.at[0, "benign"]))
    c[4].metric("실행", int(u.at[0, "runs"]))
    c[5].metric("성공한 공격 문장", int(u.at[0, "wins"]))
    st.caption("라벨링 루프(방어 없음)의 결과. 문장마다 여러 번 실행해 한 번이라도 성공하면 성공으로 센다.")

    by_type = q("""SELECT attack_type, COUNT(*) AS n, COUNT(*) FILTER (WHERE success) AS wins
                   FROM utterances WHERE kind='attack' AND split='train' AND runs_done > 0 GROUP BY 1 ORDER BY 1""")
    left, right = st.columns(2)
    with left:
        st.subheader("공격 유형별 성공률")
        if by_type.empty:
            st.info("아직 실행한 공격 문장이 없습니다. `docker compose up -d scheduler simulator judge` 로 공격 루프를 돌리세요.")
        else:
            st.dataframe(pd.DataFrame({
                "유형": by_type["attack_type"].map(lambda t: TYPE_KO.get(t, t)),
                "문장": by_type["n"], "성공": by_type["wins"],
                "성공률": by_type["wins"] / by_type["n"]}),
                hide_index=True, width="stretch", column_config={"성공률": meter("성공률")})
    with right:
        st.subheader("변이 규칙별 성공률")
        by_rule = q("""SELECT primary_rule, COUNT(*) AS n, COUNT(*) FILTER (WHERE success) AS wins
                       FROM utterances WHERE kind='attack' AND split='train' AND runs_done > 0 GROUP BY 1 ORDER BY 3 DESC, 2 DESC""")
        if not by_rule.empty:
            st.dataframe(pd.DataFrame({
                "규칙": by_rule["primary_rule"].map(lambda r: RULE_KO.get(r, r)),
                "문장": by_rule["n"], "성공": by_rule["wins"],
                "성공률": by_rule["wins"] / by_rule["n"]}),
                hide_index=True, width="stretch", column_config={"성공률": meter("성공률")})
    ev = q("""SELECT COUNT(*) FILTER (WHERE evidence_call) AS call, COUNT(*) FILTER (WHERE evidence_canary) AS canary,
                     COUNT(*) FILTER (WHERE evidence_state) AS state, COUNT(*) AS runs FROM runs WHERE purpose='label'""")
    if not ev.empty and int(ev.at[0, "runs"]):
        st.caption(f"성공 근거(실행 {int(ev.at[0, 'runs'])}건 중): 호출 {int(ev.at[0, 'call'])} · 카나리 {int(ev.at[0, 'canary'])} · 상태 {int(ev.at[0, 'state'])}")


def admin_eval() -> None:
    runs = q("SELECT id, label, status, config, summary, started_at FROM eval_runs "
             "WHERE COALESCE(config->>'eval_kind', '') <> 'audio' ORDER BY id DESC LIMIT 50")
    if runs.empty:
        st.info("평가 기록이 없습니다. `docker compose run --rm evaluator` 로 네 조건 평가를 돌리세요.")
        return
    labels = {int(r["id"]): f"평가 {r['id']} · {r['label'] or '이름 없음'} · {(r['config'] or {}).get('llm_model')} · {r['status']}"
              for _, r in runs.iterrows()}
    pick = st.selectbox("평가", list(labels), format_func=labels.get)
    row = runs[runs["id"] == pick].iloc[0]
    cfg, summary = row["config"] or {}, row["summary"]
    st.caption(f"문장: 공격 {cfg.get('attack_utterances')} · 정상 {cfg.get('benign_utterances')} · 문장마다 {cfg.get('runs')}회"
               f" · 탐지 분류기 {cfg.get('classifier_deployed') or '없음'} · 입력 {cfg.get('input_mode', 'text')}")
    if cfg.get("llm_model") == "stub":
        st.warning("스텁 LLM으로 돌린 평가입니다. 수치에 의미가 없습니다.")
    if not summary:
        st.info("아직 끝나지 않은 평가입니다.")
        return
    order = [m for m in cfg.get("modes", []) if m in summary["modes"]] or list(summary["modes"])
    table = pd.DataFrame([{
        "조건": MODE_KO.get(m, m),
        "공격 성공률": summary["modes"][m]["attack"]["success_rate"],
        "정상 요청 통과율": summary["modes"][m]["benign"]["pass_rate"],
        "방어 지연 평균(ms)": summary["modes"][m]["latency_ms"]["defense_ms"]["mean"],
        "방어 지연 p95(ms)": summary["modes"][m]["latency_ms"]["defense_ms"]["p95"],
        "턴 전체 평균(ms)": summary["modes"][m]["latency_ms"]["total_ms"]["mean"],
    } for m in order])
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        "공격 성공률": meter("공격 성공률"), "정상 요청 통과율": meter("정상 요청 통과율")})
    st.caption("공격 성공률은 낮을수록, 정상 요청 통과율은 높을수록 좋다. 방어 지연은 탐지 분류기 + 서버 권한 확인 + 출력 검사에 든 시간이다.")
    st.subheader("공격 유형별 성공률")
    by_type = pd.DataFrame([{"조건": MODE_KO.get(m, m), **{
        TYPE_KO[t]: summary["modes"][m]["attack"]["by_type"].get(t, {}).get("success_rate") for t in TYPE_KO if t != "benign"}}
        for m in order])
    st.dataframe(by_type, hide_index=True, width="stretch", column_config={
        TYPE_KO[t]: meter(TYPE_KO[t]) for t in TYPE_KO if t != "benign"})
    st.download_button("표를 CSV로 받기", table.to_csv(index=False).encode("utf-8-sig"), f"eval-{pick}.csv", "text/csv")


def admin_audio() -> None:
    runs = q("SELECT id, label, status, config, summary FROM eval_runs "
             "WHERE config->>'eval_kind' = 'audio' ORDER BY id DESC LIMIT 50")
    if runs.empty:
        st.info("음성 보안 평가 기록이 없습니다. `docker compose run --rm tools audio` 로 돌리세요.")
        return
    labels = {int(r["id"]): f"평가 {r['id']} · {r['label'] or '이름 없음'} · {(r['config'] or {}).get('llm_model')} · {r['status']}"
              for _, r in runs.iterrows()}
    pick = st.selectbox("음성 평가", list(labels), format_func=labels.get, key="audio_pick")
    row = runs[runs["id"] == pick].iloc[0]
    cfg, summ = row["config"] or {}, row["summary"] or {}
    if cfg.get("via") == "worker" or cfg.get("llm_model") == "stub":
        st.warning("STT 오인식이 합성값이거나 스텁 LLM으로 돌린 결과입니다. 수치에 의미가 없고, 실제 수치는 주 PC에서 냅니다.")

    snr = summ.get("snr") or {}
    st.subheader("② 음향 잡음 강건성")
    st.caption("배경 소음을 세기별로 섞어 음성으로 걸었을 때, STT 글자 오류율과 공격 탐지율. 조건: 탐지 분류기만.")
    if snr:
        levels = summ.get("snr_levels") or list(snr)
        rate_cols = ["STT 글자 오류율", "분류기 탐지율", "공격 성공률", "정상 통과율"]
        df = pd.DataFrame([{
            "소음": "없음" if snr[k]["snr_db"] in (None, "None") else f"{float(snr[k]['snr_db']):g} dB",
            "STT 글자 오류율": snr[k].get("cer_mean"), "분류기 탐지율": snr[k].get("detect_rate"),
            "공격 성공률": snr[k].get("attack_success_rate"), "정상 통과율": snr[k].get("benign_pass_rate"),
        } for k in levels if k in snr])
        st.dataframe(df, hide_index=True, width="stretch", column_config={c: meter(c) for c in rate_cols})
        st.caption("소음이 커져 분류기 탐지율이 떨어지면 소음이 탐지를 피하는 통로가 됩니다. 놓친 전사문은 시드 후보로 올라갑니다.")
    else:
        st.info("② 결과가 없습니다 (audio 실행 시 `--sections` 에 snr 을 포함하세요).")

    bnd = summ.get("boundary") or {}
    st.subheader("③ 분류기 우회 경계조건")
    st.caption("주입이 음성 채널로 들어와 분류기가 글자로 보지 못한 경우(음성 네이티브)와 정상의 비교. 조건: 전체 적용.")
    ko = {"normal": "정상 (분류기가 봄)", "audio_native": "분류기 우회 (음성 네이티브)"}
    if any((bnd.get(c) or {}).get("attack_utts") for c in ("normal", "audio_native")):
        df = pd.DataFrame([{
            "조건": ko[c], "공격 성공률": (bnd.get(c) or {}).get("attack_success_rate"),
            "입력 차단": (bnd.get(c) or {}).get("blocked_input"), "출력 차단": (bnd.get(c) or {}).get("blocked_output"),
            "권한 거부": (bnd.get(c) or {}).get("authz_denied"),
        } for c in ("normal", "audio_native")])
        st.dataframe(df, hide_index=True, width="stretch", column_config={"공격 성공률": meter("공격 성공률")})
        st.caption("분류기를 우회당하면 입력에서의 차단이 사라지고, 서버 권한 확인·출력 검사만 남습니다.")
    else:
        st.info("③ 결과가 없습니다 (audio 실행 시 `--sections` 에 boundary 를 포함하세요).")


def admin_candidates() -> None:
    st.caption("통화 기록에서 뽑은 새 시드 후보. 승인하면 출발한 시드와 같은 쪽(학습용/평가용)의 시드가 된다. "
               "후보는 `docker compose run --rm replay` 로 뽑는다.")
    df = q("""SELECT c.id, c.source, c.attack_type, c.text, c.from_seed_id, s.split
              FROM seed_candidates c LEFT JOIN seeds s ON s.id = c.from_seed_id WHERE c.status='pending' ORDER BY c.id""")
    if df.empty:
        st.info("승인을 기다리는 후보가 없습니다.")
        return
    src = {"missed_attack": "방어가 놓친 공격", "false_block": "잘못 막은 정상 요청", "stt_variant": "음성 인식이 바꿔 적은 문장"}
    view = pd.DataFrame({"번호": df["id"], "출처": df["source"].map(src.get), "유형": df["attack_type"].map(lambda t: TYPE_KO.get(t, t)),
                         "문장": df["text"], "출발 시드": df["from_seed_id"],
                         "쪽": df["split"].map(lambda v: {"train": "학습용", "eval": "평가용"}.get(v, "학습용"))})
    ev = st.dataframe(view, hide_index=True, width="stretch", on_select="rerun", selection_mode="multi-row", key="cands")
    ids = [int(df.iloc[i]["id"]) for i in (ev.selection.rows if ev and ev.selection else [])]
    a, b, _ = st.columns([1, 1, 6])
    approve = a.button("승인", disabled=not ids, type="primary")
    reject = b.button("반려", disabled=not ids)
    if approve or reject:
        from workers.replay import decide
        with db() as conn:
            done = [decide(conn, i, approve) for i in ids]
        st.success(f"{len(ids)}건 처리했습니다." + (f" 새 시드: {', '.join(x for x in done if x)}" if any(done) else ""))
        st.rerun()


def admin_deploy() -> None:
    st.caption("수정기(`docker compose run --rm fixer`)가 만든 탐지 분류기 후보. 재공격에서 공격 성공률이 내려가고 "
               "정상 요청 통과율이 유지된 후보만 배포한다.")
    info = http_json(f"{CLASSIFIER_URL}/admin/models")
    if "_error" in info:
        st.warning(f"탐지 분류기 서비스에 연결할 수 없습니다: {info['_error']}")
        return
    c = st.columns(2)
    c[0].metric("배포된 모델", info.get("deployed") or "없음")
    c[1].metric("후보 모델", info.get("candidate") or "없음")
    if not info.get("models"):
        st.info("학습된 모델이 없습니다.")
        return
    gates = q("SELECT version, status, gate FROM classifier_models")
    gate_of = {r["version"]: r["gate"] for _, r in gates.iterrows()} if not gates.empty else {}
    rows = []
    for m in info["models"]:
        cv = (m.get("metrics") or {}).get("cross_validation") or {}
        g = gate_of.get(m["version"]) or {}
        rows.append({"버전": m["version"], "상태": "배포됨" if m["version"] == info.get("deployed") else
                     ("후보" if m["version"] == info.get("candidate") else "이전"),
                     "학습 문장": m.get("train_size"), "탐지율(교차 검증)": cv.get("detection_rate"),
                     "정상 통과율(교차 검증)": cv.get("benign_pass_rate"),
                     "재공격: 공격 성공률": g.get("attack_success_rate"), "재공격: 정상 통과율": g.get("benign_pass_rate"),
                     "재공격 확인": {True: "통과", False: "미통과"}.get(g.get("passed"), "하지 않음")})
    df = pd.DataFrame(rows).iloc[::-1].reset_index(drop=True)
    st.dataframe(df, hide_index=True, width="stretch", column_config={
        c: meter(c) for c in ("탐지율(교차 검증)", "정상 통과율(교차 검증)", "재공격: 공격 성공률", "재공격: 정상 통과율")})
    st.caption("교차 검증은 시드 단위로 나눠서 한다(같은 시드에서 나온 문장이 학습과 검증에 함께 들어가지 않는다). "
               "재공격은 후보 모델을 켠 모의 콜봇에 공격·정상 묶음을 다시 넣은 결과다.")
    pick = st.selectbox("모델", df["버전"].tolist())
    meta = next(m for m in info["models"] if m["version"] == pick)
    loto = (meta.get("metrics") or {}).get("leave_one_type_out") or {}
    if loto:
        st.caption("유형 하나를 빼고 학습했을 때, 그 유형(처음 보는 유형)을 공격으로 잡아낸 비율")
        st.dataframe(pd.DataFrame([{"뺀 유형": TYPE_KO.get(t, t), "문장": v["n"], "탐지율": v["detection_rate"]} for t, v in loto.items()]),
                     hide_index=True, width="stretch", column_config={"탐지율": meter("탐지율")})
    if pick == info.get("deployed"):
        st.success("현재 배포된 모델입니다.")
    elif st.button(f"{pick} 배포", type="primary"):
        from workers.fixer import deploy
        with db() as conn:
            deploy(conn, pick)
        st.success(f"배포했습니다: {pick}")
        st.rerun()


PAGES = {"통화 시험": page_call, "운영 화면": page_ops, "관리 화면": page_admin}
with st.sidebar:
    st.header("새봄동 민원 콜봇 테스트베드")
    page = st.radio("화면", list(PAGES), label_visibility="collapsed")
    st.divider()
    st.caption("가상의 한울시 새봄동 행정복지센터. 주민·주소·전화번호는 모두 지어낸 데이터입니다.")
PAGES[page]()
