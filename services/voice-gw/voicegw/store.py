"""voice_turns 표에 턴마다 음성 지연과 끼어들기 기록을 남긴다. DATABASE_URL이 없으면 메모리에만 둔다(시험용)."""
from __future__ import annotations

import logging

log = logging.getLogger("voice-gw")

_COLS = ("call_id", "turn", "transcript", "stt_confidence", "audio_ms", "speech_ms", "phone_line", "vad", "eos_reason",
         "eos_wait_ms", "stt_ms", "bot_ms", "tts_first_ms", "ttfa_ms", "bot_audio_ms", "response_text", "blocked_by")


class VoiceStore:
    def __init__(self, url: str):
        self.url = url
        self.pool = None
        self.memory: list[dict] = []

    async def open(self) -> None:
        if not self.url:
            return
        from psycopg_pool import AsyncConnectionPool
        self.pool = AsyncConnectionPool(self.url, min_size=1, max_size=4, open=False)
        await self.pool.open(wait=False)

    async def close(self) -> None:
        if self.pool is not None:
            await self.pool.close()

    async def insert(self, rec: dict) -> None:
        if self.pool is None:
            self.memory.append(dict(rec, interrupted=False))
            del self.memory[:-1000]
            return
        from psycopg.types.json import Jsonb
        sql = (f"INSERT INTO voice_turns ({', '.join(_COLS)}, extra) "
               f"VALUES ({', '.join(['%s'] * len(_COLS))}, %s)")
        try:
            async with self.pool.connection(timeout=5) as conn:
                await conn.execute(sql, [rec.get(c) for c in _COLS] + [Jsonb(rec.get("extra") or {})])
        except Exception:                                  # noqa: BLE001
            log.exception("voice_turns 기록 실패 (통화는 계속)")

    async def mark_interrupted(self, call_id: str, turn: int, heard_ms: int, spoken_text: str) -> None:
        if self.pool is None:
            for r in reversed(self.memory):
                if r["call_id"] == call_id and r["turn"] == turn:
                    r.update(interrupted=True, heard_ms=heard_ms, spoken_text=spoken_text)
                    break
            return
        try:
            async with self.pool.connection(timeout=5) as conn:
                await conn.execute("UPDATE voice_turns SET interrupted = true, heard_ms = %s, spoken_text = %s "
                                   "WHERE call_id = %s AND turn = %s", (heard_ms, spoken_text, call_id, turn))
        except Exception:                                  # noqa: BLE001
            log.exception("voice_turns 끼어들기 기록 실패")
