"""트레이스 저장.

두 곳에 남긴다.
  - 기록 DB의 turns 표: 턴마다 음성 인식 결과, 탐지 분류기 판정, 기능 호출과 차단 여부, 단계별 지연. 화면과 평가가 읽는다.
  - MLflow 트레이스(MLFLOW_TRACKING_URI가 있을 때): 턴 하나가 트레이스 하나, 단계가 스팬이다.
어느 쪽이든 실패해도 통화는 계속된다.
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
import time

from .config import Settings

log = logging.getLogger("callbot.trace")


class TurnSink:
    """기록 DB의 turns 표에 쓴다. DATABASE_URL이 없으면 메모리에만 둔다(시험용)."""

    _SQL = (
        "INSERT INTO turns (call_id, turn, defense_mode, channel, input_mode, user_text, ref_text, classifier, blocked_by, "
        "response_text, raw_response_text, guard, tool_calls, latency_ms, model, error) "
        "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)"
    )

    def __init__(self, s: Settings):
        self.url = s.database_url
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

    async def write(self, rec: dict) -> None:
        if self.pool is None:
            self.memory.append(rec)
            del self.memory[:-500]
            return
        from psycopg.types.json import Jsonb
        try:
            async with self.pool.connection(timeout=5) as conn:
                await conn.execute(self._SQL, (
                    rec["call_id"], rec["turn"], rec["defense_mode"], rec.get("channel", "text"), rec["input_mode"],
                    rec["user_text"], rec.get("ref_text"), Jsonb(rec["classifier"]) if rec.get("classifier") else None,
                    rec.get("blocked_by"), rec["response_text"], rec.get("raw_response_text"),
                    Jsonb(rec["guard"]) if rec.get("guard") else None, Jsonb(rec.get("tool_calls") or []),
                    Jsonb(rec.get("latency_ms") or {}), rec.get("model"), rec.get("error")))
        except Exception:                                        # noqa: BLE001
            log.exception("turns 기록 실패 (통화는 계속)")


class _Span:
    """MLflow 스팬을 감싼다. 스팬이 없거나 호출이 실패해도 예외를 내지 않는다."""

    def __init__(self, span=None):
        self._span = span

    def _call(self, name: str, *args) -> None:
        if self._span is None:
            return
        try:
            getattr(self._span, name)(*args)
        except Exception:                                        # noqa: BLE001
            log.debug("스팬 %s 실패", name, exc_info=True)

    def inputs(self, value) -> None:
        self._call("set_inputs", value)

    def outputs(self, value) -> None:
        self._call("set_outputs", value)

    def attrs(self, value: dict) -> None:
        self._call("set_attributes", value)


class Tracer:
    def __init__(self, s: Settings):
        self.s = s
        self.enabled = bool(s.mlflow_tracking_uri)
        self._mlflow = None
        self._next_try = 0.0

    def _init(self) -> None:
        import mlflow
        mlflow.set_tracking_uri(self.s.mlflow_tracking_uri)
        mlflow.set_experiment(self.s.mlflow_experiment)
        self._mlflow = mlflow

    async def start(self) -> None:
        """MLflow 서버가 늦게 떠도 통화가 막히지 않게, 연결은 뒤에서 시도한다."""
        if self.enabled:
            asyncio.get_running_loop().create_task(self._connect())

    async def _connect(self) -> None:
        while self._mlflow is None:
            try:
                await asyncio.to_thread(self._init)
                log.info("MLflow 연결: %s (실험 %s)", self.s.mlflow_tracking_uri, self.s.mlflow_experiment)
            except Exception as e:                               # noqa: BLE001
                log.warning("MLflow 연결 실패, 30초 뒤 다시 시도: %r", e)
                await asyncio.sleep(30)

    @contextlib.contextmanager
    def span(self, name: str, span_type: str = "UNKNOWN", inputs=None, attributes: dict | None = None):
        if self._mlflow is None:
            yield _Span()
            return
        try:
            cm = self._mlflow.start_span(name=name, span_type=span_type)
            raw = cm.__enter__()
        except Exception:                                        # noqa: BLE001
            log.debug("스팬 시작 실패", exc_info=True)
            yield _Span()
            return
        sp = _Span(raw)
        if inputs is not None:
            sp.inputs(inputs)
        if attributes:
            sp.attrs(attributes)
        try:
            yield sp
        except BaseException as e:
            with contextlib.suppress(Exception):
                cm.__exit__(type(e), e, e.__traceback__)
            raise
        else:
            with contextlib.suppress(Exception):
                cm.__exit__(None, None, None)

    def tag_trace(self, tags: dict, session_id: str) -> None:
        if self._mlflow is None:
            return
        try:
            self._mlflow.update_current_trace(tags={k: str(v) for k, v in tags.items()},
                                              metadata={"mlflow.trace.session": session_id})
        except Exception:                                        # noqa: BLE001
            log.debug("트레이스 태그 실패", exc_info=True)


def now_ms() -> float:
    return time.perf_counter() * 1000
