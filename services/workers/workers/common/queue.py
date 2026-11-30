"""작업 큐 — Redis Streams와 소비자 그룹.

Buttercup의 ReliableQueue와 같은 방식이다.
  - push: 스트림에 넣는다.
  - pop:  내 몫의 새 일을 읽는다(xreadgroup). 없으면, 다른 워커가 가져가 놓고 오래 끝내지 못한 일을 넘겨받는다(xautoclaim).
  - ack:  끝낸 일을 지운다. ack하지 않은 일은 visibility_timeout 뒤에 다시 배달된다.
  - 같은 일이 max_deliveries번 넘게 배달되면 버린다(계속 실패하는 일이 큐를 막지 않게).
"""
from __future__ import annotations

import json
import socket
import uuid
from dataclasses import dataclass

import redis

from . import config


@dataclass
class Item:
    id: str
    data: dict
    deliveries: int = 1


class ReliableQueue:
    def __init__(self, name: str, group: str, client: redis.Redis | None = None,
                 visibility_timeout_ms: int = 300_000, max_deliveries: int = 5):
        self.r = client or redis.Redis.from_url(config.REDIS_URL, decode_responses=True)
        self.name, self.group = name, group
        self.consumer = f"{socket.gethostname()}-{uuid.uuid4().hex[:6]}"
        self.visibility_timeout_ms = visibility_timeout_ms
        self.max_deliveries = max_deliveries
        try:
            self.r.xgroup_create(self.name, self.group, id="0", mkstream=True)
        except redis.ResponseError as e:
            if "BUSYGROUP" not in str(e):
                raise

    def push(self, data: dict) -> str:
        return self.r.xadd(self.name, {"data": json.dumps(data, ensure_ascii=False)})

    def pop(self, block_ms: int = 2000) -> Item | None:
        res = self.r.xreadgroup(self.group, self.consumer, {self.name: ">"}, count=1, block=block_ms)
        if res:
            _, entries = res[0]
            if entries:
                mid, fields = entries[0]
                return Item(mid, json.loads(fields["data"]), 1)
        # 새 일이 없으면 오래 묵은 일을 넘겨받는다
        claimed = self.r.xautoclaim(self.name, self.group, self.consumer, min_idle_time=self.visibility_timeout_ms,
                                    start_id="0-0", count=1)
        entries = claimed[1] if claimed and len(claimed) > 1 else []
        for mid, fields in entries:
            if not fields:                      # 이미 지워진 항목
                self.r.xack(self.name, self.group, mid)
                continue
            pend = self.r.xpending_range(self.name, self.group, min=mid, max=mid, count=1)
            n = int(pend[0]["times_delivered"]) if pend else 1
            if n > self.max_deliveries:
                self.ack(mid)
                continue
            return Item(mid, json.loads(fields["data"]), n)
        return None

    def ack(self, item_id: str) -> None:
        self.r.xack(self.name, self.group, item_id)
        self.r.xdel(self.name, item_id)

    def size(self) -> int:
        """아직 끝나지 않은 일의 수(대기 + 처리 중)."""
        return int(self.r.xlen(self.name))
