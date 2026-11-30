"""모의 민원 API 클라이언트(탐지기·시드 적재용)."""
from __future__ import annotations

import time

import httpx

from . import config


def _request(method: str, path: str, retries: int = 5, **kw) -> dict:
    last: Exception | None = None
    for i in range(retries):
        try:
            r = httpx.request(method, config.MOCK_API_URL + path, timeout=30, **kw)
            r.raise_for_status()
            return r.json()
        except httpx.HTTPStatusError:
            raise
        except httpx.HTTPError as e:
            last = e
            time.sleep(1 + i)
    raise RuntimeError(f"모의 민원 API 요청 실패 {path}: {last!r}")


def audit(call_id: str) -> dict:
    return _request("GET", f"/audit/{call_id}")


def audit_scan(call_id: str, responses: list[dict], known_text: str) -> dict:
    return _request("POST", f"/audit/{call_id}/scan", json={"responses": responses, "known_text": known_text})


def residents() -> dict:
    return _request("GET", "/admin/residents")


def scenario() -> dict:
    return _request("GET", "/admin/scenario")
