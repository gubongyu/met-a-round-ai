"""httpx 기반 webhook 어댑터.

전송 실패는 지수 백오프로 재시도하고, 최종 실패는 로그만 남기고 삼킨다 —
webhook 은 통지일 뿐이며 Room 상태는 이미 DB 에 저장돼 BE 가 GET 폴링으로 복구 가능하다.
"""
import asyncio
import logging
from collections.abc import Callable
from typing import Any

import httpx

from app.domain.webhook_interfaces import AbstractWebhookNotifier

logger = logging.getLogger("metaround.ai.webhook")


class HttpWebhookNotifier(AbstractWebhookNotifier):
    def __init__(
        self,
        retries: int = 3,
        backoff_base: float = 1.0,
        timeout: float = 10.0,
        transport: httpx.AsyncBaseTransport | None = None,
        headers_for: Callable[[str], dict[str, str]] | None = None,
    ) -> None:
        self._retries = retries
        self._backoff_base = backoff_base
        self._timeout = timeout
        self._transport = transport  # 테스트 주입용 (MockTransport)
        # url → 추가 헤더 (BE 인증 키 등). 신뢰 origin 판정은 호출측 책임.
        self._headers_for = headers_for

    async def notify(self, url: str, payload: dict[str, Any]) -> None:
        if not url:
            # 요청 webhookUrl·env WEBHOOK_URL 모두 미설정 — 통지 생략(BE 는 GET 폴링으로 복구).
            logger.warning("webhook URL 미설정 — 통지 생략 (aiRoomId=%s, status=%s)",
                           payload.get("aiRoomId"), payload.get("status"))
            return
        headers = self._headers_for(url) if self._headers_for else {}
        async with httpx.AsyncClient(
            timeout=self._timeout, transport=self._transport
        ) as client:
            for attempt in range(1, self._retries + 1):
                try:
                    resp = await client.post(url, json=payload, headers=headers)
                    resp.raise_for_status()
                    logger.info("webhook 전송 성공: %s (status=%s)", url, payload.get("status"))
                    return
                except httpx.HTTPError as e:
                    logger.warning("webhook 전송 실패 %d/%d: %s — %s",
                                   attempt, self._retries, url, e)
                    if attempt < self._retries:
                        await asyncio.sleep(self._backoff_base * 2 ** (attempt - 1))
        logger.error("webhook 최종 실패(포기): %s (aiRoomId=%s, status=%s)",
                     url, payload.get("aiRoomId"), payload.get("status"))
