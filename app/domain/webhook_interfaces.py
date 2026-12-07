from abc import ABC, abstractmethod
from typing import Any


class AbstractWebhookNotifier(ABC):
    """분석/재구성 결과를 외부(BE)로 통지하는 포트."""

    @abstractmethod
    async def notify(self, url: str, payload: dict[str, Any]) -> None:
        """payload 를 url 로 전달한다. 전송 실패는 내부 처리하고 예외를 올리지 않는다."""
